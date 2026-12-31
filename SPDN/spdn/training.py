import copy
import random

import numpy as np
import torch

from .config import (
    BATCH_SIZE,
    CALENDAR_WEIGHT,
    DAYS,
    EPOCHS,
    GRADIENT_CLIP,
    INTERVAL_WEIGHT,
    LEARNING_RATE,
    STAGES,
    STUDENT_JITTER,
    STUDENT_MIX,
    TEACHER_FORCING,
    WEATHER,
    WEIGHT_DECAY,
)
from .decoders import StudentDecoder, TeacherDecoder, interval_template
from .dss import N_FEATURES, standardize_season
from .encoders import CalendarEncoder, TemporalEncoder
from .losses import calendar_loss, date_loss, interval_loss

INNER = list(range(1, 9))
N_CONTEXT = 8


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sampling_weights(meta, index):
    m = meta.iloc[index]
    wheat, region, year = m["wheat_type"], m["region"].astype(str), m["year"].to_numpy()
    w = 1.0 / wheat.map(wheat.value_counts(normalize=True)).to_numpy()
    w = w / np.sqrt(region.map(region.value_counts(normalize=True)).to_numpy())
    return w * np.where(year <= 2011, 0.15, np.where(year <= 2014, 0.35, 1.0))


class SPDN:
    def __init__(self, seasons, usable=None, device="cpu"):
        self.seasons, self.device = seasons, device
        usable = np.isfinite(seasons.dates) if usable is None else usable & np.isfinite(seasons.dates)
        self.usable = self.tensor(usable)
        self.dates = self.tensor(np.nan_to_num(seasons.dates))
        self.series = self.tensor(seasons.series)
        self.gdd = self.tensor(seasons.gdd)
        self.observed = self.tensor(seasons.observed)
        self.photoperiod = self.tensor(seasons.photoperiod)
        self.first_doy = self.tensor(seasons.first_doy, torch.long)
        self.onset = self.tensor(seasons.dormancy["onset"], torch.long)
        self.green_up = self.tensor(seasons.dormancy["green_up"], torch.long)

    def tensor(self, x, dtype=torch.float32):
        return torch.tensor(np.asarray(x), dtype=dtype, device=self.device)

    def prepare(self, train):
        s = self.seasons
        dormancy = s.dormancy
        green_up = dormancy["green_up"] + s.first_doy
        effective = np.where(dormancy["distinct"], green_up - 10.0, -1e4)
        self.b, self.log_pi, self.conditional = (self.tensor(x) for x in interval_template(s.dates[train], effective))
        self.effective_green_up = self.tensor(effective)
        winter = [
            (dormancy["green_up"] - dormancy["onset"]) / 30.0,
            dormancy["cold_days"] / 30.0,
            dormancy["vernalization_days"] / 30.0,
            (green_up - 400.0) / 30.0,
            dormancy["distinct"],
            (dormancy["photoperiod"] - 12.0) / 3.0,
        ]
        self.winter = self.tensor(np.stack(winter, 1))

        sowing, maturing = s.dates[train, 0], s.dates[train, 9]
        length = maturing - sowing
        self.scale = [float(v) for v in (sowing.mean(), sowing.std() + 1e-6, length.mean(), length.std() + 1e-6)]
        q = lambda x, margin: (np.percentile(x, 2) - margin, np.percentile(x, 98) + margin)
        low, high = q(length, 5)
        self.ranges = dict(sowing=q(sowing, 3), maturing=q(maturing, 5), length=(max(15.0, low), high))
        self.daily = self.tensor(self.daily_inputs(train))

    def daily_inputs(self, train):
        s = self.seasons
        average = np.nanmean(s.series[train], (0, 1), dtype=float)
        spread = np.nanstd(s.series[train], (0, 1), dtype=float)
        day = np.arange(DAYS)[None, :]
        accumulated = np.cumsum(s.gdd, 1) / 2000.0
        onset, green_up = s.dormancy["onset"][:, None], s.dormancy["green_up"][:, None]
        channels = [np.nan_to_num((s.series[:, :, j] - average[j]) / spread[j]) for j in range(s.series.shape[2])]
        channels += [
            np.isfinite(s.series[:, :, len(WEATHER)]),
            s.observed,
            (s.photoperiod - 12.0) / 3.0,
            np.gradient(s.photoperiod, axis=1) * 20.0,
            np.broadcast_to(day / 365.0, accumulated.shape),
            accumulated,
            (day >= onset) & (day < green_up),
            np.clip((day - green_up) / 30.0, -6, 6),
        ]
        return np.stack(channels, 1).astype(np.float32)

    def doy(self, i):
        return (torch.arange(DAYS, device=self.device)[None, :] + self.first_doy[i][:, None]).float()

    def calendar(self, encoder, i):
        d, length, log_p, admissible = encoder(self.daily[i], self.doy(i))
        return d.clamp(*self.ranges["sowing"]), length, (d, length, log_p, admissible)

    def aligned(self, i, d, length):
        with torch.no_grad():
            x = standardize_season(
                self.series[i],
                self.gdd[i],
                self.observed[i],
                self.photoperiod[i],
                self.first_doy[i],
                d.detach(),
                length.detach(),
                self.onset[i],
                self.green_up[i],
            )
            return (x - self.feature_mean) / self.feature_sd

    def decode(self, encoder, decoder, i, d, length, **teacher):
        m0, s0, m1, s1 = self.scale
        context = torch.cat([((d - m0) / s0)[:, None], ((length - m1) / s1)[:, None], self.winter[i]], -1)
        anchor = dict(
            d=d,
            M=d + length,
            R_eff=self.effective_green_up[i],
            b=self.b[i],
            log_pi=self.log_pi[i],
            conditional=self.conditional[i],
        )
        return decoder(encoder(self.aligned(i, d, length)), context, anchor, **teacher)

    def fit(self, train, val, seed=42):
        train, val = np.sort(np.asarray(train)), np.sort(np.asarray(val))
        self.prepare(train)
        set_seed(seed)
        self.calendar_encoder = CalendarEncoder(self.daily.shape[1], self.ranges).to(self.device)
        self.teacher_encoder = TemporalEncoder(N_FEATURES).to(self.device)
        self.teacher_decoder = TeacherDecoder(N_CONTEXT).to(self.device)
        self.fit_scaler(train)
        self.sowing, self.length = self.dates[:, 0], self.dates[:, 9] - self.dates[:, 0]
        self.weights = sampling_weights(self.seasons.meta, train)

        self.train_calendar_encoder(train, val, np.random.default_rng(seed))
        self.train_teacher(train, val, np.random.default_rng(seed + 1))
        with torch.no_grad():
            everything = torch.arange(len(self.seasons), device=self.device)
            self.teacher_dates = self.teacher(everything)
        set_seed(seed)
        self.encoder = copy.deepcopy(self.teacher_encoder)
        self.decoder = StudentDecoder(N_CONTEXT).to(self.device)
        self.train_student(train, val, np.random.default_rng(seed + 2))
        self.fine_tune(train, val, np.random.default_rng(seed + 3))
        return self

    def fit_scaler(self, train):
        self.feature_mean, self.feature_sd = 0.0, 1.0
        i = self.tensor(train, torch.long)
        x = self.aligned(i, self.dates[i, 0], self.dates[i, 9] - self.dates[i, 0]).reshape(-1, N_FEATURES)
        sd = x.std(0, unbiased=False)
        self.feature_mean, self.feature_sd = x.mean(0), torch.where(sd > 1e-9, sd, torch.ones_like(sd))

    def run(self, phase, modules, loss, score, train, rng, cosine, keep_start=False):
        parameters = [p for m in modules for p in m.parameters()]
        epochs, rate = EPOCHS[phase], LEARNING_RATE[phase]
        optimizer = torch.optim.AdamW(parameters, lr=rate, weight_decay=WEIGHT_DECAY)
        if cosine:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=cosine)
        else:
            factor, patience = (0.6, 6) if phase == "calendar" else (0.65, 5)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, factor=factor, patience=patience, min_lr=1e-5
            )
        state = lambda: [copy.deepcopy(m.state_dict()) for m in modules]
        best = (score(), state()) if keep_start else (float("inf"), None)
        for epoch in range(epochs):
            order = rng.choice(train, len(train), p=self.weights / self.weights.sum())
            for start in range(0, len(order), BATCH_SIZE):
                for m in modules:
                    m.train()
                value = loss(self.tensor(order[start : start + BATCH_SIZE], torch.long), epoch)
                optimizer.zero_grad()
                value.backward()
                torch.nn.utils.clip_grad_norm_(parameters, GRADIENT_CLIP)
                optimizer.step()
            error = score()
            scheduler.step() if cosine else scheduler.step(error)
            if error < best[0]:
                best = (error, state())
        for m, saved in zip(modules, best[1]):
            m.load_state_dict(saved)

    def train_calendar_encoder(self, train, val, rng):
        encoder = self.calendar_encoder

        def score():
            d, length = self.season(encoder, val)
            errors = (d - self.sowing[val]).abs().mean(), self.mae((d + length)[:, None], val, [9])
            return 0.5 * float(errors[0] + errors[1])

        self.run(
            "calendar",
            [encoder],
            lambda i, _: self.calendar_objective(self.calendar(encoder, i)[2], i),
            score,
            train,
            rng,
            cosine=None,
        )

    def calendar_objective(self, output, i):
        return calendar_loss(*output, self.doy(i), self.sowing[i], self.dates[i, 9], self.usable[i])

    def teacher(self, i, **forcing):
        return self.decode(self.teacher_encoder, self.teacher_decoder, i, self.sowing[i], self.length[i], **forcing)

    def train_teacher(self, train, val, rng):
        modules = [self.teacher_encoder, self.teacher_decoder]
        first, last = TEACHER_FORCING

        def loss(i, epoch):
            forcing = first + (last - first) * epoch / max(EPOCHS["teacher"] - 1, 1)
            predicted = self.teacher(i, observed=self.dates[i], usable=self.usable[i], forcing=forcing)
            return date_loss(predicted[:, INNER], self.dates[i][:, INNER], self.usable[i][:, INNER])

        def score():
            self.evaluation_mode(modules)
            with torch.no_grad():
                return self.mae(self.teacher(self.tensor(val, torch.long))[:, INNER], val, INNER)

        self.run("teacher", modules, loss, score, train, rng, cosine=1e-5)
        self.evaluation_mode(modules)

    def train_student(self, train, val, rng):
        warm = round(0.25 * EPOCHS["student"])
        noise = torch.Generator(device=self.device)
        noise.manual_seed(int(rng.integers(1 << 31)))

        def loss(i, epoch):
            low, high = STUDENT_MIX
            mix = low + (high - low) * max(0, epoch + 1 - warm) / max(EPOCHS["student"] - warm, 1)
            d, length = self.season(self.calendar_encoder, i)
            jitter = torch.randn(2, len(i), device=self.device, generator=noise) * STUDENT_JITTER
            d = ((1 - mix) * self.sowing[i] + mix * d + jitter[0]).clamp(*self.ranges["sowing"])
            length = ((1 - mix) * self.length[i] + mix * length + jitter[1]).clamp(*self.ranges["length"])
            predicted = self.decode(self.encoder, self.decoder, i, d, length)
            day = date_loss(predicted[:, INNER], self.dates[i][:, INNER], self.usable[i][:, INNER])
            return day + INTERVAL_WEIGHT * interval_loss(predicted, self.teacher_dates[i], self.usable[i])

        self.run(
            "student", [self.encoder, self.decoder], loss, lambda: self.validation_error(val), train, rng, cosine=None
        )

    def fine_tune(self, train, val, rng):

        def loss(i, _):
            d, length, output = self.calendar(self.calendar_encoder, i)
            predicted = self.decode(self.encoder, self.decoder, i, d, length)
            value = date_loss(predicted, self.dates[i], self.usable[i])
            value = value + CALENDAR_WEIGHT * self.calendar_objective((d, length, *output[2:]), i)
            return value + INTERVAL_WEIGHT * interval_loss(predicted, self.teacher_dates[i], self.usable[i])

        modules = [self.calendar_encoder, self.encoder, self.decoder]
        self.run("joint", modules, loss, lambda: self.validation_error(val), train, rng, cosine=1e-6, keep_start=True)

    @staticmethod
    def evaluation_mode(modules):
        for m in modules:
            m.eval()

    @torch.no_grad()
    def season(self, encoder, index):
        encoder.eval()
        d, length, _ = self.calendar(encoder, index)
        return d, length

    @torch.no_grad()
    def forward(self, i):
        self.evaluation_mode([self.encoder, self.decoder])
        d, length = self.season(self.calendar_encoder, i)
        return self.decode(self.encoder, self.decoder, i, d, length)

    def mae(self, predicted, index, stages):
        usable = self.usable[index][:, stages]
        return float(((predicted - self.dates[index][:, stages]).abs() * usable).sum() / usable.sum())

    def validation_error(self, val):
        return self.mae(self.forward(self.tensor(val, torch.long)), val, list(range(len(STAGES))))

    def predict(self, index):
        return self.forward(self.tensor(index, torch.long)).cpu().numpy()
