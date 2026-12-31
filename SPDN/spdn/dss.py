import numpy as np
import torch

from .config import COLD_GDD, DAYS, GAMMA, INDICES, K_POST, K_PRE, MIN_SEGMENT_GDD, VERNALIZATION_GDD, WEATHER

N_FEATURES = len(WEATHER) + 1 + 6 * len(INDICES) + 9


def segment_boundaries(cumulative, start, end, k):
    q = torch.tensor(np.linspace(0.0, 1.0, k + 1) ** GAMMA, dtype=torch.float64, device=start.device)[None, :]
    c0, c1 = cumulative.gather(1, start[:, None]), cumulative.gather(1, end[:, None])
    by_day = start[:, None] + torch.round(q * (end - start)[:, None].double()).long()
    by_gdd = torch.searchsorted(cumulative.contiguous(), (c0 + q * (c1 - c0)).contiguous())
    by_gdd = torch.minimum(torch.maximum(by_gdd, start[:, None]), end[:, None])
    return torch.where(c1 - c0 > MIN_SEGMENT_GDD, by_gdd, by_day)


def developmental_windows(gdd, sowing, maturing, onset, green_up):
    day = torch.arange(DAYS, device=gdd.device)[None, :]
    in_season = (day >= sowing[:, None]) & (day <= maturing[:, None])
    cumulative = torch.cumsum(torch.where(in_season, gdd.double(), torch.zeros_like(gdd).double()), 1)
    onset = torch.minimum(torch.maximum(onset, sowing + 1), maturing - 1)
    green_up = torch.minimum(torch.maximum(green_up, onset), maturing - 1)
    before = segment_boundaries(cumulative, sowing, onset, K_PRE)
    after = segment_boundaries(cumulative, green_up, maturing, K_POST)
    edges = torch.cummax(torch.cat([before[:, :-1], onset[:, None], after[:, :-1], maturing[:, None]], 1), 1).values
    first = edges[:, :-1]
    last = torch.maximum(torch.cat([edges[:, 1:-1] - 1, edges[:, -1:]], 1), first)
    return first, last


def aggregate(series, gdd, observed, photoperiod, first, last, sowing, maturing, green_up):
    day = torch.arange(DAYS, device=series.device)[None, None, :]
    inside = (day >= first[:, :, None]) & (day <= last[:, :, None])
    length = inside.sum(-1).float()
    features = []

    def total_of(x, where):
        return torch.where(where, x, torch.zeros_like(x)).sum(-1)

    def missing(x, valid):
        return torch.where(valid, x, torch.full_like(x, float("nan")))

    for j, name in enumerate(WEATHER):
        x = series[:, None, :, j]
        valid = inside & torch.isfinite(x)
        count, total = valid.sum(-1).float(), total_of(x, valid)
        features.append(missing(total / count.clamp(min=1) if name == "SWC" else total, count > 0))
    since_sowing = (day >= sowing[:, None, None]) & (day <= last[:, :, None])
    features.append(total_of(gdd[:, None, :], since_sowing))
    for j in range(len(WEATHER), len(WEATHER) + len(INDICES)):
        x = series[:, :, j]
        valid = inside & torch.isfinite(x)[:, None, :]
        count, total = valid.sum(-1).float(), total_of(x[:, None, :], valid)
        average = total / count.clamp(min=1)
        high = x[:, None, :].masked_fill(~valid, -float("inf")).amax(-1)
        low = x[:, None, :].masked_fill(~valid, float("inf")).amin(-1)
        start = day.expand_as(valid).masked_fill(~valid, DAYS - 1).amin(-1)
        end = day.expand_as(valid).masked_fill(~valid, 0).amax(-1)
        slope = (x.gather(1, end) - x.gather(1, start)) / length
        variance = total_of((x[:, None, :] - average[:, :, None]) ** 2, valid) / (count - 1).clamp(min=1)
        features += [missing(v, count > 0) for v in (average, high, high - low, total, slope)]
        features.append(missing(torch.sqrt(variance), count > 1))
    features += [
        total_of(photoperiod[:, None, :], inside) / length,
        (photoperiod.gather(1, last) - photoperiod.gather(1, first)) / length,
        total_of(observed[:, None, :], inside) / length,
    ]
    season = (maturing - sowing).float()[:, None]
    features += [(first - sowing[:, None]).float() / season, (last - sowing[:, None]).float() / season, length / 30.0]
    daily = series[:, None, :, WEATHER.index("GDD")]
    features += [
        (inside & (daily < COLD_GDD)).sum(-1).float(),
        (inside & (daily > 0) & (daily <= VERNALIZATION_GDD)).sum(-1).float(),
        (first + last >= 2 * green_up[:, None]).float(),
    ]
    return carry_forward(torch.stack(features, -1))


def carry_forward(x):
    windows, previous = [], torch.zeros_like(x[:, 0])
    for k in range(x.shape[1]):
        previous = torch.where(torch.isfinite(x[:, k]), x[:, k], previous)
        windows.append(previous)
    return torch.stack(windows, 1)


def standardize_season(series, gdd, observed, photoperiod, first_doy, d, length, onset, green_up):
    sowing = (torch.round(d.double()).long() - first_doy).clamp(0, DAYS - 2)
    maturing = (torch.round(d.double() + length.double().clamp(min=1)).long() - first_doy).clamp(0, DAYS - 1)
    maturing = torch.maximum(maturing, sowing + 1)
    first, last = developmental_windows(gdd, sowing, maturing, onset, green_up)
    return aggregate(series, gdd, observed, photoperiod, first, last, sowing, maturing, green_up)
