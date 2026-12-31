import numpy as np
import torch
from torch import nn

from .config import DECODER_DROPOUT, HIDDEN, WIDTH


def hidden_layers(inputs):
    return nn.Sequential(
        nn.Linear(inputs, HIDDEN),
        nn.GELU(),
        nn.Dropout(DECODER_DROPOUT),
        nn.Linear(HIDDEN, HIDDEN),
        nn.GELU(),
        nn.Dropout(DECODER_DROPOUT),
    )


def zero_head(outputs):
    head = nn.Linear(HIDDEN, outputs)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    return head


def interval_template(dates, effective_green_up):
    typical = np.nanmedian(dates[:, 0]) + np.nanmedian(dates - dates[:, :1], axis=0)
    template = np.tile(np.maximum.accumulate(typical), (len(effective_green_up), 1))
    b = np.maximum(np.diff(template[:, :4], axis=1), 1.0)
    transition = np.minimum(np.maximum(template[:, 3], effective_green_up), template[:, 9] - 5.0)
    late = np.column_stack([transition, template[:, 4:]])
    late = np.maximum.accumulate(np.clip(late, late[:, :1], late[:, -1:]), axis=1)
    intervals = np.maximum(np.diff(late, axis=1), 0.5)
    pi = intervals / intervals.sum(1, keepdims=True)
    before = np.cumsum(pi, 1)[:, :-1] - pi[:, :-1]
    conditional = np.clip(pi[:, :-1] / np.clip(1.0 - before, 1e-3, None), 1e-3, 1 - 1e-3)
    return b, np.log(pi), np.log(conditional / (1 - conditional))


def early_interval(b, u):
    return b * torch.exp(torch.tanh(u))


def transition_point(tillering, effective_green_up, maturing):
    return torch.minimum(torch.maximum(tillering, effective_green_up), maturing - 5.0)


class StudentDecoder(nn.Module):
    def __init__(self, context):
        super().__init__()
        self.shared = hidden_layers(2 * WIDTH + context)
        self.early_head, self.late_head = zero_head(3), zero_head(6)

    def forward(self, z, context, anchor):
        h = self.shared(torch.cat([z, context], -1))
        u, v = self.early_head(h), self.late_head(h)
        d, maturing = anchor["d"], anchor["M"]
        dates = [d]
        for k in range(3):
            dates.append(torch.minimum(dates[-1] + early_interval(anchor["b"][:, k], u[:, k]), maturing - 6.0))
        start = transition_point(dates[-1], anchor["R_eff"], maturing)
        q = torch.softmax(anchor["log_pi"] + v, -1)
        for j in range(5):
            dates.append(start + (maturing - start) * torch.cumsum(q, -1)[:, j])
        return torch.stack(dates + [maturing], 1)


class TeacherDecoder(nn.Module):
    def __init__(self, context):
        super().__init__()
        self.steps = nn.ModuleList(
            [nn.Sequential(hidden_layers(2 * WIDTH + context + 2), zero_head(1)) for _ in range(8)]
        )

    def forward(self, z, context, anchor, observed=None, usable=None, forcing=0.0):
        d, maturing = anchor["d"], anchor["M"]
        h, zero = torch.cat([z, context], -1), torch.zeros_like(d)

        def previous(estimate, k, truth):
            if forcing <= 0 or observed is None:
                return estimate
            use = usable[:, k] > 0
            if forcing < 1:
                use = use & (torch.rand(len(d), device=d.device) < forcing)
            return torch.where(use, truth(observed[:, k]), estimate)

        def early(y):
            return torch.minimum(torch.maximum(y, d), maturing - 6.0)

        dates, last = [d], d
        for k in range(3):
            given = previous(last, k, early) if k else last
            u = self.steps[k](torch.cat([h, ((given - d) / 30.0)[:, None], zero[:, None]], -1)).squeeze(-1)
            last = torch.minimum(given + early_interval(anchor["b"][:, k], u), maturing - 6.0)
            dates.append(last)
        start = transition_point(previous(last, 3, early), anchor["R_eff"], maturing)
        span = (maturing - start).clamp(min=1.0)
        fraction = zero
        for j in range(5):
            given = previous(fraction, 3 + j, lambda y: ((y - start) / span).clamp(0.0, 0.999)) if j else fraction
            v = self.steps[3 + j](torch.cat([h, given[:, None], ((start - d) / 100.0)[:, None]], -1)).squeeze(-1)
            fraction = given + (1.0 - given) * torch.sigmoid(v + anchor["conditional"][:, j])
            dates.append(start + (maturing - start) * fraction)
        return torch.stack(dates + [maturing], 1)
