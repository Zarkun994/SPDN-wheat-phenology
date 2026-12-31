import torch

from .config import CALENDAR_SIGMA, SMOOTH_L1_DAYS


def smooth_l1(error):
    e, t = error.abs(), SMOOTH_L1_DAYS
    return torch.where(e < t, 0.5 * e * e / t, e - 0.5 * t)


def weighted_mean(x, w):
    return (x * w).sum() / w.sum().clamp(min=1.0)


def date_loss(predicted, observed, usable):
    return weighted_mean(smooth_l1(predicted - observed), usable)


def interval_loss(student, teacher, usable):
    missing = 1.0 - usable[:, 1:] * usable[:, :-1]
    return weighted_mean(smooth_l1(torch.diff(student, dim=1) - torch.diff(teacher, dim=1)), 1.0 + missing)


def distribution_loss(log_p, admissible, doy, date):
    target = torch.exp(-0.5 * ((doy - date[:, None]) / CALENDAR_SIGMA) ** 2) * admissible.float()
    target = target / target.sum(-1, keepdim=True).clamp(min=1e-8)
    return -(target * log_p).sum(-1)


def calendar_loss(d, length, log_p, admissible, doy, sowing, maturing, usable):
    w = usable[:, 9]
    loss = smooth_l1(d - sowing).mean() + weighted_mean(smooth_l1(d + length - maturing), w)
    loss = loss + 0.5 * weighted_mean(smooth_l1(length - (maturing - sowing)), w)
    by_day = distribution_loss(log_p[0], admissible[0], doy, sowing).mean()
    by_day = by_day + weighted_mean(distribution_loss(log_p[1], admissible[1], doy, maturing), w)
    return loss + 0.5 * by_day
