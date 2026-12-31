from collections import namedtuple

import numpy as np
import pandas as pd
from numba import njit


Noise = namedtuple("Noise", "harmonics level slope seasonal multiplier", defaults=(2, 1e-4, 1e-7, 1e-5, 3.0))

SCALE = 0.98
SLOPE_DECAY = 0.95
OBSERVATION_SD = {"L30": 0.065, "L500": 0.055, "MODIS500": 0.055}
REFERENCE_SD = {"L30": 0.22, "L500": 0.17, "MODIS500": 0.13}
MIN_OBSERVATIONS = 12
MAX_DISTANCE = 90
MAX_REFERENCE_GAP = 32
MAX_DRIVER_CHANGE = 0.35
CALIBRATION_END = "2022-07-24"
FIT_END, GATE_START = "2019-07-24", "2019-08-09"


def harmonic_design(days, harmonics):
    t = np.asarray((days - pd.Timestamp("2000-01-01")).days, float)
    X = np.zeros((len(t), 2 + 2 * harmonics))
    X[:, 0] = 1.0
    for j in range(1, harmonics + 1):
        X[:, 2 * j] = np.cos(2 * np.pi * j * t / 365.2425)
        X[:, 2 * j + 1] = np.sin(2 * np.pi * j * t / 365.2425)
    return X


def to_state(y):
    return np.arctanh(SCALE * np.clip(y, -0.999, 0.999))


def initial_state(X, y, calibration):
    n = X.shape[1]
    x, P = np.zeros(n), np.diag([0.20, 0.001] + [0.08] * (n - 2))
    m = np.isfinite(y) & calibration
    if m.sum() >= max(MIN_OBSERVATIONS, n + 2):
        ridge = np.diag([0.05, 1.0] + [0.2] * (n - 2))
        x = np.linalg.solve(X[m].T @ X[m] + ridge, X[m].T @ to_state(y[m]))
    return x, P


@njit(cache=True)
def observe(h, x):
    th = np.tanh(h @ x)
    return th / SCALE, h * ((1 - th * th) / SCALE)


@njit(cache=True)
def update(x, P, h, y, variance):
    predicted, H = observe(h, x)
    error = y - predicted
    s = H @ P @ H + variance
    weight = min(1.0, 3.0 * np.sqrt(max(s, 1e-12)) / max(abs(error), 1e-12))
    r = variance / (weight * weight)
    gain = P @ H / max(H @ P @ H + r, 1e-12)
    A = np.eye(len(x)) - np.outer(gain, H)
    P = A @ P @ A.T + r * np.outer(gain, gain)
    return x + gain * error, (P + P.T) * 0.5


@njit(cache=True)
def filter_and_smooth(X, y, variance, extra, extra_variance, drive, season, x, P, F, Q):
    T, n = X.shape
    xf, xp = np.empty((T, n)), np.empty((T, n))
    Pf, Pp = np.empty((T, n, n)), np.empty((T, n, n))
    adaptation = 1.0
    for t in range(T):
        if t > 0:
            x = F @ x
            x[0] += drive[t]
            P = F @ P @ F.T + Q * season[t] * adaptation
        xp[t], Pp[t] = x, P
        if np.isfinite(y[t]):
            predicted, H = observe(X[t], x)
            surprise = (y[t] - predicted) ** 2 / max(1e-10, H @ P @ H + variance[t])
            adaptation = min(5.0, max(0.7, 0.85 * adaptation + 0.15 * min(12.0, max(0.5, surprise))))
            x, P = update(x, P, X[t], y[t], variance[t])
        else:
            adaptation = 1.0 + 0.98 * (adaptation - 1.0)
            if np.isfinite(extra[t]):
                x, P = update(x, P, X[t], extra[t], extra_variance[t])
        xf[t], Pf[t] = x, P

    out, sd = np.empty(T), np.empty(T)
    for t in range(T - 1, -1, -1):
        if t < T - 1:
            J = np.linalg.solve(Pp[t + 1], (Pf[t] @ F.T).T).T
            x = xf[t] + J @ (x - xp[t + 1])
            P = Pf[t] + J @ (P - Pp[t + 1]) @ J.T
            P = (P + P.T) * 0.5
        value, H = observe(X[t], x)
        out[t] = max(-1.0, min(1.0, value))
        sd[t] = np.sqrt(max(0.0, H @ P @ H))
    return out, sd


def run(days, y, quality, product, noise, extra=None, extra_variance=None, drive=None):
    T = len(y)
    X = harmonic_design(days, noise.harmonics)
    F = np.eye(X.shape[1])
    F[0, 1], F[1, 1] = 1.0, SLOPE_DECAY
    Q = np.diag([noise.level, noise.slope] + [noise.seasonal] * (2 * noise.harmonics))
    doy = np.asarray(days.dayofyear, float)
    transition = np.maximum(np.exp(-0.5 * ((doy - 285) / 34) ** 2), 0.7 * np.exp(-0.5 * ((doy - 165) / 30) ** 2))
    season = 1.0 + (noise.multiplier - 1.0) * transition
    variance = OBSERVATION_SD[product] ** 2 / np.maximum(quality, 0.2)
    x, P = initial_state(X, y, days < CALIBRATION_END)
    extra = np.full(T, np.nan) if extra is None else extra
    extra_variance = np.ones(T) if extra_variance is None else extra_variance
    drive = np.zeros(T) if drive is None else drive
    return filter_and_smooth(X, y, variance, extra, extra_variance, drive, season, x, P, F, Q)


def nearest_observation(y):
    t, seen = np.arange(len(y)), np.flatnonzero(np.isfinite(y))
    right = np.searchsorted(seen, t)
    before, after = seen[np.maximum(right - 1, 0)], seen[np.minimum(right, len(seen) - 1)]
    return np.minimum(np.abs(t - before), np.abs(t - after))


def reconstruct(days, y, quality, product="L30", noise=Noise()):
    y, quality = np.asarray(y, float), np.asarray(quality, float)
    if np.isfinite(y).sum() < MIN_OBSERVATIONS:
        return np.full(len(y), np.nan), np.full(len(y), np.nan)
    value, sd = run(days, y, quality, product, noise)
    supported = nearest_observation(y) <= MAX_DISTANCE
    return np.where(supported, value, np.nan), np.where(supported, sd, np.nan)


def harmonic_curve(X, y, mask):
    H = np.delete(X, 1, axis=1)
    m = np.isfinite(y) & mask
    return H @ np.linalg.solve(H[m].T @ H[m] + 0.05 * np.eye(H.shape[1]), H[m].T @ y[m])


def robust_line(x, y):
    D, w = np.column_stack([np.ones(len(x)), x]), np.ones(len(x))
    for _ in range(5):
        b = np.linalg.lstsq(D * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
        residual = y - D @ b
        scale = max(0.025, 1.4826 * np.median(np.abs(residual - np.median(residual))))
        w = np.minimum(1.0, 1.5 * scale / np.maximum(np.abs(residual), 1e-9))
    return b


def map_reference(days, y, reference, product, noise):
    X = harmonic_design(days, noise.harmonics)
    paired = np.isfinite(y) & np.isfinite(reference)

    def fit(period):
        base_y = harmonic_curve(X, y, period) if product == "L30" else np.zeros(len(y))
        base_r = harmonic_curve(X, reference, period) if product == "L30" else np.zeros(len(y))
        x = reference - base_r
        a, b = robust_line(x[paired & period], (y - base_y)[paired & period])
        return b, base_y + a + b * x, x, base_y

    first, check = days < FIT_END, (days >= GATE_START) & (days < CALIBRATION_END)
    if (paired & first).sum() < 30 or (paired & check).sum() < 12:
        return None
    slope, mapped, x, base = fit(first)
    m = paired & check
    error = np.sqrt(np.mean((mapped[m] - y[m]) ** 2))
    centre = base[m] if product == "L30" else np.median(y[paired & first])
    skill = 1 - error**2 / np.mean((y[m] - centre) ** 2)
    correlation = np.corrcoef(x[m], (y - base)[m])[0, 1]
    if correlation < 0.3 or skill <= 0 or not 0 < slope <= 3:
        return None
    slope, mapped, _, _ = fit(days < CALIBRATION_END)
    return (mapped, max(REFERENCE_SD[product], 1.5 * error)) if 0 < slope <= 3 else None


def fill_short_gaps(z):
    out, seen = z.copy(), np.flatnonzero(np.isfinite(z))
    for a, b in zip(seen[:-1], seen[1:]):
        if b - a <= MAX_REFERENCE_GAP:
            out[a : b + 1] = np.linspace(z[a], z[b], b - a + 1)
    return out


def reconstruct_assisted(
    days, y, quality, reference, reference_quality, product="L30", noise=Noise(), strategy="residual", gain=0.5, step=8
):
    y, quality = np.asarray(y, float), np.asarray(quality, float)
    reference, reference_quality = np.asarray(reference, float), np.asarray(reference_quality, float)
    value, sd = reconstruct(days, y, quality, product, noise)
    mapping = map_reference(days, y, reference, product, noise)
    if mapping is None:
        return value, sd
    mapped, mapped_sd = mapping
    distance = nearest_observation(y)
    supported = distance <= MAX_DISTANCE
    usable = supported & np.isfinite(mapped) & ((days - pd.Timestamp("2000-01-01")).days % step == 0)

    if strategy == "residual":
        difference = np.where(usable, np.clip(mapped - value, -0.25, 0.25), np.nan)
        correction = np.nan_to_num(fill_short_gaps(difference)) * gain * np.minimum(1.0, distance / 16.0)
        return np.clip(value + correction, -1, 1), np.where(np.abs(correction) > 1e-12, np.nan, sd)

    if strategy == "observation":
        extra = np.where(usable & ~np.isfinite(y), np.clip(mapped, -1, 1), np.nan)
        variance = mapped_sd**2 * gain**2 * max(1.0, 16.0 / step) / np.maximum(reference_quality, 0.2)
        value, sd = run(days, y, quality, product, noise, extra=extra, extra_variance=variance)
    elif strategy == "driver":
        climatology = harmonic_curve(harmonic_design(days, noise.harmonics), mapped, days < CALIBRATION_END)
        anomaly = fill_short_gaps(np.where(usable, to_state(mapped) - to_state(climatology), np.nan))
        limit = MAX_DRIVER_CHANGE / step
        change = np.clip(np.nan_to_num(np.diff(anomaly, prepend=np.nan)), -limit, limit)
        value, sd = run(days, y, quality, product, noise, drive=change * gain)
    else:
        raise ValueError(strategy)
    return np.where(supported, value, np.nan), np.where(supported, sd, np.nan)
