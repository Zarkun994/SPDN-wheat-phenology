from calendar import isleap

import numpy as np

from .config import COLD_GDD, DAYS, MIN_DORMANCY, PERSISTENCE, VERNALIZATION_GDD, WARM_GDD


def day_length(lat, sowing_year, first_doy):
    out = np.zeros((len(lat), DAYS))
    for i, year in enumerate(sowing_year):
        n = 396 + isleap(int(year) + 1)
        doy = first_doy[i] + np.arange(DAYS)
        doy = np.where(doy > 365 + isleap(int(year)), doy - 365 - isleap(int(year)), doy)
        declination = 0.409 * np.sin(2.0 * np.pi * doy / 365.0 - 1.39)
        hours = np.arccos(np.clip(-np.tan(np.radians(lat[i])) * np.tan(declination), -1.0, 1.0))
        out[i] = 24.0 / np.pi * hours
        out[i, n:] = out[i, n - 1]
    return out


def fill_gaps(x):
    out, day = x.copy(), np.arange(x.shape[1])
    for row in out:
        known = np.isfinite(row)
        row[:] = np.interp(day, day[known], row[known])
    return out


def moving_average(x, days):
    return np.convolve(x, np.ones(days) / days, mode="same")


def starts_run(condition):
    full = np.convolve(condition.astype(int), np.ones(PERSISTENCE, int), mode="valid") == PERSISTENCE
    return np.append(full, np.zeros(PERSISTENCE - 1, bool))


def detect_dormancy(gdd, sowing_year, photoperiod):
    onset, green_up = np.zeros(len(gdd), int), np.zeros(len(gdd), int)
    cold_days, vernalization_days = np.zeros(len(gdd)), np.zeros(len(gdd))
    october, first = 61, 92
    for i, (daily, year) in enumerate(zip(gdd, sowing_year)):
        last = 272 + isleap(int(year) + 1)
        smooth = moving_average(daily, 5)
        cold = np.flatnonzero(starts_run(smooth[first : last + 1] < COLD_GDD))
        if len(cold):
            end_of_cold = first + cold[-1] + PERSISTENCE - 1
            warm = np.flatnonzero(starts_run(smooth > WARM_GDD)[end_of_cold + 1 : last + 1])
            onset[i] = first + cold[0]
            green_up[i] = end_of_cold + 1 + warm[0] if len(warm) else last
        else:
            onset[i] = green_up[i] = first + np.argmin(moving_average(daily, 31)[first : last + 1])
        cold_days[i] = (smooth[first : last + 1] < COLD_GDD).sum()
        winter = daily[october : green_up[i] + 1]
        vernalization_days[i] = ((winter > 0) & (winter <= VERNALIZATION_GDD)).sum()
    return dict(
        onset=onset,
        green_up=green_up,
        distinct=green_up - onset >= MIN_DORMANCY,
        cold_days=cold_days,
        vernalization_days=vernalization_days,
        photoperiod=photoperiod[np.arange(len(gdd)), green_up],
    )
