from calendar import isleap

import numpy as np

from .config import DAYS, INDICES, STAGES, WEATHER
from .dormancy import day_length, detect_dormancy, fill_gaps


class Seasons:
    def __init__(self, meta, weather, indices, observed, dates):
        n = len(meta)
        assert (
            weather.shape == (n, DAYS, len(WEATHER))
            and indices.shape == (n, DAYS, len(INDICES))
            and observed.shape == (n, DAYS)
            and dates.shape == (n, len(STAGES))
        )
        self.meta = meta.reset_index(drop=True)
        self.series = np.concatenate([weather, indices], axis=2).astype(np.float32)
        gdd = weather[:, :, WEATHER.index("GDD")].astype(float)
        self.gdd = np.clip(np.nan_to_num(gdd), 0, None)
        self.observed = np.asarray(observed, np.float32)
        self.dates = np.asarray(dates, float)
        self.first_doy = np.array([213 + isleap(int(y)) for y in self.meta["year"]])
        self.photoperiod = day_length(self.meta["lat"].to_numpy(float), self.meta["year"], self.first_doy)
        self.dormancy = detect_dormancy(fill_gaps(gdd), self.meta["year"], self.photoperiod)

    def __len__(self):
        return len(self.meta)
