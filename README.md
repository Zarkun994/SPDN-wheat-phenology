# SPDN for winter wheat phenology

The Stagewise Phenology Distillation Network (SPDN) estimates ten winter wheat stage dates. A calendar encoder estimates sowing and maturity. The model then aligns daily satellite and weather observations to the estimated season and predicts eight intermediate dates. During training, an autoregressive teacher guides a parallel student.

This repository contains the core model and a separate vegetation index reconstruction module. The study data, fitted weights, experimental splits, benchmark runners and map production pipeline are outside its scope.

## Installation

Run the following command from the repository root.

```bash
python -m pip install -r requirements.txt
```

## Data layout

Each row represents one growing season. The daily grid begins on 1 August of the sowing year and ends on 31 August of the following year. Use 397 positions. If the following year has no 29 February, pad the last position with NaN in the daily series and zero in the observation mask.

| Argument | Shape | Meaning |
| --- | --- | --- |
| `meta` | n rows | pandas DataFrame with `year` (sowing year) and `lat` (latitude in degrees). Include `wheat_type` and `region` for training rows. Their entries can be missing for prediction rows. |
| `weather` | (n, 397, 4) | Daily GDD, radiation, potential evapotranspiration and soil water content, in that order |
| `indices` | (n, 397, 2) | Daily reconstructed NDVI and NDWI |
| `observed` | (n, 397) | Binary indicator of an actual satellite observation. Use zero for reconstructed-only days and padding. |
| `dates` | (n, 10) | Continuous day of year starting at 1 on 1 January of the sowing year. Add the number of days in the sowing year to dates in the next year. Use NaN for missing stages and all unknown target dates. |

Stage order is sowing, emergence, trefoil, tillering, jointing, booting, heading, flowering, milky ripe and maturing.

Use nonempty, disjoint training, validation and target index arrays. Provide both sowing and maturity for training and validation, at least one observation of each stage within training, and intermediate labels for validation. Each season needs valid GDD observations. Each daily channel should have finite values and nonzero variance in training.

## Training and prediction

Run this example from the `SPDN` directory after preparing the arrays described above. The variables `train`, `validation` and `target` hold integer row positions.

```python
from spdn import SPDN, Seasons

seasons = Seasons(meta, weather, indices, observed, dates)
model = SPDN(seasons, device="cpu").fit(train, validation, seed=42)
stage_dates = model.predict(target)
```

The result has shape `(len(target), 10)`. The current interface predicts rows already present in `Seasons`. It does not export a standalone model for inference on a new raster.

Wheat type and region affect the sampling weights of training seasons. The decoder builds a shared interval template from the training dates. Prediction uses no target wheat type or neighboring station records. Photoperiod is calculated from latitude and date.

## Vegetation index reconstruction

The independent and reference-assisted methods are in `VI_reconstruction/dhr_ekf_rts.py`. Run the following example from the `VI_reconstruction` directory. Supply a daily pandas DatetimeIndex, raw index values with NaN on missing days and quality weights between zero and one. Retain the original observation mask before filling gaps.

```python
from dhr_ekf_rts import reconstruct

daily_ndvi, uncertainty = reconstruct(days, raw_ndvi, quality, product="L30")
```

Reconstruct NDWI separately. The reconstruction defaults are starting values and may require calibration for other products or data periods.
