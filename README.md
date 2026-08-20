# Lebanon Next-Day Wildfire Risk

A machine-learning early-warning model that scores every 0.1-degree cell in
Lebanon each day for the probability that a wildfire will be detected there
**tomorrow**, so that scarce Civil Defence resources can be pre-positioned.

Built for the LebNet Tech Fellows capstone (Option 2: AI for Lebanon).

## Why

Lebanon burns every summer. The fire season runs July to October, peaking in
October, and Civil Defence is chronically under-resourced with no predictive
tool for deciding where to stage crews. Nothing operational exists for Lebanon.

## Headline result

Test period is **2024-2025**, entirely unseen during training.

| Patrol effort | Fires caught | Precision | False alarms | Lift |
|---|---|---|---|---|
| top 1% of cell-days | **8.7%** | 4.75% | 95.3% | 8.7x |
| top 5% | 33.0% | 3.60% | 96.4% | 6.6x |
| top 10% | 49.3% | 2.68% | 97.3% | 4.9x |

Those are the **conservative** numbers, with conflict-affected cell-days
removed (see Robustness). On the raw test set the capture figures are 15.4% /
39.8% / 56.3%.

Read the false-alarm column honestly: about 95% of the highest-ranked
cell-days see no fire. This is a **ranking tool, not a reliable predictor of
individual fires** — its value is concentrating risk 5-9x better than random,
which is useful for pre-positioning crews but would not support a workflow
that actions every alert.

| Model | PR-AUC | ROC-AUC | capture @ top 1% |
|---|---|---|---|
| Full (weather + fire history) | 0.064 | 0.839 | 15.4% |
| Weather only | 0.027 | 0.806 | 5.6% |
| Climatology baseline | 0.012 | 0.675 | 1.3% |

Base rate is 0.69%, so accuracy is meaningless here — predicting "no fire"
everywhere scores over 99%.

## Data

Both sources are free and need no paid account.

| Source | Auth | Use |
|---|---|---|
| [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) VIIRS S-NPP | free MAP_KEY by email | fire detections (labels) |
| [NASA POWER](https://power.larc.nasa.gov/) | none | daily weather + elevation |

6,814 raw detections over 2020-2025, filtered to 5,750 presumed vegetation
fires (`type == 0`, nominal/high confidence). Joined to a 235-land-cell grid
across 2,192 days: **507,835 cell-days, 0.64% positive**.

## Method

- **Target**: fire detected in this cell on day *t+1*
- **Features**: same-day weather, vapour-pressure deficit, rolling dryness over
  7/14/30 days, consecutive dry days, recent fire activity, seasonality
  (sin/cos day-of-year), elevation, coordinates
- **Split**: strictly temporal — train 2020-22, validate 2023, test 2024-25.
  A random split would leak future weather backwards.
- **Model**: LightGBM binary classifier

## Robustness

The test period overlaps the 2023-24 conflict. VIIRS cannot tell a
shelling-ignited fire from a drought-driven one. South Lebanon fire cell-days
averaged ~141/year in 2020-2023 then jumped to 377 in 2024, while the rest of
the country stayed flat — so the anomaly is conflict, not weather.

`src/robustness.py` re-scores with those cell-days removed. Performance drops
(top-1% capture 15.4% -> 8.7%) but stays well clear of both the climatology
baseline and random, and ROC-AUC is stable at 0.81. The conservative numbers
are the ones quoted above.

## Run it

```bash
pip install -r requirements.txt
echo "FIRMS_MAP_KEY=your_key" > .env      # free at firms.modaps.eosdis.nasa.gov/api/map_key/
python src/fetch_fires.py                 # ~440 requests, resumable
python src/fetch_weather.py               # 255 points, ~2 min
python src/build_dataset.py
python src/train.py
python src/make_map.py
python src/robustness.py
python src/make_pdf.py                    # optional: renders report/report.pdf
```

`src/config.py` holds shared settings (bounding box, date range, grid size) and
is imported by the others rather than run directly.

Runs entirely on CPU. No GPU required.

## Limitations

- **FIRMS detects agricultural burning too.** The `type == 0` filter removes
  volcanoes and static industrial sources but not crop-residue burning, which
  is common in the Bekaa. Some labels are therefore not wildfires.
- **Weather resolution is coarse.** NASA POWER's grid is ~0.5 degrees, so
  roughly 12-20 distinct weather boxes cover Lebanon; neighbouring cells share
  weather values. POWER's smoothed elevation also tops out at 1,429 m when
  Lebanon actually reaches 3,088 m.
- **Negatives are not clean.** Cloud cover and satellite revisit gaps mean some
  real fires were never detected and are labelled as non-fire.
- **No ignition-cause data**, so the model learns conditions, not human intent —
  and most Lebanese fires are human-caused.
- **Operational caveat**: features use observed day-*t* weather. A live
  deployment would substitute a day-*t+1* forecast, which carries its own error.
