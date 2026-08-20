# Predicting Next-Day Wildfire Risk in Lebanon from Free Satellite and Weather Data

**Dani Salman** — danisalman553@gmail.com
LebNet Tech Fellows — Project Option 2: AI for Lebanon

---

## 1. Abstract

Lebanon burns every summer, and the Civil Defence has no predictive tool for
deciding where to stage crews. I built a machine-learning model that scores
every 0.1-degree cell in Lebanon each day for the probability that a wildfire
will be detected there the following day, using only free data: NASA FIRMS
satellite fire detections as labels and NASA POWER reanalysis weather as
features. Over a strictly held-out 2024-2025 test period, patrolling the 1% of
cell-days the model ranks highest captures 8.7% of all fires — roughly nine
times random targeting — rising to 49.3% of fires at 10% patrol coverage. The
model reaches ROC-AUC 0.81 against 0.68 for a seasonal climatology baseline. An
ablation shows weather alone still carries real signal (5.6x lift over random)
independent of fire-history autocorrelation. A robustness analysis uncovered
that fires in South Lebanon during the 2023-24 conflict inflate the raw test
scores; all headline figures reported here have those cell-days removed. The
entire pipeline runs on a laptop CPU in minutes.

## 2. Introduction and Problem Statement

Lebanon's fire season runs July through October and peaks in October — a
pattern clearly visible in six years of satellite detections. The October 2019
fires were severe enough to become a political event. Since then the Civil
Defence has been hollowed out by the economic collapse: fewer crews, less fuel,
older equipment. Resources are not merely scarce, they are scarce *and*
undirected. There is no operational fire-risk forecast for Lebanon.

The goal of this project was therefore not to detect fires — satellites already
do that — but to **rank** locations by tomorrow's ignition risk, so that
whatever crews exist can be positioned before a fire starts rather than
dispatched after one is reported.

Two constraints shaped the design. First, any tool that depends on paid data or
GPU infrastructure will not be adopted by an under-funded public agency, so I
restricted myself to sources that are free and need no institutional account.
Second, the deliverable had to be honest about uncertainty: a risk map that
looks confident but is not calibrated is worse than no map.

## 3. Methodology

**Labels.** NASA FIRMS VIIRS S-NPP active-fire detections (375 m, 2012-present)
for the Lebanon bounding box, 2020-2025. Of 6,814 raw detections I kept the
5,750 that are `type == 0` (presumed vegetation fire, excluding volcanoes,
static industrial sources and offshore) with nominal or high confidence.

**Features.** NASA POWER daily reanalysis at each grid-cell centre: maximum and
minimum temperature, relative humidity, maximum wind speed, precipitation, and
downward solar radiation. POWER also returns point elevation, which I kept as a
terrain feature and used to drop 20 sea cells. From these I derived:

- **Vapour-pressure deficit** (Tetens equation), combining temperature and
  humidity into one physically meaningful measure of how thirsty the air is —
  a stronger fire predictor than either variable alone.
- **Accumulated dryness**: rolling precipitation totals and mean VPD,
  temperature and humidity over 7, 14 and 30 days.
- **Consecutive dry days** since the last rainfall above 1 mm.
- **Recent fire activity** in the same cell over the prior 7 and 30 days,
  lagged by one day so a label never leaks into its own feature.
- **Seasonality** as sine/cosine of day-of-year, plus month.

**Task and splits.** Binary classification: given everything observable up to
and including day *t* for a cell, will VIIRS detect a fire there on day *t+1*?
Splits are strictly temporal — train 2020-2022, validate 2023, test 2024-2025.
A random split would leak future weather backwards through the rolling windows
and produce a meaningless score.

**Model.** LightGBM gradient-boosted trees, early-stopped on validation
average precision.

**Metrics.** Only 0.64% of cell-days see a fire, so accuracy is useless —
predicting "no fire" everywhere scores above 99%. I report PR-AUC as the
primary metric and, as the operationally meaningful one, **top-k% capture**: if
crews patrol the k% of cell-days the model ranks riskiest, what share of real
fires do they reach?

## 4. Implementation and Results

The final dataset is 507,835 cell-days across 235 land cells and 2,192 days,
with a 0.64% positive rate. Everything ran on an i7 CPU; no GPU was used at any
point, and the full pipeline from empty directory to trained model takes under
ten minutes excluding downloads.

**Test-set performance (2024-2025, unseen):**

| Model | PR-AUC | ROC-AUC | capture @ 1% | @ 5% | @ 10% |
|---|---|---|---|---|---|
| Full (weather + fire history) | 0.064 | 0.839 | 15.4% | 39.8% | 56.3% |
| Weather only | 0.027 | 0.806 | 5.6% | 26.1% | 45.6% |
| Climatology baseline | 0.012 | 0.675 | 1.3% | 5.5% | 14.9% |

The climatology baseline predicts each month's historical fire rate from the
training years. Beating it is the real bar, because "fires happen in summer" is
not a useful model. The full model roughly quintuples its PR-AUC.

**Ablation.** Feature importance is dominated by recent-fire history, which
raised the concern that the model was simply exploiting autocorrelation — of
little use for a cell that is not already burning. Removing those three
features entirely still yields ROC-AUC 0.806 and 5.6x lift over random,
confirming that weather and terrain carry genuine independent signal. The
strongest non-history features are 14-day mean maximum temperature, 7-day mean
VPD, and 30-day mean humidity — accumulated dryness, as expected.

**Robustness — the conflict confound.** The test window overlaps the 2023-24
Israel-Hezbollah war, and VIIRS cannot distinguish a shelling-ignited fire from
a drought-driven one. Disaggregating by region revealed the problem plainly:
South Lebanon (below 33.5°N) averaged about 141 fire cell-days per year in
2020-2023, then jumped to 377 in 2024, while the rest of the country stayed
flat (354 in 2024 against 440 and 477 in 2020 and 2021). October 2024 alone
produced 151 fire cell-days in the south. The anomaly is conflict, not weather.

Re-scoring with those 21,960 cell-days removed drops top-1% capture from 15.4%
to **8.7%** and roughly halves PR-AUC, while ROC-AUC holds at 0.81. A
meaningful share of the raw headline was therefore wartime clustering. The
conservative figures are the ones I report as the result.

**Precision and false alarms.** Capture rate alone flatters any model on an
imbalanced problem, so the table below gives the other half of the picture —
what a crew commander would actually experience. Figures are conflict-excluded.

| Patrol effort | Cell-days flagged | Fires found | Precision | False alarms | Recall | Lift |
|---|---|---|---|---|---|---|
| top 1% | 1,495 | 71 | 4.75% | **95.3%** | 8.7% | 8.7x |
| top 5% | 7,479 | 269 | 3.60% | 96.4% | 33.0% | 6.6x |
| top 10% | 14,959 | 401 | 2.68% | 97.3% | 49.3% | 4.9x |

Roughly 95% of the cell-days the model ranks highest see no fire. This is the
honest headline limitation: the model is a **ranking tool, not a reliable
predictor of individual fires**. Its value is that it concentrates risk five to
nine times better than random, not that its alerts are trustworthy one by one.
That distinction matters for how it would be used — pre-positioning a crew in a
flagged area is cheap and buys response time, whereas any workflow requiring
each alert to be actioned individually would collapse under this false-alarm
rate.

## 5. Discussion and Analysis

The practical claim is modest but real: with 10% patrol coverage the model
reaches about half of all fires, against 15% for a seasonal rule of thumb. For
an agency choosing where to place a handful of trucks on an October morning,
that is a usable improvement, and it costs nothing to run.

The robustness finding is the result I did not expect and the one I trust most.
It would have been easy to report 15.4% and move on; disaggregating by region
turned a flattering number into a defensible one. It also illustrates a general
hazard in humanitarian ML — remote-sensing labels inherit whatever else was
happening on the ground, and a test period is never just a test period.

The honest limitations are:

- **Label noise.** The `type == 0` filter removes volcanoes and industrial heat
  sources but not agricultural crop-residue burning, which is common in the
  Bekaa. Some positives are deliberate, controlled, and not a Civil Defence
  concern.
- **Coarse weather.** NASA POWER's ~0.5-degree grid gives only 12-20 distinct
  weather boxes over Lebanon, so neighbouring cells share values, and its
  smoothed elevation peaks at 1,429 m where Lebanon reaches 3,088 m. I
  originally used Open-Meteo ERA5 at ~11 km, but its free tier rate-limited the
  bulk download partway through; POWER was the reliable fallback. Finer weather
  is the single highest-value improvement available.
- **Dirty negatives.** Cloud cover and revisit gaps mean some real fires went
  undetected and are labelled non-fire, which depresses measured performance.
- **No ignition cause.** Most Lebanese fires are human-caused; the model sees
  only conditions, never intent.
- **Deployment gap.** Features use *observed* day-*t* weather. A live system
  would substitute a day-*t+1* forecast and inherit its error.
- **Temporal validation only.** I hold out future time but not unseen
  locations, and latitude and longitude rank fourth and fifth by gain. The
  model may therefore be partly memorising *which* cells burn rather than
  learning *when* conditions are dangerous. This is defensible for the intended
  use — the system is deployed on the same cells it trained on — but it means
  the results should not be read as generalising to a new region.

Future work, in order of expected value: finer-resolution weather; land-cover
and fuel-type layers; explicitly modelling agricultural burning as a separate
class; and a proper calibration analysis so the output can be read as a
probability rather than only as a ranking.

## 6. Reflection on Learnings

The most valuable lesson was that **data acquisition, not modelling, is the
project**. The LightGBM step took minutes. Getting clean labels and matching
weather took most of the day, and every real setback lived there: the FIRMS API
capping requests at five-day windows, so six years needed about 440 calls;
Open-Meteo returning HTTP 429 mid-download after I batched requests too
aggressively; NASA POWER's regional endpoint refusing a bounding box smaller
than two degrees. Each forced a redesign. Building every fetcher to cache and
resume was what made those pivots survivable — I never lost completed work.

The most rewarding moment was the conflict analysis. I noticed 2024 had
anomalously many detections, and rather than treating it as noise I
disaggregated by region and found the signature of the war. Discovering that my
best number was partly an artefact, and reporting the lower one, taught me more
about doing this honestly than any modelling technique in the project.

I was also reminded how easy it is to be fooled by a metric. My first run
scored above 99% accuracy, which meant nothing at a 0.64% base rate. Choosing
top-k% capture as the headline forced me to state what the model is actually
*for* — and that framing did more for the work than any hyperparameter did.

If I did it again I would spend the first hour purely on data reconnaissance,
testing every endpoint's limits before writing a single fetcher.

---

### Figures

| File | Shows |
|---|---|
| `capture_curve.png` | Fires caught vs share of area patrolled (headline) |
| `conflict_confound.png` | The 2024 South Lebanon anomaly |
| `feature_importance.png` | Top 20 features by gain |
| `risk_map_static.png` | Mean predicted risk by cell |
| `seasonal_fit.png` | Predicted vs actual fires by month |
| `risk_map.html` | Interactive risk map |

*Code and figures: REPO_URL*
