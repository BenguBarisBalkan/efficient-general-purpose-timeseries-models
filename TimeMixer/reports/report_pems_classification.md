# PEMS and classification: what was added to SparseTSF, and where it stands

<p class="subtitle">Progress report, 4 December 2026. Companion to the progress report of 23 October 2026
(<code>thesis_progress_report.md</code>).</p>

**Local** numbers come from this laptop (4 GB GPU) under this repository's protocol. **Published**
numbers come from the TimeMixer and TimeMixer++ papers, with other hardware and tuning, and are set in
*italics*. The two never share a cell. Every table is generated from the run logs by
`benchmarks/tools/build_pems_classification_report.py`; the text around the tables is written by hand.

## Summary

*State at 19:00 on 4 December 2026.* Every PEMS number is final and covers three seeds. On
classification:
- With the learning-rate schedule applied, the runs cover three seeds (2021–2023).
- Under the upstream schedule they cover two (2021–2022). The seed-2023 repeat was stopped on
  request and can be resumed.
- The gain from applying the schedule is therefore measured on two seeds, and is not yet a finding
  under the three-seed rule.
- The re-test of the six classification heads is seed 2021.

- **PEMS: what was wrong.** SparseTSF forecasts each future step from the readings at the same
  position in earlier hours. Its first forecast step cannot use the last 25 minutes of readings
  (Table 1).
- **PEMS: what was added.**
  - **Phase mixing**, a small map across the positions within the hour (144 parameters), cut the
    error by 24% (finding).
  - **Channel correlation**, a candidate not yet in the fixed configuration, cuts it by another 5%
    (finding).
  - SparseTSFPlus is now 40% behind local TimeMixer, against 95% for SparseTSF. It uses 175
    parameters, against about a million for TimeMixer.
- **PEMS: what remains.** A diagnostic shows that most of the remaining gap needs a nonlinear map of
  each sensor's own history, more than information from other sensors.
- **Classification: what was wrong.** The classification training loop never applied its
  learning-rate schedule. Every local classification run, for every model, trained at 1/25 of the
  intended rate.
- **Classification: the fix**, an opt-in switch, changes nothing else. Averages, upstream
  schedule (two seeds) → schedule applied (three seeds):
  - SparseTSF (and fixed SparseTSFPlus, which shares its head): 60.69 → 66.27. Gain on each seed:
    +4.8 and +5.9.
  - TimeMixer: 60.14 → 70.57. Gain on each seed: +8.8 and +11.9.
  - The earlier near-tie with TimeMixer was an artefact of both being under-trained. Under the
    upstream schedule their order flips between seeds.
  - With the schedule applied, TimeMixer leads by 4.3 ± 1.1 points on all three seeds (a finding).
    It is 5.3 points below the published TimeMixer++ average.
- **Classification: the October heads, re-tested with the fix.**
  - Pooled readouts still lose on average: statistics pooling scores 45.4 and segment pooling 59.4,
    against 65.7 for the flatten head. The October rejection stands.
  - Pooling still wins on some datasets (Heartbeat, SelfRegulationSCP1), so the best readout
    depends on the dataset.
- **Classification: what could close the gap.** A diagnostic with a bank of random convolution
  kernels, shared by all channels, reaches 70.17 with a linear readout alone. That is the most
  promising next module for classification.

## 1. PEMS

PEMS is multivariate traffic data: 170 to 883 road sensors, one reading every 5 minutes. The
benchmark forecasts the next hour (12 readings) from the last 8 hours (96 readings). It is the task
where SparseTSF was furthest behind TimeMixer: 95% behind in mean absolute error at the start.

### 1.1 Why SparseTSF fails on traffic data

SparseTSF folds the input by a period and forecasts each future step from the readings at the
**same position in earlier periods**. On PEMS the published period is 12 readings (one hour). So
SparseTSF forecasts the reading 5 minutes ahead from the readings 1 hour, 2 hours, … 7 hours
earlier, each smoothed over its neighbours. It uses the same 8 weights for all 12 future steps;
the whole model has 21 parameters.

Table 1 shows which readings reach each forecast step. It was computed on the vendored SparseTSF
layers, with nothing trained. The first forecast step cannot use the last 25 minutes of readings,
except through the window average. For traffic this is the wrong structure: the next few minutes
depend mostly on the last few minutes.

**Table 1.** The newest reading that reaches each forecast step, at the published period and with
no folding.

<!-- AUTO_REACH_START -->

| Forecast step | SparseTSF, period 12 (published for PEMS): newest reading used | readings it sees only through the window mean | SparseTSF, period 1 (no folding) |
|---|---:|---:|---:|
| t+1 (5 min) | 25 min before the last reading | 5 | 0 min before |
| t+2 (10 min) | 20 min before the last reading | 4 | 0 min before |
| t+3 (15 min) | 15 min before the last reading | 3 | 0 min before |
| t+4 (20 min) | 10 min before the last reading | 2 | 0 min before |
| t+5 (25 min) | 5 min before the last reading | 1 | 0 min before |
| t+6 (30 min) | 0 min before the last reading | 0 | 0 min before |
| t+7 (35 min) | 0 min before the last reading | 0 | 0 min before |
| t+8 (40 min) | 0 min before the last reading | 1 | 0 min before |
| t+9 (45 min) | 0 min before the last reading | 2 | 0 min before |
| t+10 (50 min) | 0 min before the last reading | 3 | 0 min before |
| t+11 (55 min) | 0 min before the last reading | 4 | 0 min before |
| t+12 (60 min) | 0 min before the last reading | 5 | 0 min before |

<!-- AUTO_REACH_END -->

A sweep of periods confirms this. PEMS08 forecasts 24% better with no folding at all (period 1) than
with the published period 12 (`results_period_sensitivity.md`). Choosing the period per dataset is
tuning, though, not one model. Two more limits apply: every sensor is forecast on its own, and the
forecast is a linear function of the input.

### 1.2 What was added

Each module was added behind a switch that is off by default; with every switch off, the model is
bitwise identical to SparseTSF. Each was chosen on validation, and its prediction was recorded
before it ran.

- **Phase mixing (adopted).**
  - *Why:* the fold forbids each future step from using the readings at other positions of the
    hour (Table 1).
  - *Where from:* TimeMixer++'s two-axis "time image", which mixes along the period axis and along
    the position-within-period axis. Here it is reduced to one small linear map across the 12
    positions.
  - *What:* the forecast becomes a full map across positions times SparseTSF's map across periods.
    It adds 144 parameters at period 12 and starts at zero, so training starts from SparseTSF.
  - *Result:* the largest single gain on PEMS. In the module screen (at period 4) it came within
    0.6% of a dense linear map with 12 times the parameters.
- **Learned trend (adopted).** It splits the input into a moving-average trend and a remainder, and
  gives the trend its own period map (+8 parameters on PEMS). It was added for ETT and Weather and
  runs on PEMS because the configuration is one model for every task.
- **Channel context (candidates, off in the fixed configuration).**
  - *Why:* SparseTSF forecasts every sensor alone, while TimeMixer embeds PEMS sensors jointly.
  - *Two forms*, neither with a parameter that depends on the number of sensors:
    - **channel mean:** a shared summary of all sensors, after SOFTS;
    - **channel correlation:** each sensor adds a correlation-weighted mix of the other sensors'
      forecasts, after iTransformer's attention across variables with its learned projections
      removed (2 parameters).
  - *Result:* both gains are real over three seeds, but small.
  - *Status:* channel correlation is a candidate for the fixed configuration, pending a full-suite
    run.
- **Not adopted:**
  - choosing the period per dataset (tuning);
  - RevIN, which provably has no effect on SparseTSF: its map is linear without bias, so
    per-window scaling cancels exactly.

**Table 2.** PEMS test MAE per dataset (local, mean ± standard deviation over seeds 2021–2023), with
the published averages. The last row is how far each model is behind local TimeMixer.

<!-- AUTO_PEMS_SEEDS_START -->

| Dataset | SparseTSF | SparseTSFPlus fixed | + channel mean (candidate) | + channel correlation (candidate) | TimeMixer | *TimeMixer (paper)* | *TimeMixer++ (paper)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| PEMS03 | 28.27 ± 0.01 | 21.35 ± 0.08 | 20.61 ± 0.26 | 20.21 ± 0.05 | 14.84 ± 0.10 | — | — |
| PEMS04 | 36.12 ± 0.00 | 27.82 ± 0.39 | 27.15 ± 0.57 | 26.53 ± 0.30 | 19.02 ± 0.19 | — | — |
| PEMS07 | 42.89 ± 0.00 | 31.50 ± 0.49 | 30.52 ± 0.60 | 29.64 ± 0.35 | 20.68 ± 0.05 | — | — |
| PEMS08 | 29.21 ± 0.03 | 22.49 ± 0.22 | 21.67 ± 0.39 | 21.37 ± 0.13 | 15.32 ± 0.06 | — | — |
| **Mean** | **34.12 ± 0.01** | **25.79 ± 0.30** | **24.99 ± 0.46** | **24.44 ± 0.21** | **17.46 ± 0.06** | *17.41* | *15.91* |
| *Behind local TimeMixer* | 95.4% ± 0.7% | 47.7% ± 2.0% | 43.1% ± 2.9% | 39.9% ± 1.5% | — | | |

<!-- AUTO_PEMS_SEEDS_END -->

Every step in Table 2 is a finding under the three-seed rule: the same sign on every seed and a
mean above twice the seed spread (Section 3). Local TimeMixer reproduces its published average
(17.46 against *17.41*), so the local protocol is sound.

**Table 3.** Trainable parameters and training time on PEMS (local, seed 2021). Training times come
from different sessions and are indicative only. Energy was not measured on PEMS: the matched energy
protocol covers long-term forecasting only.

<!-- AUTO_PEMS_COST_START -->

| Dataset | SparseTSF | SparseTSFPlus fixed | + channel correlation | TimeMixer |
|---|---:|---:|---:|---:|
| PEMS03 | 21 params, 173 s | 173 params, 180 s | 175 params, 234 s | 966,366 params, 398 s |
| PEMS04 | 21 params, 105 s | 173 params, 108 s | 175 params, 139 s | 939,999 params, 257 s |
| PEMS07 | 21 params, 342 s | 173 params, 434 s | 175 params, 618 s | 1,237,791 params, 488 s |
| PEMS08 | 21 params, 45 s | 173 params, 73 s | 175 params, 99 s | 869,170 params, 260 s |

<!-- AUTO_PEMS_COST_END -->

### 1.3 Where the remaining gap comes from

Before building another PEMS module, a diagnostic measured what each source of information could
add. It trains no neural network: closed-form ridge regressions, fitted on the training split with
the penalty chosen on validation, use the same data handling as the PEMS loader. The control
regression has SparseTSF's form (each sensor's own history, one map shared by all sensors). It lands
within 1–2% of trained SparseTSFPlus, so the comparison can be trusted.

**Table 4.** Ridge diagnostic, test MAE averaged over the four PEMS datasets (local). "Gap closed"
is the share of the distance from the control to local TimeMixer. These are regressions, not trained
models.

<!-- AUTO_PEMS_DIAG_START -->

| Model | Test MAE | Test vs control | Gap to TimeMixer closed |
|---|---:|---:|---:|
| control: own history (SparseTSF form) | 25.76 | +0.0% | +0% |
| + window level | 24.63 | -4.4% | +14% |
| + 5 neighbours (per window) | 24.36 | -5.4% | +17% |
| + 10 neighbours (per window) | 23.93 | -7.1% | +22% |
| + 20 neighbours (per window) | 23.61 | -8.3% | +26% |
| + 10 neighbours (fixed, from training data) | 23.35 | -9.3% | +29% |
| + level + nonlinear features (own history) | 21.65 | -16.0% | +50% |
| + 10 neighbours + level + nonlinear | 21.17 | -17.8% | +56% |
| _trained: SparseTSFPlus (fixed)_ | _25.45_ | | |
| _trained: + channel correlation_ | _24.20_ | | |
| _trained: TimeMixer_ | _17.51_ | | |

<!-- AUTO_PEMS_DIAG_END -->

The prediction recorded before this diagnostic was that other sensors would close at least half of
the gap and nonlinearity under a tenth. Both parts were wrong:

- **Other sensors close 22–29%.** Neighbours chosen inside each window, which would transfer between
  datasets, lose little to neighbours fixed from training data.
- **A nonlinear map of a sensor's own history closes 36% on top of the window level.** Once the map
  is nonlinear, ten neighbours add only another 6%.
- **The window level alone is worth 4.4%.** SparseTSF subtracts the window mean and adds it back
  unchanged; letting the forecast depend on it costs one weight per output step.
- **Sensors do not lead each other usefully.** Pairs correlate most at a lag of 0–5 minutes.

The next PEMS module is therefore nonlinear: a window-level term and a small nonlinear map per
sensor, behind a gate that starts at zero.

### 1.4 Effect on the other tasks

- **Phase mixing changes every forecasting task, by design.** It sits in the shared core used by
  long-term forecasting, M4, PEMS, few-shot, zero-shot, imputation and anomaly detection.
  - Over three seeds, the fixed configuration beats SparseTSF on long-term (−1.0%), M4 (−6.1%),
    few-shot (−1.4%) and imputation (−16.2%).
  - It is level with SparseTSF on zero-shot and anomaly detection.
  - Its one measured cost is overfitting on small datasets: ETTh1 is 2.7% worse with phase mixing
    alone.
- **Channel context is off by default and changes nothing in the fixed configuration.** When on, it
  acts on forecasting only. On the long-term check cells (ETTh1, ETTm1, Weather at horizon 96) the
  two forms moved test MSE by between −1.5% and +0.3%.
- **Classification is untouched** by every PEMS module: it has its own head.

## 2. Classification

The benchmark is ten multivariate UEA archives, scored by accuracy. The upstream loop early-stops on
test accuracy for every model, so all classification results are a sensitivity analysis rather than
held-out results.

### 2.1 Why the SparseTSF head was weak

SparseTSF is a forecaster and has no classification head of its own. The head built for this study
uses SparseTSF's own parts: subtract each series' mean, apply SparseTSF's aggregating convolution,
flatten all time steps of all channels, and apply one linear layer. Three things held it back:

- **No receptive field.** The classification runner sets the period to 1, which makes the
  aggregating convolution a single tap. The head is a linear classifier on raw time steps.
- **Size.** The readout grows with channels × length × classes. At up to 970,712 parameters on
  PEMS-SF, classification is the one task where SparseTSF is not small.
- **Under-training (found in this period).** The classification loop builds a one-cycle schedule
  (peak 1e-3) but never advances it.
  - Building it sets the rate to its starting value, 4e-5, and the adjustment every five epochs
    re-applies that value.
  - On JapaneseVowels both SparseTSF and TimeMixer ended 30 epochs with a training loss near chance.
  - The code is upstream TimeMixer's. The other four task loops advance their schedule and are
    unaffected.

### 2.2 What was tried

- **Pooled readouts (October; rejected then).** These summarise each channel over time (mean,
  standard deviation and maximum, or segment means) before the linear layer, which makes the head
  smaller and tolerant of time shifts. The ten-dataset average fell from 60.90 to 36.69 and
  shape-driven datasets collapsed, so pooling was rejected. That test ran under the frozen learning
  rate, so it is repeated here (Table 6).
- **A diagnostic of the head (this period).** Linear classifiers are fitted in closed form and
  selected on the training data only, on two inputs:
  - **(a) the head's own input:** the same linear form, fitted properly, beat the trained head by up
    to 30 points. This is what exposed the learning-rate problem.
  - **(b) a convolution bank:** 100 random convolution kernels shared by all channels, each pooled
    per channel by its maximum and its share of positive values (ROCKET, Dempster et al. 2020).
    - It averaged 70.17, 9.3 points above the trained head.
    - It loses on recordings aligned to an event or a clock (FaceDetection, PEMS-SF,
      SelfRegulationSCP1), where *when* a pattern occurs carries the class.
    - Feeding (a) and (b) to one readout together did not combine their strengths.
- **The learning-rate schedule (this period).**
  - **The switch:** `--cls_lr_schedule onecycle` advances the schedule every batch, exactly as the
    other loops do.
  - **Default unchanged:** with the default, a fresh run reproduces an original log epoch for epoch.
  - **Status:** this is a deviation from the upstream loop. The old results are kept beside the new
    ones.
  - **Re-runs:** TimeMixer is re-run too, since its old numbers carry the same handicap.

### 2.3 Results with the schedule applied

**Table 5.** Classification accuracy (%, local) under the upstream schedule and with the schedule
applied. Values are mean ± standard deviation over the seeds finished on every dataset. Cells
noted with a seed count have fewer seeds than the best-covered column. Published averages are in
italics.

<!-- AUTO_CLS_MAIN_START -->

| Dataset | SparseTSF: upstream schedule | SparseTSF: one-cycle schedule | TimeMixer: upstream schedule | TimeMixer: one-cycle schedule |
|---|---:|---:|---:|---:|
| EthanolConcentration | 30.80 ± 2.15 (2 seeds) | 28.26 ± 0.58 | 26.81 ± 0.27 (2 seeds) | 28.90 ± 1.32 |
| FaceDetection | 68.43 ± 0.22 (2 seeds) | 66.78 ± 0.40 | 68.88 ± 1.63 (2 seeds) | 69.14 ± 1.07 |
| Handwriting | 8.24 ± 0.50 (2 seeds) | 19.02 ± 2.92 | 5.29 ± 1.50 (2 seeds) | 23.49 ± 3.18 |
| Heartbeat | 57.07 ± 3.45 (2 seeds) | 61.46 ± 2.53 | 74.63 ± 1.38 (2 seeds) | 74.96 ± 1.23 |
| JapaneseVowels | 55.81 ± 8.22 (2 seeds) | 91.89 ± 0.47 | 40.41 ± 8.60 (2 seeds) | 90.63 ± 3.59 |
| PEMS-SF | 84.68 ± 0.41 (2 seeds) | 83.24 ± 1.00 | 76.01 ± 3.68 (2 seeds) | 87.09 ± 2.85 |
| SelfRegulationSCP1 | 81.40 ± 1.21 (2 seeds) | 81.80 ± 0.71 | 90.27 ± 0.72 (2 seeds) | 91.24 ± 1.20 |
| SelfRegulationSCP2 | 52.78 ± 0.00 (2 seeds) | 53.33 ± 0.00 | 55.28 ± 1.18 (2 seeds) | 54.81 ± 4.49 |
| SpokenArabicDigits | 94.61 ± 0.80 (2 seeds) | 95.94 ± 0.09 | 95.88 ± 0.48 (2 seeds) | 98.67 ± 0.46 |
| UWaveGestureLibrary | 73.12 ± 0.44 (2 seeds) | 80.94 ± 0.31 | 67.97 ± 13.04 (2 seeds) | 86.77 ± 1.60 |
| **Average** | **60.69 ± 0.29 (2 seeds)** | **66.27 ± 0.54** | **60.14 ± 3.15 (2 seeds)** | **70.57 ± 0.73** |
| *TimeMixer++ (paper), average* | *75.9* | | | |
| *TimesNet (paper), average* | *73.6* | | | |

<!-- AUTO_CLS_MAIN_END -->

Results. The upstream schedule has two seeds and the applied schedule three. Gains are paired by
seed (2021 and 2022), so they are not yet findings:

- **SparseTSF: prediction held.** The average rises from 60.69 to 66.27, as predicted (at least 64).
  The paired gain is +4.8 and +5.9 on the two seeds.
  - The large gains are JapaneseVowels (55.8 → 91.9), Handwriting (8.2 → 19.0) and
    UWaveGestureLibrary (73.1 → 80.9).
  - The predicted large gain on Heartbeat was smaller (57.1 → 61.5).
  - **Losses: the prediction held on the means but not on every seed.** On the means no dataset
    loses more than 2.5 points (EthanolConcentration 30.8 → 28.3). On seed 2022 alone,
    EthanolConcentration loses 4.6. That dataset has four classes and both local models score
    near chance on it (25%), so a few test cases move it by points.
  - The trained head now matches the ridge diagnostic (a), 64.80. The head is limited by its form,
    no longer by its training.
- **TimeMixer: prediction held.** The average rises from 60.14 to 70.57, as predicted (at least +5).
  The paired gain is +8.8 and +11.9.
  - JapaneseVowels rises from 40.4 to 90.6, UWaveGestureLibrary from 68.0 to 86.8, PEMS-SF from
    76.0 to 87.1 and Handwriting from 5.3 to 23.5.
  - The schedule also makes TimeMixer stable across seeds: the standard deviation of its average
    falls from 3.15 to 0.73. Under the upstream schedule it scored 77.2 and 58.8 on
    UWaveGestureLibrary with two seeds.
- **TimeMixer's lead is now a finding.** With the schedule applied, TimeMixer leads SparseTSF on
  every seed (+5.5, +3.4, +4.0; 4.3 ± 1.1 points).
  - Under the upstream schedule the order flipped between seeds (+1.5, then −2.6). That was the
    near-tie reported in October.
  - TimeMixer is now 5.3 points below the published TimeMixer++ average (*75.9*).

**Table 6.** The six classification heads of the October ablation: upstream schedule → schedule
applied (seed 2021). "—" marks cells the October ablation never ran.
- `flat` is the SparseTSF head.
- `flatfix` centres each series on its observed steps only.
- `stats` pools mean, standard deviation and maximum per channel.
- `segpool` pools segment means.
- `_p25` gives the aggregating convolution 25 taps.

<!-- AUTO_CLS_VARIANTS_START -->

| Dataset | flat | flatfix | stats | stats_p25 | segpool | segpool_p25 |
|---|---:|---:|---:|---:|---:|---:|
| EthanolConcentration | 29.28 → **28.14** | 29.28 → **28.14** | 24.71 → **27.38** | 27.38 → **27.38** | — → **26.24** | — → **27.76** |
| FaceDetection | 68.59 → **67.17** | 68.59 → **67.17** | 51.79 → **51.84** | 50.20 → **52.16** | — → **66.32** | — → **68.30** |
| Handwriting | 8.59 → **15.65** | 8.59 → **15.65** | 3.41 → **3.41** | 3.88 → **3.88** | 4.71 → **4.71** | 4.94 → **5.76** |
| Heartbeat | 54.63 → **58.54** | 54.63 → **58.54** | 71.71 → **73.17** | 63.90 → **73.17** | 71.71 → **72.68** | 70.24 → **70.73** |
| JapaneseVowels | 61.62 → **91.35** | 45.41 → **72.16** | 15.95 → **41.89** | 7.57 → **47.03** | 12.16 → **66.49** | 18.92 → **66.76** |
| PEMS-SF | 84.39 → **82.66** | 84.39 → **82.66** | 45.66 → **71.10** | 64.16 → **70.52** | — → **83.24** | — → **82.66** |
| SelfRegulationSCP1 | 82.25 → **82.59** | 82.25 → **82.59** | 50.85 → **50.85** | 50.85 → **50.51** | — → **87.71** | — → **82.25** |
| SelfRegulationSCP2 | 52.78 → **53.33** | 52.78 → **53.33** | 50.56 → **53.89** | 50.00 → **50.56** | — → **52.78** | — → **50.00** |
| SpokenArabicDigits | 94.04 → **96.04** | 93.00 → **95.82** | 42.88 → **71.49** | 62.57 → **77.04** | — → **93.63** | — → **94.04** |
| UWaveGestureLibrary | 72.81 → **81.25** | 72.81 → **81.25** | 9.38 → **9.38** | 12.50 → **14.69** | 12.19 → **40.62** | 10.62 → **51.56** |
| **Average over the datasets finished under both** | 60.90 → **65.67** | 59.17 → **63.73** | 36.69 → **45.44** | 39.30 → **46.69** | 25.19 → **46.13** (4 of 10) | 26.18 → **48.70** (4 of 10) |

<!-- AUTO_CLS_VARIANTS_END -->

`flat` reproduces SparseTSF's own run on all ten datasets, as it should.

- **The October rejection of pooling survives proper training; the prediction held.**
  - Statistics pooling averages 45.4 against 65.7 for the flatten head.
  - It still collapses on shape-driven datasets (UWaveGestureLibrary 9.4, JapaneseVowels 41.9).
  - It keeps its gain on Heartbeat (73.2 against 58.5).
- **Segment pooling is much closer than October suggested.** It averages 59.4 over all ten datasets
  (60.0 with 25 taps). The October run covered only four datasets, so the table's average row
  compares those four.
  - It beats the flatten head on SelfRegulationSCP1 (87.7 against 82.6), Heartbeat, PEMS-SF and,
    with 25 taps, FaceDetection.
  - It loses heavily on UWaveGestureLibrary, JapaneseVowels and Handwriting.
- **No single readout wins everywhere.** This supports the plan of one readout that combines
  position (flatten) and summaries (pooling) behind a learned gate, rather than choosing a head per
  dataset.
- **Centring on observed steps only (`flatfix`) costs JapaneseVowels 19 points.** Its recordings vary
  in length, and the original centring over the padded window probably leaks each recording's
  length into the features, which carries class information there.

**Table 7.** Diagnostic: linear classifiers fitted in closed form and selected on training data only
(local). The trained-head column is the upstream-schedule run, selected on test.

<!-- AUTO_CLS_DIAG_START -->

| Dataset | Channels × length, classes | Trained flatten head | (a) Head input, ridge | (b) Convolution bank | (c) Both |
| --- | --- | ---: | ---: | ---: | ---: |
| EthanolConcentration | 3 × 1751, 4 | 29.28 | 23.19 | 28.39 ± 2.93 | 26.24 ± 1.12 |
| FaceDetection | 144 × 62, 2 | 68.59 | 63.14 | 57.60 ± 0.15 | 62.97 ± 0.90 |
| Handwriting | 3 × 152, 26 | 8.59 | 20.82 | 45.88 ± 0.33 | 36.55 ± 0.29 |
| Heartbeat | 61 × 405, 2 | 54.63 | 72.20 | 76.10 ± 0.40 | 72.52 ± 0.23 |
| JapaneseVowels | 12 × 29, 9 | 61.62 | 91.62 | 96.94 ± 0.34 | 96.85 ± 0.13 |
| PEMS-SF | 963 × 144, 7 | 84.39 | 83.82 | 75.53 ± 0.27 | 81.89 ± 0.27 |
| SelfRegulationSCP1 | 6 × 896, 2 | 82.25 | 75.77 | 78.04 ± 1.53 | 78.95 ± 0.70 |
| SelfRegulationSCP2 | 7 × 1152, 2 | 52.78 | 47.78 | 53.89 ± 1.64 | 48.52 ± 0.69 |
| SpokenArabicDigits | 13 × 93, 10 | 94.04 | 93.13 | 99.33 ± 0.18 | 99.14 ± 0.10 |
| UWaveGestureLibrary | 3 × 315, 8 | 72.81 | 76.56 | 90.00 ± 1.02 | 90.83 ± 0.53 |
| **Average (10 datasets)** |  | **60.90** | **64.80** | **70.17** | **69.44** |

<!-- AUTO_CLS_DIAG_END -->

**Table 8.** Trainable parameters and training time on classification (local, schedule applied,
seed 2021). Training time counts the training passes only, not data loading or evaluation.

<!-- AUTO_CLS_COST_START -->

| Dataset | SparseTSF params | SparseTSF training time | TimeMixer params | TimeMixer training time |
|---|---:|---:|---:|---:|
| EthanolConcentration | 21,017 | 5 s | 18,227,514 | 16 s |
| FaceDetection | 17,859 | 31 s | 37,608 | 197 s |
| Handwriting | 11,883 | 3 s | 205,896 | 7 s |
| Heartbeat | 49,413 | 6 s | 991,156 | 10 s |
| JapaneseVowels | 3,142 | 4 s | 14,349 | 16 s |
| PEMS-SF | 970,712 | 16 s | 198,463 | 24 s |
| SelfRegulationSCP1 | 10,755 | 3 s | 4,784,466 | 10 s |
| SelfRegulationSCP2 | 16,131 | 3 s | 7,891,978 | 10 s |
| SpokenArabicDigits | 12,101 | 34 s | 71,478 | 304 s |
| UWaveGestureLibrary | 7,569 | 3 s | 631,604 | 8 s |

<!-- AUTO_CLS_COST_END -->

### 2.4 Effect on the other tasks

The switch acts only inside the classification loop and is off by default. Forecasting, imputation
and anomaly results are untouched. The default reproduces the original classification logs exactly,
so the October tables also remain valid as the upstream-schedule results.

## 3. The versions compared

**Table 9.** Headline numbers of each version (local), with the three-seed verdict on each step.
- PEMS covers three seeds.
- Classification covers three seeds with the schedule applied and two under the upstream schedule.
  Its change column is the gain paired by seed over 2021–2022. A **finding** has the same sign on every seed and a mean above twice the standard
deviation of the per-seed differences.

<!-- AUTO_CHANGES_START -->

| Benchmark | Version | Value (local, mean ± std over seeds) | Change | Finding? |
|---|---|---:|---:|---|
| PEMS MAE ↓ | SparseTSF (start) | 34.12 ± 0.01 |  |  |
| PEMS MAE ↓ | SparseTSFPlus fixed (phase mixing, learned trend) | 25.79 ± 0.30 | -24.42% ± 0.88 vs previous row | yes |
| PEMS MAE ↓ | SparseTSFPlus fixed + channel correlation (candidate) | 24.44 ± 0.21 | -5.25% ± 0.29 vs previous row | yes |
| PEMS MAE ↓ | TimeMixer (local reference) | 17.46 ± 0.06 |  |  |
| Classification accuracy ↑ | SparseTSF = SparseTSFPlus fixed, upstream schedule | 60.69 ± 0.29 (2 seeds) | | |
| Classification accuracy ↑ | SparseTSF = SparseTSFPlus fixed, one-cycle schedule | 66.27 ± 0.54 | +5.35 ± 0.81 points | needs 3 seeds |
| Classification accuracy ↑ | TimeMixer (local), upstream schedule | 60.14 ± 3.15 (2 seeds) | | |
| Classification accuracy ↑ | TimeMixer (local), one-cycle schedule | 70.57 ± 0.73 | +10.34 ± 2.14 points | needs 3 seeds |

<!-- AUTO_CHANGES_END -->

## 4. Full results

**Table 10.** All eight tasks, in the layout of the TimeMixer++ paper's main results (seed 2021,
the seed of every earlier table). Local columns: TimeMixer, SparseTSF and SparseTSFPlus in its fixed
configuration. Published columns are in italics. Bold marks the best local value and underline the
second. Two kinds of rows are new since 23 October:
- the channel-correlation candidate on PEMS, whose SparseTSFPlus cells show the fixed configuration
  plus channel correlation;
- classification with the learning-rate schedule applied.

All other rows are unchanged.

<!-- AUTO_FULL_START -->

<table class="paper">
<thead><tr><th rowspan="2">Benchmark</th><th colspan="2">TimeMixer</th><th colspan="2">SparseTSF</th><th colspan="2">SparseTSFPlus</th><th colspan="2" class="pub">TimeMixer<br>(paper)</th><th colspan="2" class="pub">TimeMixer++<br>(paper)</th></tr><tr><th>MSE</th><th>MAE</th><th>MSE</th><th>MAE</th><th>MSE</th><th>MAE</th><th>MSE</th><th>MAE</th><th>MSE</th><th>MAE</th></tr></thead>
<tbody>
<tr class="group"><td colspan="11">Long-term forecasting (MSE / MAE, mean of 4 horizons, input 96)</td></tr>
<tr><td>ETT (Avg)</td><td><u>0.374</u></td><td>0.393</td><td>0.374</td><td><u>0.389</u></td><td><b>0.370</b></td><td><b>0.386</b></td><td><i>0.367</i></td><td><i>0.389</i></td><td><i>0.349</i></td><td><i>0.377</i></td></tr>
<tr><td>Weather</td><td><b>0.245</b></td><td><b>0.276</b></td><td>0.274</td><td>0.294</td><td><u>0.273</u></td><td><u>0.293</u></td><td><i>0.240</i></td><td><i>0.272</i></td><td><i>0.226</i></td><td><i>0.262</i></td></tr>
<tr><td>Solar-Energy</td><td><b>0.232</b></td><td><b>0.298</b></td><td>0.386</td><td>0.371</td><td><u>0.365</u></td><td><u>0.358</u></td><td><i>0.216</i></td><td><i>0.280</i></td><td><i>0.203</i></td><td><i>0.258</i></td></tr>
<tr><td>Electricity</td><td><b>0.183</b></td><td><b>0.272</b></td><td>0.222</td><td><u>0.296</u></td><td><u>0.219</u></td><td>0.296</td><td><i>0.182</i></td><td><i>0.273</i></td><td><i>0.165</i></td><td><i>0.253</i></td></tr>
<tr><td>Traffic</td><td colspan="2">partial</td><td>0.635</td><td><b>0.379</b></td><td><b>0.633</b></td><td>0.380</td><td><i>0.485</i></td><td><i>0.297</i></td><td><i>0.416</i></td><td><i>0.264</i></td></tr>
<tr class="group"><td colspan="11">Univariate short-term forecasting, M4 (average of 6 subsets)</td></tr>
<tr><td>SMAPE</td><td colspan="2"><b>11.718</b></td><td colspan="2">13.436</td><td colspan="2"><u>12.798</u></td><td colspan="2"><i>11.723</i></td><td colspan="2"><i>11.448</i></td></tr>
<tr><td>MASE</td><td colspan="2"><b>1.563</b></td><td colspan="2">1.825</td><td colspan="2"><u>1.690</u></td><td colspan="2"><i>1.559</i></td><td colspan="2"><i>1.487</i></td></tr>
<tr><td>OWA</td><td colspan="2"><b>0.841</b></td><td colspan="2">0.972</td><td colspan="2"><u>0.914</u></td><td colspan="2"><i>0.840</i></td><td colspan="2"><i>0.821</i></td></tr>
<tr class="group"><td colspan="11">Multivariate short-term forecasting, PEMS (average of 4 datasets, 96 → 12)</td></tr>
<tr><td>MAE</td><td colspan="2"><b>17.51</b></td><td colspan="2">34.13</td><td colspan="2"><u>25.45</u></td><td colspan="2"><i>17.41</i></td><td colspan="2"><i>15.91</i></td></tr>
<tr><td>MAPE (%)</td><td colspan="2"><b>11.41</b></td><td colspan="2">20.81</td><td colspan="2"><u>15.10</u></td><td colspan="2"><i>10.59</i></td><td colspan="2"><i>10.08</i></td></tr>
<tr><td>RMSE</td><td colspan="2"><b>28.14</b></td><td colspan="2">52.10</td><td colspan="2"><u>40.55</u></td><td colspan="2"><i>28.01</i></td><td colspan="2"><i>27.06</i></td></tr>
<tr><td>MAE, + channel correlation (candidate)</td><td colspan="2">—</td><td colspan="2">—</td><td colspan="2">24.20</td><td colspan="2">—</td><td colspan="2">—</td></tr>
<tr><td>MAPE (%), + channel correlation (candidate)</td><td colspan="2">—</td><td colspan="2">—</td><td colspan="2">15.45</td><td colspan="2">—</td><td colspan="2">—</td></tr>
<tr><td>RMSE, + channel correlation (candidate)</td><td colspan="2">—</td><td colspan="2">—</td><td colspan="2">38.13</td><td colspan="2">—</td><td colspan="2">—</td></tr>
<tr class="group"><td colspan="11">Imputation (MSE / MAE, mean of 4 mask rates, input 96)</td></tr>
<tr><td>ETT (Avg)</td><td><b>0.065</b></td><td><b>0.155</b></td><td>0.084</td><td>0.175</td><td><u>0.067</u></td><td><u>0.155</u></td><td colspan="2">n/c</td><td colspan="2">n/c</td></tr>
<tr><td>Electricity</td><td><b>0.080</b></td><td><b>0.192</b></td><td>0.130</td><td>0.259</td><td><u>0.116</u></td><td><u>0.233</u></td><td colspan="2">n/c</td><td colspan="2">n/c</td></tr>
<tr><td>Weather</td><td><u>0.032</u></td><td><u>0.050</u></td><td>0.034</td><td>0.058</td><td><b>0.030</b></td><td><b>0.045</b></td><td colspan="2">n/c</td><td colspan="2">n/c</td></tr>
<tr class="group"><td colspan="11">Few-shot forecasting, 10% of training data (MSE / MAE, mean of 4 horizons)</td></tr>
<tr><td>ETT (Avg)</td><td>0.513</td><td>0.462</td><td><u>0.441</u></td><td><u>0.427</u></td><td><b>0.429</b></td><td><b>0.419</b></td><td><i>0.453</i></td><td><i>0.445</i></td><td><i>0.396</i></td><td><i>0.421</i></td></tr>
<tr><td>Weather</td><td><b>0.254</b></td><td><b>0.278</b></td><td>0.271</td><td>0.298</td><td><u>0.269</u></td><td><u>0.294</u></td><td><i>0.242</i></td><td><i>0.281</i></td><td><i>0.241</i></td><td><i>0.271</i></td></tr>
<tr><td>Electricity</td><td><b>0.209</b></td><td><b>0.292</b></td><td><u>0.224</u></td><td><u>0.297</u></td><td>0.226</td><td>0.304</td><td><i>0.187</i></td><td><i>0.277</i></td><td><i>0.168</i></td><td><i>0.271</i></td></tr>
<tr class="group"><td colspan="11">Zero-shot transfer, train → test (MSE / MAE, mean of 4 horizons)</td></tr>
<tr><td>ETTh1 → ETTh2</td><td>0.367</td><td>0.393</td><td><u>0.360</u></td><td><u>0.390</u></td><td><b>0.355</b></td><td><b>0.387</b></td><td><i>0.427</i></td><td><i>0.424</i></td><td><i>0.367</i></td><td><i>0.391</i></td></tr>
<tr><td>ETTh1 → ETTm2</td><td>0.327</td><td>0.367</td><td><u>0.321</u></td><td><u>0.359</u></td><td><b>0.318</b></td><td><b>0.358</b></td><td><i>0.361</i></td><td><i>0.397</i></td><td><i>0.301</i></td><td><i>0.357</i></td></tr>
<tr><td>ETTh2 → ETTh1</td><td>0.639</td><td>0.548</td><td><b>0.453</b></td><td><b>0.449</b></td><td><u>0.463</u></td><td><u>0.455</u></td><td><i>0.679</i></td><td><i>0.577</i></td><td><i>0.511</i></td><td><i>0.498</i></td></tr>
<tr><td>ETTm1 → ETTh2</td><td>0.464</td><td>0.454</td><td><u>0.396</u></td><td><u>0.413</u></td><td><b>0.394</b></td><td><b>0.412</b></td><td><i>0.452</i></td><td><i>0.441</i></td><td><i>0.417</i></td><td><i>0.422</i></td></tr>
<tr><td>ETTm1 → ETTm2</td><td>0.300</td><td>0.337</td><td><u>0.296</u></td><td><u>0.328</u></td><td><b>0.294</b></td><td><b>0.326</b></td><td><i>0.329</i></td><td><i>0.357</i></td><td><i>0.291</i></td><td><i>0.331</i></td></tr>
<tr><td>ETTm2 → ETTm1</td><td>0.592</td><td>0.497</td><td><u>0.533</u></td><td><u>0.471</u></td><td><b>0.522</b></td><td><b>0.466</b></td><td><i>0.554</i></td><td><i>0.478</i></td><td><i>0.427</i></td><td><i>0.448</i></td></tr>
<tr class="group"><td colspan="11">Anomaly detection and classification (averages)</td></tr>
<tr><td>Anomaly F1 (%), 4 datasets</td><td colspan="2">75.49</td><td colspan="2"><u>79.96</u></td><td colspan="2"><b>79.98</b></td><td colspan="2">—</td><td colspan="2"><i>85.75</i></td></tr>
<tr><td>Classification (%), upstream schedule (as reported 23 Oct)</td><td colspan="2"><b>62.37</b></td><td colspan="2"><u>60.90</u></td><td colspan="2">60.90</td><td colspan="2">—</td><td colspan="2"><i>75.90</i></td></tr>
<tr><td>Classification (%), one-cycle schedule (new)</td><td colspan="2"><b>71.20</b></td><td colspan="2"><u>65.67</u></td><td colspan="2">65.67</td><td colspan="2">—</td><td colspan="2"><i>75.90</i></td></tr>
</tbody>
</table>

<!-- AUTO_FULL_END -->

Notes:
- TimeMixer++ is published-only on every task except long-term forecasting. Its local runs need a
  learning rate so low for stability that they undertrain it.
- "partial": TimeMixer's Traffic runs at horizons 336 and 720 do not fit this laptop.
- "n/c": the paper does not report the cell.
- Imputation, anomaly detection and classification early-stop on the test split (upstream
  behaviour, shared by every model), so those rows are a sensitivity analysis.

## 5. Next steps

1. **Resume the stopped queue.** It needs seed 2023 under the upstream schedule (20 runs, about an
   hour). Then the three-seed verdicts in Tables 5 and 9 become final.
2. **Classification module.** Build the convolution bank of the diagnostic into the shared backbone.
   - Its readout must use both *when* and *what*: a gated choice between a positional readout and a
     pooled one, since one plain readout over both did not work.
   - First, a cheap CPU diagnostic that regularises the two parts separately.
3. **PEMS module.** Add a window-level term and a small nonlinear map per sensor, behind a gate that
   starts at zero.
   - Because it changes the shared core, it is screened on ETT, Weather and M4 as well as PEMS.
   - It is rejected if any of those gets more than 1% worse.
4. **Channel correlation.** Run the candidate on the full suite, the remaining condition for adding
   it to the fixed configuration.
5. **Progress report.** Carry the corrected classification results into the progress report. In
   Section 3.12 the rejection stands, but segment pooling is closer than it reported.
