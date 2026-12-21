# Progress log

Running record for the biweekly supervisor meetings, newest entry first. Each entry covers what
was planned and why, what was done, what was found (with the baseline each number is compared
against), which reports changed, and what comes next. It records ideas and evidence, not
implementation. The rules for keeping it are in the root `CLAUDE.md` ("Thesis context").

Numbers are **local** (this machine, this protocol) unless marked **published**.

---

## 2026-12-04 — Classification learning-rate schedule applied

**Planned.** Phase A found that the classification loop never applies its learning-rate schedule:
every local classification run trained at 4e-5 instead of a one-cycle schedule peaking at 1e-3.
Classification modules cannot be judged on an under-trained baseline, so the schedule is fixed first.
- **The change:** an opt-in switch (`--cls_lr_schedule onecycle`) advances the schedule every batch,
  as the long-term, short-term, imputation and anomaly loops already do.
  - Nothing else changes; the default keeps the upstream behaviour.
  - Checked: with the default, a fresh JapaneseVowels run reproduces the original log exactly,
    epoch by epoch.
  - This is a deviation from the upstream TimeMixer loop. The original classification table is
    kept, and the new runs sit beside it.
- **Runs:**
  - SparseTSF and TimeMixer on the ten UEA datasets with the schedule applied, seeds 2021–2023.
  - The upstream schedule repeated with seeds 2022 and 2023, so the three-seed rule can be
    applied to the difference.
  - The six classification variants of Section 3.12 (flatten head, padded-mean fix, statistics
    pooling, segment pooling, each pooling with a 25-tap kernel), seed 2021.
  - Fixed SparseTSFPlus uses SparseTSF's own head for classification (bitwise identical, by the
    equivalence check), so SparseTSF's runs stand for it. The variants' `flatten` row re-checks this.
- **Source:** the classification loop in `exp/exp_classification.py` (upstream TimeMixer code);
  Phase A's ridge diagnostic (a), which showed the same linear head beating its trained version
  by up to 30 points.
- **Written after one check.** These predictions were written after a one-dataset check of the
  switch: SparseTSF on JapaneseVowels went from 61.6 to 91.4, the level of ridge (a). The
  predictions are about the other datasets and the averages.
- **Prediction:**
  - **SparseTSF:** the ten-dataset average rises from 60.90 to at least 64, about ridge (a)'s
    64.80. The largest of the remaining gains come on Heartbeat and Handwriting, and no dataset
    loses more than 3 points.
  - **TimeMixer:** its average rises by at least 5 points from 62.37, with JapaneseVowels going
    from 46.5 to above 80.
  - **Pooled readouts:** the rejection of Section 3.12 survives. Statistics pooling stays more
    than 3 points below the flatten head on the average and below it on UWaveGestureLibrary and
    JapaneseVowels, while Heartbeat keeps its gain.
- **Refuted if:**
  - either model's average gains under 2 points, so under-training was not what held the heads
    back; or
  - statistics pooling comes within 3 points of the flatten head, so Section 3.12 rejected
    pooling for a training reason.

**Done.**
- SparseTSF and TimeMixer on the ten UEA datasets with the schedule applied, seeds 2021–2023.
- The upstream schedule repeated with seed 2022.
- The six Section 3.12 variants, seed 2021.
- The upstream-schedule repeat with seed 2023 was stopped on request before it started (20 runs).
  It resumes from the logs.

**Found (local).** Averages are upstream schedule (seeds 2021–2022) → schedule applied (seeds
2021–2023). The gains are paired by seed over 2021–2022, two seeds, so they are not findings yet.
- **SparseTSF: prediction held.** The average rises from 60.69 to 66.27; the paired gains are +4.8 and
  +5.9.
  - The largest gains are JapaneseVowels (55.8 → 91.9), Handwriting (8.2 → 19.0) and
    UWaveGestureLibrary (73.1 → 80.9).
  - Heartbeat gains less than predicted (57.1 → 61.5).
  - "No dataset loses more than 3 points" holds on the means (worst EthanolConcentration,
    −2.5) but not on every seed: EthanolConcentration loses 4.6 on seed 2022. That dataset is near
    chance for both models.
  - The trained head now matches ridge (a), 64.80. The head is now limited by its form, not by
    its training.
- **TimeMixer: prediction held.** The average rises from 60.14 to 70.57; the paired gains are +8.8 and
  +11.9. JapaneseVowels rises from 40.4 to 90.6. The seed spread of the average falls from 3.15 to
  0.73.
- **TimeMixer's lead over SparseTSF is a finding with the schedule applied:** 4.3 ± 1.1 points,
  positive on all three seeds. Under the upstream schedule the order flipped between seeds (+1.5,
  −2.6), so the October near-tie came from both models being under-trained.
- **Pooled readouts: prediction held, the Section 3.12 rejection survives.**
  - Statistics pooling scores 45.4 against 65.7 for the flatten head. It stays far below on
    UWaveGestureLibrary (9.4) and JapaneseVowels (41.9), and keeps its Heartbeat gain (73.2 against
    58.5).
  - Segment pooling is closer than October showed: 59.4 (60.0 with 25 taps).
  - Segment pooling beats the flatten head on SelfRegulationSCP1 (87.7 against 82.6), Heartbeat,
    PEMS-SF and, with 25 taps, FaceDetection. The best readout depends on the dataset, which
    supports one gated readout combining position and pooling.
  - The padded-mean fix costs JapaneseVowels 19 points (91.4 → 72.2). The original centring
    probably carries each recording's length, which is informative there.

**Reports changed.**
- `results_comparison_classification.md`: new schedule section; the original table is unchanged.
- `results_sparsetsf_plus_classification.md`: new one-cycle section beside the original.
- New `report_pems_classification.md` (with PDF and Word versions): what was added for PEMS and
  classification, with the full results table.

**Next.** Resume the upstream-schedule seed 2023 (about an hour) to apply the three-seed rule to
both models' gains. Then design the convolution-bank classification module with a gated
positional plus pooled readout.

---

## 2026-12-04 — Phase A: where the PEMS and classification gaps come from

**Planned.** The two largest remaining gaps are PEMS (fixed SparseTSFPlus 25.79 ± 0.30 MAE against
TimeMixer 17.46 ± 0.06, local, three seeds) and classification (60.90% against 75.9% for TimeMixer++,
published). Before building any module, two diagnostics measure where each gap comes from. Neither
trains a neural network or changes a model; both fit closed-form linear models on CPU.

- **A1, PEMS.** Phase mixing already comes within 0.6% of a dense linear map per channel, so a
  linear model that treats each sensor alone is at its limit. The rest of the gap must come from
  other sensors, from nonlinearity, or from both. Ridge regressions, fitted on the training split
  with the penalty chosen on validation, separate the three:
  - **(a) control:** each sensor's own 96 steps → next 12, one map shared by all sensors (the form
    of SparseTSF). It must land near fixed SparseTSFPlus, or the decomposition is not trusted.
  - **(b) neighbours:** add the 5, 10 or 20 sensors most correlated with it *within the input window*
    (computed per window, so the model would transfer to another dataset), every lag included.
    A reference variant takes neighbours from training-set correlations instead.
  - **(c) nonlinearity:** the sensor's own history through random nonlinear features.
  - Also: whether sensor pairs correlate most at a time lag.
  - **Source:** the thesis question itself; TimeMixer embeds PEMS channels jointly; the
    mutual-information diagnostic of ShifTS (Zhao et al., ICLR 2026).
  - **Prediction:** (b) closes at least half of the gap to TimeMixer; (c) adds under 10%.
    **Refuted** if (b) adds under 10%; then cross-sensor modules cannot close the gap and
    nonlinearity is the target.
- **A2, classification.** SparseTSF's head is close to a linear classifier on the raw padded series
  (its convolution has kernel size one). The pooled heads of Section 3.12 pooled raw values and so
  lost shape. Two classifiers, selected by leave-one-out on the training set (never on test):
  - **(a)** a well-regularised linear classifier on exactly the current head's input: is the
    accuracy limited by the head's form or by its 30-epoch training?
  - **(b)** a fixed bank of random convolution kernels shared by all channels, pooled per channel
    by maximum and by proportion of positive values over unpadded steps (ROCKET, Dempster et al.
    2020), then the same linear classifier. This is the structure a backbone module would have.
  - **Prediction:** (b) gains at least 8 points on the ten-dataset average, mostly on
    JapaneseVowels, Handwriting, Heartbeat, UWaveGestureLibrary and SelfRegulationSCP1; (a) gains
    little except on JapaneseVowels. **Refuted** if (b) gains under 3 points.

The current head's 60.90% is selected on test (the upstream loop early-stops on test), so it is an
optimistic baseline; the diagnostics select on training data only.

**Done.**
- **A1, PEMS:** ridge regressions on PEMS03, PEMS04, PEMS07 and PEMS08 (input 96, horizon 12). Each
  was fitted on up to two million sensor-windows of the training split, with the penalty chosen on
  validation and test MAE read once on the original scale. Splits, scaling and test stride follow
  the PEMS loader exactly.
- **A2, classification:** (a) and (b) on the ten UEA datasets, with the classification loader's
  normalisation and padding. (b) used 100 kernels and three kernel draws. A follow-up (c), not
  pre-registered, feeds (a) and (b) to one readout together. It was added after (b) lost on the
  three datasets where position in the recording matters.

**Found.**
- **A1: the prediction failed on both counts. Nonlinearity, not other sensors, is the main lever.**
  Average test MAE over the four datasets (local). "Gap closed" is the share of the distance from
  the control to local TimeMixer (17.51):

  | Ridge model | Test MAE | Gap closed |
  |---|---:|---:|
  | control: own history (SparseTSF form) | 25.76 | — |
  | + window level | 24.63 | 14% |
  | + 10 neighbours, chosen per window | 23.93 | 22% |
  | + 20 neighbours, chosen per window | 23.61 | 26% |
  | + 10 fixed neighbours (training correlation) | 23.35 | 29% |
  | + level + nonlinear features | 21.65 | 50% |
  | + 10 neighbours + level + nonlinear | 21.17 | 56% |

  - **The control is trusted.** It lands within 1–2% of trained SparseTSFPlus on every dataset
    (average 25.76 against 25.45, seed 2021).
  - **Neighbours close 22–29% of the gap, not half.** The stated refutation (under 10%) is not met,
    so information from other sensors is real but secondary. Neighbours chosen inside each window,
    which would transfer between datasets, lose little to fixed ones (22% against 29%).
  - **Nonlinearity closes 36% on top of the level** (24.63 → 21.65), against a predicted under 10%.
    It is the largest effect on all four datasets (43–59% of the gap together with the level).
    Random features are a lower bound on what a trained nonlinear map could do.
  - **The two overlap.** Once the map is nonlinear, ten neighbours add only another 6%
    (21.65 → 21.17).
  - **The window level alone is worth −4.4%** (14% of the gap). It is one number per window, which
    SparseTSF subtracts and adds back unchanged. Letting the forecast depend on it lets traffic
    revert toward typical flow, at one weight per output step.
  - **Sensors do not lead each other usefully.** Correlation between sensor pairs peaks at lag 0
    or 1 step (5 minutes), and the best lag raises it by only 0.02–0.05. Lagged channel context is
    not worth a module.
  - **The best ridge model still leaves 44% of the gap** (21.17 against 17.51). That remainder needs
    more than a fixed nonlinear map per sensor: trained features, or TimeMixer's joint embedding of
    all sensors.
- **A2: the bank's prediction held; the head's did not.** Test accuracy (%, local). The trained
  column is selected on test, and, as found below, trained at a twenty-fifth of its intended
  learning rate:

  | Dataset | Trained flatten head | (a) Head input, ridge | (b) Conv bank | (c) Both |
  |---|---:|---:|---:|---:|
  | EthanolConcentration | 29.28 | 23.19 | 28.39 ± 2.93 | 26.24 ± 1.12 |
  | FaceDetection | 68.59 | 63.14 | 57.60 ± 0.15 | 62.97 ± 0.90 |
  | Handwriting | 8.59 | 20.82 | 45.88 ± 0.33 | 36.55 ± 0.29 |
  | Heartbeat | 54.63 | 72.20 | 76.10 ± 0.40 | 72.52 ± 0.23 |
  | JapaneseVowels | 61.62 | 91.62 | 96.94 ± 0.34 | 96.85 ± 0.13 |
  | PEMS-SF | 84.39 | 83.82 | 75.53 ± 0.27 | 81.89 ± 0.27 |
  | SelfRegulationSCP1 | 82.25 | 75.77 | 78.04 ± 1.53 | 78.95 ± 0.70 |
  | SelfRegulationSCP2 | 52.78 | 47.78 | 53.89 ± 1.64 | 48.52 ± 0.69 |
  | SpokenArabicDigits | 94.04 | 93.13 | 99.33 ± 0.18 | 99.14 ± 0.10 |
  | UWaveGestureLibrary | 72.81 | 76.56 | 90.00 ± 1.02 | 90.83 ± 0.53 |
  | **Average** | **60.90** | **64.80** | **70.17** | **69.44** |

  - **(b) gains 9.3 points**, above the predicted 8. Four of the five predicted datasets gain
    17–37 points (JapaneseVowels, Handwriting, Heartbeat, UWaveGestureLibrary). The fifth,
    SelfRegulationSCP1, loses 4. Its readout grows with channels × kernels rather than with
    length, so it is smaller than the flatten head on five of the ten datasets.
  - **(b) loses where position matters.** FaceDetection (−11.0), PEMS-SF (−8.9) and
    SelfRegulationSCP1 (−4.2) are recordings aligned to an event or a clock. There *when* a
    pattern occurs carries the class, and pooling over time discards it.
  - **(a) gains more than predicted** (+3.9 on average: Heartbeat +17.6, Handwriting +12.2,
    JapaneseVowels +30.0). The same linear form, fitted properly, beats the trained head. On those
    datasets the head is limited by its training, not its form.
  - **(c) does not combine the two.** It averages 69.44, below (b). It recovers position on
    FaceDetection (+5.4 over b) and PEMS-SF (+6.4), but loses on the small datasets (Handwriting
    −9.3, SelfRegulationSCP2 −5.4). One shared penalty cannot weight two blocks of features that
    need different regularisation.
- **Why the trained head is under-trained: the classification loop never applies its learning-rate
  schedule.** The loop builds a one-cycle schedule but never advances it. Creating the schedule sets
  the rate to its starting value, 1/25 of the configured one (4e-5 instead of 1e-3), and the
  adjustment every five epochs re-applies that same value. Every local classification run therefore
  trained at 4e-5 for at most 30 epochs:
  - **Models affected:** SparseTSF, every SparseTSFPlus classification ablation, and TimeMixer.
  - **SparseTSF:** on JapaneseVowels its training loss moved from 2.20 to 2.09 in 30 epochs
    (chance is 2.20), with accuracy still rising at the last epoch.
  - **TimeMixer:** on the same dataset its loss moved from 2.18 to 2.02 (test accuracy 46.5%). On
    Handwriting it reached 6.4% against 3.8% for chance.
  - **Source:** the code is upstream TimeMixer's, untouched by this fork. The other four loops
    advance their schedule every batch and are unaffected.
  - **Consequences:**
    - The local classification column understates both models.
    - The rejection of pooled readouts in Section 3.12 of the progress report (average 60.9 →
      36.7) may say more about training than about pooling: UWaveGestureLibrary sat at 9.4%,
      near chance.
    - Part of the gap to published TimeMixer++ (75.9%) is training, not architecture.

**Reports changed.** New: `reports/results_pems_gap_diagnostics.md` and
`reports/results_classification_diagnostics.md`. The scripts that generate them are new:
`benchmarks/tools/pems_gap_diagnostics.py` and `benchmarks/tools/classification_diagnostics.py`.

**Next.**
- **Decision needed first: the classification learning rate.**
  - **Proposal:** an opt-in switch that advances the schedule as the other loops do. The default
    stays unchanged, so every existing log still reproduces.
  - **Re-runs:** classification for SparseTSF, fixed SparseTSFPlus and TimeMixer, then the pooled
    readout of Section 3.12 again.
  - **Reporting:** both tables are kept, and the new one is labelled as a deviation from the
    upstream loop.
  - **Why first:** no classification module can be judged until the baseline is trained.
- **Phase B, PEMS: one candidate unit in the shared forecasting backbone.**
  - **Design:**
    - A window-level term: twelve weights, starting at zero.
    - A small nonlinear map on each channel's centred window and level, behind a gate starting at
      zero.
    - Shared by all channels, so no parameter depends on the channel count.
  - **Check:** because it changes the shared backbone, it must be screened on ETT, Weather, M4 and
    PEMS, not only PEMS. Phase mixing showed that small sets overfit.
- **Phase B, classification (after the re-run):** the convolution bank as a backbone module.
  - **Problem:** (c) shows a plain concatenation does not let one readout use position and shape
    together.
  - **First, on CPU:** a cheap diagnostic that regularises the two blocks separately.
  - **Then:** a learned gate between a pooled readout and a positional readout.

---

## 2026-10-23 — Progress report for the supervisor (PDF and Markdown)

**Planned.** One document for the supervision meeting that shows the state of the comparison two
weeks ago, the state now, why it cannot be completed on this setup, every idea tried for the
backbone, and the full comparison including SparseTSFPlus.

**Done.** `reports/thesis_progress_report.md` and `.pdf` (18 pages). Every table is generated by
`benchmarks/tools/build_progress_document.py`:
- **Table 1:** the comparison as of 11 October 2026, read from git at commit `72040e6`, so a cell
  counts only if its run had finished then.
- **Table 2:** the comparison today.
- **Table 3:** finished runs then and now.
- **Table 5:** all four models.
- **Tables 6–8:** the three-seed means, parameter counts and energy.

Local and published values sit in separate columns. `CLAUDE.md` now lists the ideas already tested,
with a pointer to the report, so they are not repeated.

Revised the same day after review:
- **Comparison tables:** they now follow the layout of the TimeMixer++ paper's main results (ETT
  averaged, MSE/MAE pairs, M4 and PEMS averaged, anomaly and classification averages). The full
  per-dataset tables moved to Appendices A and B.
- **Section 3:** it now lists only the twelve modules tested on SparseTSF, grouped by the part of the
  model they change. The one-model decision moved to Section 4, the task-head adaptation to
  Section 1.4, and the seed repeats to the method and results.

**Found.** Nothing new is measured; the report consolidates existing results. Building Table 1 from
the snapshot made the two weeks' progress countable:
- **TimeMixer:** from long-term and five imputation datasets to every task.
- **SparseTSF:** the three heavy long-term datasets, MSL, SMAP, and the last few-shot cell added.

**Reports changed.** New `thesis_progress_report.md`/`.pdf`; `CLAUDE.md`.

**Next.** The decisions listed at the end of the report (channel correlation on the full suite;
paired imputation masks; cross-channel structure without breaking transfer).

---

## 2026-10-22 — Handoff: 24 hours of backbone work (summary for the supervisor)

**What was tried** (plan agreed on 21 October; every step's idea, source, prediction and refutation
criterion was recorded below before its runs; about 660 runs in total):
1. **Phase mixing on inputs with missing values** (imputation): mixing only on complete inputs, or
   mask-aware mixing.
2. **Channel context for PEMS**: a channel-mean term (after SOFTS) and a correlation-weighted mix of
   other channels' forecasts (after iTransformer), both gated, with no parameter that depends on
   the channel count.
3. **Seed repeats** (seeds 2022 and 2023) of every headline comparison, plus the per-task version,
   Electricity imputation and TimeMixer on PEMS and anomaly detection.
4. **Choosing the period by FFT**, as TimesNet and TimeMixer++ do.

**What held.**
- **The one-model claim, over three seeds.** The fixed SparseTSFPlus beats SparseTSF beyond
  run-to-run noise on PEMS (−24.4%), imputation (−16.2% on ETTh1/ETTh2), M4 (−6.1%), few-shot (−1.4%)
  and long-term forecasting (−1.0%). Choosing units per task adds nothing measurable on forecasting:
  every difference is under 0.7%.
- **Channel correlation helps PEMS** by −5.25% ± 0.29% over three seeds, for 2 parameters and with no
  harm on the long-term guard cells.
- **TimeMixer's PEMS lead** is also a finding (the fixed SparseTSFPlus is +47.7% ± 2.0% behind).

**What was refuted or weakened.**
- **Single-seed imputation conclusions.** The imputation variants of SparseTSFPlus differ by less
  than their run-to-run spread (3.7% on ETTh1/ETTh2, 7.4% on Electricity). Phase mixing's
  imputation cost, which motivated yesterday's phase gate and today's step 1, is not a finding; the
  bad ETTh2 cells come from a training plateau that strikes runs at random. Mask-aware phase mixing
  is therefore an unconfirmed candidate (one consistent effect: best on Electricity at mask 0.5 on
  every seed).
- **Phase mixing on complete inputs only**: rejected (+23–42% on Electricity at low mask rates).
- **The FFT period rule**: rejected without training. It picks the published period on hourly data
  and 48 elsewhere, which the period-sensitivity probe had already measured as worse.
- **The screening rule itself.** A single-seed validation threshold rejected channel correlation
  (−4.7% against the required 5%) whose gain then held on every seed.
- **"SparseTSFPlus beats TimeMixer on anomaly detection" is withdrawn.** TimeMixer's seed-2021 MSL
  run failed (48.0 F1 against 80.2 and 79.4 on the other seeds); over three seeds TimeMixer is
  ahead on two, and the difference is not a finding. The few-shot and zero-shot wins over TimeMixer
  (about 12%) were not repeated for TimeMixer and remain single-seed on its side.

**Decisions for the next meeting.**
1. **Run channel correlation on the full suite?** It passed the seed test on PEMS but not the
   pre-registered screen, so it was not run. Cost: about 4–5 hours.
2. **Pair the imputation comparisons.** The random masks draw from the same random stream as the
   weights, so each variant sees different holes. A separate generator for the masks (opt-in, so
   existing tables stay valid) would make variant comparisons paired and far less noisy.
3. **Reframe the imputation narrative in the thesis.** Gated refinement stays (it removed a failure
   that was consistent within its seed and won on all six datasets), but phase mixing's imputation
   cost and the mask-aware fix should be presented as unconfirmed.

**Where everything is.** Each step's entry is below. Reports: `results_seed_repeats.md`,
`results_sparsetsf_plus_report.md` (Sections 4, 6, 8), `results_sparsetsf_plus_suite.md`,
`results_sparsetsf_plus_ablation.md`, `results_fft_periods.md`. Thesis document: Sections 18–21.
PRs #16–#20.

---

## 2026-10-22 — 24-hour backbone plan, step 3: seed repeats

**Planned.**
- **Why.** Every result so far is one seed (2021). Several headline differences are a few percent
  or less (fixed against SparseTSF on long-term −1.8%, few-shot −2.0%, zero-shot −0.4%; fixed
  against per task within 0.4%), and ETTh2 imputation has a training plateau that a run sometimes
  escapes and sometimes does not.
- **Runs.** Seeds 2022 and 2023 (`benchmarks/run_seed_repeats.py`), each the exact command behind
  the seed-2021 number with only the seed changed: SparseTSF and the fixed SparseTSFPlus on
  long-term forecasting (ETT×4, Weather), M4, PEMS, few-shot, zero-shot and anomaly detection, and
  imputation on ETTh1 and ETTh2 for SparseTSF, the fixed form, gated refinement alone (`u5g`) and
  the step 1 candidate (`allrg_pm`). Then both step 2 channel units on PEMS (16 runs). About 400
  runs, roughly 7 hours.
- **Rule.** A difference is a finding only if it has the same sign on all three seeds and its mean
  is larger than twice the standard deviation of the per-seed differences.
- **Predictions.** Fixed beats SparseTSF as a finding on PEMS, M4 and imputation (gains of 6–25%);
  the long-term, few-shot and zero-shot gains (0.4–2%) may not survive. Gated refinement beats the
  fixed imputation form on ETTh2 on every seed. The channel units' PEMS gains (4–5%) hold on every
  seed.
- **Added with the time step 4 freed** (same rules, queued after the runs above):
  - the per-task SparseTSFPlus on long-term, M4, few-shot and zero-shot (148 runs), to test whether
    "one configuration costs almost nothing" (differences within 0.4%) is more than noise;
    prediction: fixed against per task is not a finding on any of these tasks;
  - Electricity imputation for the fixed form, gated refinement alone and mask-aware phase mixing
    (24 runs), the dataset where mask-aware mixing mattered most; prediction: mask-aware beats the
    fixed form on every seed;
  - TimeMixer on PEMS and anomaly detection (16 runs), so the comparisons against TimeMixer have a
    spread on both sides; prediction: fixed against TimeMixer stays a finding on both (PEMS +45%,
    anomaly +4.5 F1).

**Done.** About 600 runs between 01:01 and the afternoon of 22 October (`results_seed_repeats.md`).

**Found.**

| Task | Fixed vs SparseTSF | Finding? | Fixed vs per task | Finding? |
|---|---:|---|---:|---|
| PEMS | −24.4% ± 0.9% | yes | — | — |
| Imputation (ETTh1, ETTh2) | −16.2% ± 2.6% | yes | — | — |
| M4 | −6.1% ± 0.6% | yes | −0.7% ± 0.6% | no |
| Few-shot | −1.4% ± 0.5% | yes | −0.4% ± 0.5% | no |
| Long-term (ETT×4, Weather) | −1.0% ± 0.2% | yes | −0.4% ± 0.1% | yes, fixed better |
| Zero-shot | −0.4% ± 0.2% | no | +0.2% ± 0.1% | yes, per task better |
| Anomaly detection | +0.02 F1 | no | — | — |

- **Predictions on the headline held, and more.** PEMS, M4 and imputation are findings as
  predicted. So are long-term (−1.0%) and few-shot (−1.4%), which I expected might not survive: the
  run-to-run spread on these tasks is only 0.1–0.5%. Zero-shot (−0.42% ± 0.24%) misses twice the
  spread narrowly.
- **One configuration costs nothing measurable on forecasting**, as predicted. Every difference to
  the per-task version is under 0.7%; the fixed version is better on long-term forecasting, the
  per-task one by 0.2% on zero-shot.
- **The imputation predictions failed, and that is the most important result of the day.** Gated
  refinement alone does not beat the fixed form on ETTh2 on every seed (ETTh1/ETTh2: −1.8% ± 4.1%),
  and mask-aware phase mixing does not beat it on Electricity on every seed (−6.0% ± 7.4%). The
  fixed imputation form itself varies by 3.7% (ETTh1/ETTh2) and 7.4% (Electricity) between seeds.
  Phase mixing's imputation cost, the motivation for the phase-mixing gate and step 1, was +20.1%,
  −2.7% and −2.0% on ETTh2 and +10.5%, +7.4% and −0.1% on Electricity: not a finding. The bad
  ETTh2 cells are a training plateau that strikes at random (on seed 2023 the model without phase
  mixing hit it as well). So yesterday's and this morning's imputation conclusions, drawn from one
  seed, were partly noise. Gated refinement stays: it removed a failure that was consistent within
  the seed-2021 runs and won on all six datasets, though its ungated comparison was never repeated.
- **One consistent imputation effect:** on Electricity at mask 0.5, mask-aware phase mixing is the
  best variant on all three seeds (0.1108–0.1158 against 0.1293–0.1571); at 0.375 it is worse on
  all three.
- **Channel correlation's PEMS gain holds** (−5.25% ± 0.29%, a finding; channel mean −3.12% ±
  0.66%), although the one-seed screen rejected both. The screen's single-seed validation threshold
  was too blunt for a small, consistent effect.
- **Seed 2021 was not always typical:** fixed PEMS 25.79 over three seeds (seed 2021: 25.45); fixed
  Electricity imputation 0.1067 (seed 2021: 0.1158).
- **TimeMixer repeats: one prediction held, one failed.** Its PEMS lead holds (fixed +47.7% ± 2.0%
  behind; TimeMixer 17.46 ± 0.06). The predicted anomaly win did not: TimeMixer scored 75.49, 83.55
  and 83.39 F1, because its seed-2021 MSL run failed (48.0 against 80.2 and 79.4). The fixed
  configuration's difference is +4.5, −2.5 and −2.9 points, not a finding, and TimeMixer is ahead
  on PSM, SMD and SMAP on every seed. The claim "beats TimeMixer on anomaly detection" is withdrawn.

**Reports changed.** New `results_seed_repeats.md`; `results_sparsetsf_plus_report.md` (headline,
seed caveats in Section 4, a three-seed subsection in Section 6, next steps);
`results_sparsetsf_plus_suite.md` (findings); the thesis document (Section 21, notes after Sections
16, 17, 18 and 20, Summary bullet); `CLAUDE.md` (the seed rule and the ETTh2 caution).

---

## 2026-10-21 — 24-hour backbone plan, step 2: channel context for PEMS

**Planned.**
- **The problem.** PEMS is SparseTSFPlus's largest remaining gap to the local TimeMixer (25.45
  against 17.51 MAE, +45%). The backbone treats every channel independently, so it cannot use
  the fact that neighbouring traffic sensors move together. TimeMixer runs PEMS with its channels
  embedded jointly (`channel_independence 0`), which points at cross-channel information as the
  missing ingredient.
- **Two candidates,** each behind a ReZero gate (starts as the model without the unit), applied
  to the forecast, and with no parameter that depends on the channel count, so checkpoints still
  transfer between datasets:
  - `mean`: the channel mean of the window gets its own cross-period map; each channel adds it,
    scaled by its own least-squares loading on that mean, computed from the window rather than
    learned. Source: the aggregate-and-redistribute core of SOFTS (Han et al., 2024). Cost: one
    small period map plus the gate (9 parameters on PEMS, 17 on ETTh1).
  - `corr`: each channel adds a softmax-weighted mix of the other channels' forecasts, weighted
    by how strongly their input windows correlate with its own, with a learned temperature.
    Source: attention across variates in iTransformer (Liu et al., 2024), with the learned
    projections removed. Cost: 2 parameters.
- **Checked before running:** both gates at zero reproduce the fixed configuration exactly;
  gradients reach both gates and the temperature is finite (an early version produced a NaN
  gradient for the temperature and was fixed before any run).
- **Screen.** Both on PEMS03/04/07/08 and, as a guard for datasets that prefer independent
  channels, on ETTh1, ETTm1 and Weather at horizon 96 (14 runs). Each run is the fixed
  configuration's own command plus the unit flag, so the fixed cells are the control.
- **Prediction.** PEMS MAE falls by at least 10%, while ETTh1, ETTm1 and Weather are no more than
  1% worse. **Refuted** if PEMS improves by less than 3%.
- **Decision rule (validation).** A candidate goes to the full suite if its PEMS validation loss
  is at least 5% lower on average and no long-term check is more than 1% worse. The report
  prints this decision from the logs.

**Done.** 14 screen runs (00:14–00:59).

**Found.**

| | PEMS validation (mean Δ) | PEMS test MAE (mean of 4) | Long-term checks, test MSE Δ | Parameters (PEMS) |
|---|---:|---:|---|---:|
| fixed | — | 25.45 | — | 173 |
| + channel mean | −3.7% | 24.46 (−3.9%) | −1.5% to +0.3% | 182 |
| + channel correlation | −4.7% | 24.20 (−4.9%) | −0.7% to 0.0% | 175 |

- **Both units help PEMS on every dataset, by 3–6%, and hurt nothing.** Channel correlation is
  the stronger: test MAE improves on all four PEMS datasets (−4.3% to −5.5%) for 2 extra
  parameters, and the channel-independent long-term datasets are unchanged.
- **Neither passes the pre-registered rule** (PEMS validation at least 5% better). Correlation
  misses narrowly, at 4.7%. Following the rule, neither went to the full suite.
- **The prediction was too optimistic.** It was at least 10% on PEMS; the result is 4–5%. The
  refutation line (under 3%) was not crossed. Against the local TimeMixer (17.51), PEMS stays far
  behind (+38% with channel correlation, from +45%). So this much cross-channel information, a
  mean or a correlation-weighted mix of other channels' forecasts, closes only a small part of the
  PEMS gap. TimeMixer's joint channel embedding does considerably more.
- Both units go into the seed repeats on PEMS (16 runs), to see whether a 4–5% gain is larger
  than the run-to-run spread.

**Reports changed.** `results_sparsetsf_plus_suite.md` (candidate screen table, generated);
`results_sparsetsf_plus_report.md` (channel-context subsection); the thesis document.

**Next.** Seed repeats (step 3, running since 01:01).

---

## 2026-10-21 — 24-hour backbone plan, step 1: phase mixing on inputs with missing values

The plan for the next 24 hours (agreed before an unattended run) is in `CLAUDE.md` ("Active plan")
and in the plan document linked there: phase mixing on inputs with missing values (this entry),
channel context for PEMS, seed repeats, and, if time allows, an automatic period choice. A unit
that passes its decision rule is reported as a **candidate** configuration for review; the
headline fixed configuration does not change.

**Planned.**
- **The problem.** With gated refinement in place, phase mixing is the only source of the
  imputation gap between the fixed configuration (0.0689) and the per-task one (0.0651). It
  helps or is neutral at masks 0.125 and 0.25 on every dataset (−4.1% to +2.5%), but at 0.375 and
  0.5 it costs 31–44% on ETTh2 and 16–26% on Electricity.
- **Hypothesis.** The harm appears only when many points are missing, so the holes are the likely
  cause: mixing along the phase axis spreads the positions that hold no observation into the
  observed hours of each period.
- **Two candidates, both free of parameters:**
  - `allrg_pc`: phase mixing on complete inputs only. The first imputation pass, which still has
    the holes, skips it; the refinement pass, whose input has been filled, keeps it. Forecasting
    and anomaly detection always have complete inputs, so they are bitwise unchanged.
  - `allrg_pm`: mask-aware phase mixing. Only observed positions feed the mixing, rescaled by the
    share of the period that was observed. This is the partial-convolution rule (Liu et al.,
    2018) that mask-aware aggregation already applies to the time convolution.
- **Checked before running:** with every point observed, mask-aware mixing equals plain phase
  mixing exactly; on anomaly inputs (always complete) the complete-only form equals plain phase
  mixing exactly; all units off is still bitwise SparseTSF.
- **Runs.** Both on all 6 datasets × 4 mask rates (48 runs, about 2.5 hours), on top of `allrg`
  (gated refinement, mask-aware aggregation, ungated phase mixing).
- **Prediction.** The cost of phase mixing at masks 0.375 and 0.5 on ETTh2 and Electricity falls
  below 5% (against `u5g`, the same model without phase mixing), the low-mask gains stay, and the
  six-dataset mean falls from 0.0689 to 0.0655 or lower. **Refuted** if that cost stays above 15%:
  then the holes are not the mechanism.
- **Decision rule.** The variant with the lowest mean validation loss becomes a candidate if it
  also beats `allrg` on validation.
- **Also added:** a `--seed` flag for the seed repeats of step 3. Its default is the seed of every
  existing run; a 1-epoch check reproduced the default run to 7 significant digits.

**Done.** 48 imputation runs (21:49–00:14).

**Found.** Six-dataset means of masked MSE:

| | without phase mixing (`u5g`) | plain phase mixing (`allrg`, fixed) | complete inputs only (`allrg_pc`) | **mask-aware (`allrg_pm`)** |
|---|---:|---:|---:|---:|
| test | 0.0651 | 0.0689 | 0.0728 | **0.0657** |
| validation | 0.0713 | 0.0737 | 0.0781 | **0.0717** |

- **Mask-aware phase mixing is the candidate** (lowest validation of the two, and better than
  `allrg` on validation). It brings the fixed imputation form from 0.0689 to 0.0657 (−4.6%), within
  1.0% of the form without phase mixing (0.0651). Against SparseTSF that is −21.5%; against the local
  TimeMixer, +5.7% (the fixed form was +10.8%).
- **The prediction held only partly.** At masks 0.375 and 0.5 on ETTh2 and Electricity, phase
  mixing's cost (against the same model without it) went:

  | Cell | Plain phase mixing | Mask-aware |
  |---|---:|---:|
  | ETTh2, mask 0.5 | +31% | −4.8% |
  | Electricity, mask 0.5 | +16.5% | −14.1% |
  | Electricity, mask 0.375 | +26% | +13% |
  | ETTh2, mask 0.375 | +44% | +47% |

  So "below 5% in every high-mask cell" was not met, and the mean (0.0657) narrowly missed the
  predicted 0.0655 or lower. ETTh2 at 0.375 is the dataset with the training plateau, so the seed
  repeats decide whether that cell is the unit or chance. One new cost: Electricity at mask 0.25 is
  +8.5% where plain phase mixing was −4.1%.
- **Complete inputs only is rejected.** Skipping phase mixing in the first pass costs 23–42% on
  Electricity and 29–39% on ETTh1 at low mask rates. So the first pass needs phase mixing; what
  helps is mixing only the observed points, not removing the mixing. The holes are part of the
  mechanism, but not in the simple form tested by `allrg_pc`.
- **Step 4 closed without training.** On ETTh1 and ETTh2 the FFT rule (as in TimesNet) picks the
  published period, 24. On every other dataset it picks 48, the edge of the allowed band, because
  these spectra are dominated by slow variation. The period-sensitivity probe had already measured
  48 as worse: +6.9% MSE on ETTm1 and +7.7% on Weather. On PEMS08 the probe found the error rising
  with the period (period 3: 23.68 MAE; period 12: 29.25). For SparseTSF the dominant cycle is the
  wrong choice; it benefits from short periods with more segments per window.
  (`results_fft_periods.md`)

**Reports changed.** `results_sparsetsf_plus_ablation.md` (two variants); new
`results_fft_periods.md`; `results_sparsetsf_plus_report.md` (new subsection on phase mixing with
missing values); the thesis document.

**Next.** Step 2 screen (running). The seed repeats include the mask-aware candidate on ETTh1 and
ETTh2.

---

## 2026-10-21 — Gates for refinement and phase mixing

**Planned.** The fixed SparseTSFPlus loses to a tuned one in two places, both in imputation:
refinement on ETTh2 (0.0955 against 0.0703 without it) and phase mixing on Electricity (0.1239
against 0.1053). The thesis rule is that a unit which helps one dataset and hurts another needs a
safe default before it joins the fixed configuration.

- **Evidence that a learned switch can work.** In both cases the unit also raises the *training*
  loss: on ETTh2 at mask 0.125, refinement gives 0.114 against 0.058, and on Electricity at
  mask 0.25 phase mixing gives 0.129 against 0.095. So the harm is visible to the training
  signal; it is not overfitting.
- **Idea.** A ReZero gate (Bachlechner et al., UAI 2021), the same zero-initialised scalar this
  model already uses for its multi-period branches. Each unit's contribution is multiplied by one
  learned number that starts at 0, so a gated unit starts as the model without it, and training
  decides how much of it to use. Cost: 1 parameter per unit.
- **Refinement gate.** The output becomes pass 1 + g·(pass 2 − pass 1). Without the gate, pass 2
  replaces pass 1, so "no refinement" cannot even be represented once the unit is on, and the
  shared weights must serve both the input with holes and the filled one.
- **Phase-mixing gate.** img + g·mix(img). The ungated mixer also starts at zero, yet training
  carries it somewhere worse on Electricity; the gate puts the unit's whole contribution behind
  one number.
- **Checked before running.** With each gate at its starting zero, the gated model's output is
  bitwise identical to the model without that unit (forecasting, imputation, anomaly detection),
  and all units off is still bitwise SparseTSF.
- **Runs.** Two imputation variants on all 6 datasets × 4 mask rates (48 runs, about 3 hours):
  `u5g` (refinement gated) and `allg` (refinement and phase mixing both gated, the candidate
  imputation form of the fixed configuration). Each run's learned gate values go into its log.
- **Predictions, and what would refute them.**
  1. ETTh2: `u5g` comes back to within 5% of no refinement (≤ 0.074), with a small refinement
     gate. Refuted if ETTh2 stays above 0.085.
  2. Where refinement helps (ETTh1, ETTm1, ETTm2, Weather, Electricity), `u5g` stays within 3% of
     ungated `u5`. If the gate stays near zero there too, it only switches refinement off
     everywhere: safe, but useless.
  3. Electricity: `allg` comes back to within 2% of `u5` (≤ 0.1075). Refuted if it stays above
     0.115.
  4. The six-dataset mean of `allg` is at or below the per-task result (0.0716), which would
     close the 3.9% cost of generality in imputation.
- **Caveats.** Imputation early-stops on the test split (upstream behaviour), so these results
  are a sensitivity analysis, and every run uses one seed.

**Done.** 72 imputation runs (3 h 30 m): the two planned variants, plus `allrg` (refinement gated,
phase mixing ungated). `allrg` was added once ETTh2 and Electricity showed that only the refinement
gate works, because it is the imputation form the fixed configuration then takes. Learned gate
values were read from every tested checkpoint.

**Found.** Six-dataset means of masked MSE (lower is better):

| | no units | refinement | + phase mixing (old fixed) | **gated refinement** | both gated | gated refinement + phase mixing (new fixed) |
|---|---:|---:|---:|---:|---:|---:|
| test | 0.0838 | 0.0716 | 0.0744 | **0.0651** | 0.0688 | 0.0689 |
| validation | 0.0904 | 0.0763 | 0.0784 | **0.0713** | 0.0737 | 0.0737 |

- **Prediction 1 was wrong, and the result was better than predicted.** On ETTh2 the refinement gate
  did not switch refinement off; it settled at about 0.5, averaging the two passes. That beat both no
  refinement (0.0641 against 0.0703) and full refinement (0.0955) at every mask rate.
- **Prediction 2 held, and more.** Gated refinement is better than ungated on all six datasets,
  −9.1% on average, and lowest on validation. Its gate rises with the mask rate on five of six
  datasets (more holes, more weight on the refinement pass), and is lowest on the hourly ETT sets
  (0.48–0.70) and near 1 elsewhere.
- **One imputation configuration is now within 0.7% of choosing per dataset** (0.0651 against
  0.0646; before the gate, 8% behind). It beats the local TimeMixer on four of six datasets (ETTh2,
  ETTm1, ETTm2, Weather) and on the mean of the five other than Electricity (0.0572 against 0.0586),
  with 42 to 582 parameters. Electricity stays 30.5% behind.
- **Prediction 3 was refuted: the phase-mixing gate does not work.** Electricity reached 0.1159
  against the 0.115 refutation line; on average the gate changes nothing (0.0688 against 0.0689).
  Phase mixing helps or is neutral at masks 0.125 and 0.25 on every dataset (−4.1% to +2.5%), but
  at 0.375 and 0.5 it costs +31% to +44% on ETTh2 and +16% to +26% on Electricity, gated or not.
  There the gate moves well away from 0 and training ends at the same worse result.
- **Prediction 4 held as stated, but the gap it was meant to close moved.** Both gated (0.0688) is
  below the old per-task 0.0716. But the per-task form improved too, to 0.0651, so the fixed
  configuration (0.0744 → 0.0689, −7.4%) is now 5.8% behind it, all of it from phase mixing.
- **Fixed configuration against the baselines, imputation:** −17.8% against SparseTSF (was −11.2%),
  +10.8% against TimeMixer (was +19.6%). No other task changes, since the refinement gate acts only
  on imputation.
- **A side observation about ETTh2.** Some runs sit on a training-loss plateau around 0.11–0.12
  and either escape late in training or never do. That is half the loss of predicting each window's
  mean (0.24), so it is a partial solution rather than the trivial one. Which side a run lands on
  is partly chance, one more reason for seed repeats.

**Reports changed.** `results_sparsetsf_plus_ablation.md` (three variants, a mean table on test and
validation, learned gate values); `results_sparsetsf_plus_suite.md` (both versions now use gated
refinement; findings); `results_sparsetsf_plus_report.md` (headline, new Section 4 subsection on
gates, Section 5 imputation re-selected on validation, Sections 6–8); `results_sparsetsf_all_tasks.md`
(run counts); the thesis document (new Section 17 on gates; Summary, Sections 7, 14, 15 and 16 updated
to the gated numbers, with the first-run values kept where they explain the history).

**Next.** Make phase mixing safe on inputs with missing values. The harm appearing only when many
points are missing suggests that mixing along the phase axis spreads the holes. Candidates: apply
phase mixing only to complete inputs (in imputation, the refinement pass), or make it mask-aware.
If neither removes the high-mask harm, the holes are not the mechanism. Then seed repeats.

---

## 2026-10-21 — SparseTSFPlus as one model on all eight tasks

**Planned.** Until now every SparseTSFPlus result chose its units per dataset, which is an
ablation, not a model. The thesis's target is one fixed configuration. So SparseTSFPlus was run on
every task and dataset the other models have, in two versions:
- **fixed**: one configuration for everything;
- **per task**: each task's winning unit set, applied to all its datasets.

The gap between the two is the current cost of generality.

**Done.** 220 new runs overnight (about 8 hours) plus 40 same-session energy reference runs.
- **Fixed version:** learned-trend decomposition and phase mixing in the backbone; refinement and
  mask-aware aggregation when inputs have missing values.
- **Both versions:** SparseTSF's published periods and training settings, so each row differs from
  SparseTSF only in the units.
- **Reused, not re-run:** imputation, classification, per-task PEMS and per-task anomaly, where
  identical runs already existed.

**Found.**
- **One configuration costs almost nothing.** The fixed version is within 0.4% of the per-task one
  on every task except imputation (+3.9%). That gap comes from phase mixing on Electricity
  imputation (+17.7%).
- **Against SparseTSF it improves or matches every task:** PEMS −25.4%, imputation −11.2%, M4 OWA
  −6.0%, few-shot −2.0%, long-term −1.8%, zero-shot −0.4%. Anomaly detection and classification
  are unchanged.
- **Against TimeMixer (local)** it wins few-shot (−12.1%), zero-shot (−12.7%) and anomaly detection
  (+4.5 F1). It loses long-term (+8.4%), M4 (+8.7%), PEMS (+45.3%), imputation (+19.6%) and
  classification (−1.5 points).
- **Not yet safe by default:** refinement on ETTh2 imputation and phase mixing on Electricity
  imputation, the two places a fixed SparseTSFPlus still loses to a tuned one.
- **Energy:** the fixed version uses 1.35× SparseTSF's energy and TimeMixer 18.9×
  (14× SparseTSFPlus), with all three measured in the same session. Today's SparseTSF total is 42%
  below July's, while TimeMixer's moved 5%, so only same-session ratios are reliable. The July
  SparseTSF/TimeMixer ratio of 8.7% overstates SparseTSF's cost; same-session it is 5.3%.

**Reports changed.** New `results_sparsetsf_plus_suite.md`; the SparseTSFPlus report (new
headline, Section 6, runtime, next steps); the thesis document (new Section 16 and Summary
bullet); `results_sparsetsf_all_tasks.md` (pointer and coverage
tables).

**Next.** Gates that let refinement and phase mixing switch themselves off, measured with the same
suite runner; then seed repeats.

---

## 2026-10-21 — Runs-and-coverage tables

**Planned.** One place that shows every run in the study, per model and task, against the paper's
protocol, so coverage and gaps are visible at a glance.

**Done.** A "Runs and coverage" section in `results_sparsetsf_all_tasks.md`, counted from the logs
by `benchmarks/tools/build_run_inventory.py`, so it stays current after every new run.

**Found.** 559 finished runs: SparseTSF 187, SparseTSFPlus 185, TimeMixer 146, TimeMixer++ 41.
Three are unfinished and ruled out on this laptop (TimeMixer Traffic 336/720, TimeMixer++ Solar
192). SparseTSF and TimeMixer cover every obtainable cell of the paper's protocol; TimeMixer++ is
paper-only outside long-term forecasting. SparseTSFPlus has unit-variant runs only.

**Reports changed.** `results_sparsetsf_all_tasks.md`.

**Next.** The single-configuration SparseTSFPlus sweep, which is the column still missing.

---

## 2026-10-21 — Anomaly detection extended to MSL and SMAP (4 of 5 datasets)

**Planned.** Anomaly detection covered only 2 of the paper's 5 datasets. MSL and SMAP had been
unobtainable because NASA's original download now returns HTTP 403. A Kaggle mirror of that release
makes them available again.

**Done.** Rebuilt MSL and SMAP from the mirror with the standard (OmniAnomaly) preprocessing. The
rebuilt train and test sizes and channel counts equal the published ones exactly (MSL 58,317 /
73,729 steps × 55; SMAP 135,183 / 427,617 × 25). Ran SparseTSF and TimeMixer on both (4 runs, same
protocol as PSM and SMD). SWaT stays out: it is gated by iTrust, and a Kaggle re-upload was rejected
because it has no redistribution right and appears to lack the standard attack-period test split.

**Found.**
- **Mixed result.** TimeMixer has the higher F1 on three of four datasets (PSM, SMD, SMAP 73.05
  against 66.76), but SparseTSF has the higher average (79.96 against 75.49). That comes entirely from
  MSL, where the untuned TimeMixer catches only a third of the anomalies (F1 48.02 against 77.80).
- **Against the published TimeMixer++ on the same four datasets** (85.75), SparseTSF is 5.8 points
  behind.
- **Recall is the weak side for both models on the NASA data:** SparseTSF recall 69.8 (MSL) and
  53.2 (SMAP) at precision ~88–89.
- **Caveat:** the rebuilt anomaly rates (10.53% MSL, 12.79% SMAP) are slightly below the commonly
  cited 10.72% and 13.13%, probably a revision of NASA's label file, so F1 on these two is close to
  but not strictly identical with the papers' data.

**Reports changed.** `results_comparison_anomaly.md`, `datasets_reference.md`, the cross-task
summary, the SparseTSFPlus report's 8-task table, `results_param_counts.md`, and the thesis
document.

**Next.** Request SWaT from iTrust to complete the five. Otherwise unchanged: gated refinement, then
one frozen SparseTSFPlus configuration across all eight tasks.

---

## 2026-10-12 — Same-machine baselines on every task (second half)

**Planned.** Finish the queue from the first half: TimeMixer's missing imputation cells
(Electricity), TimeMixer classification, and few-shot for TimeMixer, plus SparseTSF's
Electricity-720 few-shot cell that previously ran out of RAM.

**Done.** 39 more runs, one at a time: TimeMixer imputation on Electricity (4 mask rates), TimeMixer
classification on the 10 UEA datasets, TimeMixer few-shot on 6 datasets × 4 horizons, and SparseTSF
few-shot on Electricity at horizon 720 (batch-by-batch metrics). TimeMixer is now run locally on
all eight tasks. Classification needed channel mixing on, because TimeMixer's classification code
has no per-channel path.

**Found.**
- **Imputation, all six datasets:** TimeMixer wins all 24 cells (mean masked MSE 0.0622 against
  SparseTSF's 0.0838) and trains about 6.5× slower. This changes a SparseTSFPlus claim: it matches
  TimeMixer on five of six datasets, but on Electricity it stays 31% behind (0.105 against 0.080).
  Over all six it is 6.5% behind, still closing 81% of SparseTSF's gap.
- **Classification:** an untuned TimeMixer averages 62.37% against SparseTSF's 60.90%. Both are
  far below TimeMixer++'s published 75.9%. TimeMixer wins Heartbeat (75.6 against 54.6) and
  SelfRegulationSCP1; SparseTSF wins JapaneseVowels and PEMS-SF. Part of the published gap is
  likely per-dataset tuning, but an untuned TimeMixer cannot settle that.
- **Few-shot:** SparseTSF leads on ETT (0.441 against 0.513), TimeMixer on Weather (0.254 against
  0.271) and Electricity (0.209 against 0.224), though SparseTSF wins Electricity at horizon 720.
  The local TimeMixer ETT figure is 13% worse than its published 0.453, the one task where the
  local run falls short of the paper. The shared batch size of 32 likely does not suit its
  full-data learning rate.

**Reports changed.** `results_comparison_{imputation,classification,fewshot}.md`, the cross-task
summary in `results_sparsetsf_all_tasks.md`, the SparseTSFPlus report (Section 1 now shows local
TimeMixer on every task; the imputation headline is corrected to five of six datasets),
`results_sparsetsf_plus_ablation.md`, `results_param_counts.md`, and the thesis document.

**Next.** All comparability runs that do not depend on SparseTSFPlus are done. What remains needs
a frozen SparseTSFPlus configuration first: the gated refinement, then one configuration across all
eight tasks, the matched energy sweep, and seed repeats.

---

## 2026-10-12 — Same-machine baselines on every task (first half)

**Planned.** Close the comparability gaps from 2026-10-11 that do not depend on freezing a
SparseTSFPlus configuration. On six of the eight tasks SparseTSF was compared only with published
TimeMixer figures (other hardware, the authors' tuning), so TimeMixer is now run locally on each.
SparseTSF also gets the three long-term datasets it was missing.

**Done.** 48 runs so far, one at a time so the reported runtimes stay clean:
- TimeMixer locally on M4 (6 subsets) and PEMS (4 datasets) with its upstream script settings.
- TimeMixer locally on zero-shot (24 transfers) with the source dataset's long-term configuration.
- TimeMixer locally on anomaly detection (PSM, SMD). TimeMixer publishes no anomaly settings, so it
  uses its own ETTh1 architecture with the task's standard training protocol, the same rule as the
  earlier local TimeMixer imputation runs.
- SparseTSF on Solar-Energy, Electricity and Traffic at seq_len 96 (12 runs), with its upstream
  settings.
- An opt-in setting that computes test metrics batch by batch, because Electricity and Traffic at
  long horizons exceed 16 GB of RAM. It agrees with the default path to 6–7 significant digits.
- Parameter counts for every model, task and dataset that has run, rebuilt from each run's own log.

**Found.**
- **Local TimeMixer reproduces its published numbers:** M4 OWA 0.841 against 0.840, PEMS MAE 17.51
  against 17.41, zero-shot mean MSE 0.448 against 0.467. The earlier comparisons against published
  TimeMixer figures therefore hold on this machine.
- **Zero-shot is now a same-machine win:** SparseTSF beats local TimeMixer on all six transfer
  pairs (mean MSE 0.393 against 0.448). This is the strongest generalisation result in the study.
- **Anomaly:** TimeMixer F1 90.45 against SparseTSF 87.64 over PSM and SMD. Most of the gap is SMD
  recall (81.6 against 73.9), the identity-map problem studied in the SparseTSFPlus ablation.
- **M4:** SparseTSF is 15.6% behind on OWA (0.972 against 0.841), with 13–33 parameters against
  10,525–100,069.
- **PEMS:** SparseTSF's MAE is 95% higher (34.13 against 17.51). TimeMixer has 0.87–1.24 M
  parameters against SparseTSF's 21, yet trains in only about twice the time (1,404 s against
  666 s). A parameter ratio does not translate into a runtime or energy ratio.
- **Solar, Electricity, Traffic:** at seq_len 96 SparseTSF trails TimeMixer at every horizon, which
  fits its having only four 24-hour periods of context.

**Reports changed.** `results_comparison_{m4,pems,zeroshot,anomaly,sparsetsf}.md` and the new
`results_param_counts.md`.

**Next.** The queue continues with TimeMixer imputation on Electricity, TimeMixer classification,
and few-shot (TimeMixer, plus SparseTSF's missing Electricity-720 cell). After that, the gated
refinement and a single frozen SparseTSFPlus configuration.

---

## 2026-10-11 — Unit ablations finished on every target task; log started

**Planned.** Measure every unit grafted onto SparseTSF so far, on the tasks it was built for, and
check each against plain SparseTSF under identical settings. The aim was to know which units earn
their parameters before designing a single fixed configuration.

**Done.** 97 runs since the last commit (2026-09-18), bringing the SparseTSFPlus study to 204
runs (about 4 h 15 min of training):
- forecasting ablation on ETTh1, ETTm1 and Weather, with a horizon-96 screen of 8 variants and the
  validation winner at all four horizons (36 runs)
- PEMS03/04/07/08 short-term (8 runs)
- leave-one-out reconstruction for anomaly detection on PSM and SMD (4 runs)
- imputation extended from 2 to 6 datasets: ETTh2, ETTm2, Weather and Electricity added (49 runs)

Every control row reproduced the published SparseTSF number exactly.

**Found.**
- **Imputation:** 20.9% lower error than SparseTSF across six datasets. On the five datasets where
  TimeMixer was run locally, the mean is 0.0584 against TimeMixer's 0.0586, i.e. parity at 41–597
  parameters against ~75,500. This needs the configuration chosen per dataset, and on ETTh2
  validation chose no units at all. With one configuration fixed everywhere, SparseTSFPlus is
  10–13% behind TimeMixer instead.
- **PEMS:** phase-axis mixing at period 4 lowers mean MAE from 34.13 to 25.50 (−25%) at 93
  parameters. That closes 52% of the gap to TimeMixer's published 17.41, and comes within 0.6% of
  a dense 1,153-parameter model.
- **Long-term forecasting:** the learned-trend decomposition was best on validation for all three
  datasets. Over 12 cells, mean MSE goes from 0.3754 to 0.3715 (−1.0%), which is within the range
  one seed cannot settle. Holding the trend flat made every dataset worse (+13% to +27%), and
  combining phase mixing with decomposition added nothing.
- **Anomaly:** leave-one-out reconstruction is rejected. F1 changed from 95.26 to 93.23 on PSM and
  from 80.02 to 80.55 on SMD.

**Reports changed.** `results_sparsetsf_plus_report.md`, `results_sparsetsf_plus_ablation.md`,
new `results_sparsetsf_plus_forecast.md` and `results_sparsetsf_plus_anomaly.md`, and the thesis
document.

**Next.**
1. Make the refinement pass safe by default, with a gate that can learn to switch it off. ETTh2,
   where refinement hurts, is the main reason one fixed configuration is 10–13% behind TimeMixer
   on imputation.
2. Freeze one SparseTSFPlus configuration and run it over the full 8-task suite.
3. Close the comparability gaps below.

**Comparability gaps (the runs still missing).**

| Gap | Runs | Why it matters |
|---|---:|---|
| SparseTSFPlus, frozen configuration, full 8-task suite | ~113 | Without it, SparseTSFPlus has no one-model result to compare |
| SparseTSFPlus in the matched carbon sweep | 20 | No energy figure for the new model yet |
| Parameter counts for every model on every task | 0 (no training) | `count_params.py` covers long-term ETTh only |
| Repeat headline cells over 2 more seeds | ~40–60 | Every run so far uses one seed |
| SparseTSF long-term on Solar, Electricity, Traffic | 12 | Paper protocol has 8 datasets; SparseTSF has 5 |
| TimeMixer local on M4, PEMS, few-shot, zero-shot, anomaly, classification | ~70 | Those six tasks compare against published numbers only, so there is no same-machine accuracy or energy |
| TimeMixer imputation on Electricity | 4 | Imputation mean is over 5 datasets for TimeMixer, 6 for SparseTSF |

Not feasible here; recorded as limitations:
- TimeMixer Traffic 336/720: Traffic 192 alone took 25 h.
- TimeMixer++ Electricity, Traffic and Solar 192–720.
- MSL, SMAP and SWaT: the data is unobtainable.
- Few-shot Electricity at horizon 720: exceeds RAM.
