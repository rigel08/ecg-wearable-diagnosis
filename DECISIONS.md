# Decisions log

Every choice that could change a result, when it was made, and why. Choices were made before the
test fold was scored unless stated otherwise.

| # | Decision | Why | Alternative not taken |
|---|---|---|---|
| 1 | Task = 5 PTB-XL diagnostic superclasses, multi-label | Standard benchmark task (Strodthoff et al. 2021), so our numbers are comparable | 71 statements or 23 subclasses: more interesting, far fewer positives per class |
| 2 | Official `strat_fold`: 1-8 train, 9 validation, 10 test | Patient-wise, and folds 9-10 have human-validated labels. Leak check in `tests/test_data.py` (0 shared patients) | Random split: leaks patients with several ECGs |
| 3 | 100 Hz records only | Enough for the superclasses (QRS is 8-10 samples), and 5x less data for an 8 GB laptop. The benchmark reports the same task at 100 Hz | 500 Hz: finer detail, needs a bigger machine |
| 4 | Every diagnostic statement counts, whatever its likelihood value | Same as the benchmark code, so the comparison is fair | Likelihood >= 50 only: cleaner labels, not comparable |
| 5 | resnet1d_wang as the workhorse; conv_transformer as the "stronger" candidate | Measured on this Mac: resnet1d_wang 20 s/epoch, conv_transformer 34 s, inception1d 165 s, xresnet1d50 462 s, xresnet1d101 615 s (`scripts/speed_test.py`). Only the first two fit the time budget | xresnet1d101 / inception1d: benchmark models, would take 3-5 h per run here |
| 6 | 20 epochs per run (30 planned) | Another session's data job filled RAM and slowed epochs ~2-3x. All runs use 20, so the comparisons stay like for like. A first 30-epoch attempt was stopped after 3 epochs, before any result was saved | Fewer seeds at 30 epochs |
| 7 | Main architecture = best **mean validation** macro AUROC | Pre-declared in `src/config.py`; the test set never picks a model | Best test score: optimistic |
| 8 | Thresholds = Youden's J per class on validation | Balanced sensitivity/specificity with no clinical cost information available | Fixed-sensitivity thresholds (Level 3 style): needs a clinical target per class |
| 9 | Smartwatch = **Lead I** | A watch measures left arm minus right arm through the wrist and finger, which is Lead I. Lead II only added as a patch-like setting | Simulated watch signals: no open data of that kind with PTB-XL labels |
| 10 | Lead sets 12 / 6 limb / 3 (I, II, V2) / 2 (I, II) from the PhysioNet/CinC 2021 challenge | Citable, standard reduced-lead sets | Our own picks |
| 11 | Missing lead = 0 after normalisation (flat line at the training mean) | The most neutral "no signal" value for the network | Random noise: adds a second variable |
| 12 | Lead-dropout model: with probability 0.5 a training sample keeps only one of the reduced lead sets | Teaches one network all the evaluated settings. Note: it is trained on the same lead sets it is tested on | Random per-lead dropout: more general, weaker on the exact sets |
| 13 | Condition-level analysis scores the parent superclass output on subclass positives vs records without that superclass | The model has 5 outputs; this asks "does the MI output still find *inferior* MI with Lead I?" Conditions with < 20 test positives are not reported | Training subclass heads: more runs than the budget allowed |
| 14 | Atrial fibrillation is **not** analysed | AFib is a *rhythm* statement in PTB-XL, not one of the 5 diagnostic superclasses, so our model has no AFib output. It is the condition watches are actually cleared for; we say so rather than invent a number | Training a rhythm model: listed as future work |
| 15 | Synthetic noise (baseline wander, EMG, 50 Hz) | No extra download; SNR exactly controlled | MIT-BIH Noise Stress Test recordings: more realistic, extra download |
| 16 | Georgia (CinC 2021) as the external set, SNOMED codes mapped by hand to superclasses (`src/external.py`) | Open, 12-lead, different country and decade. Only 7 MI records, so MI is not scored externally | Chapman-Shaoxing: similar, bigger download |
| 17 | Explanations from one network (resnet1d_wang seed 0) reading the full 10 s record | Grad-CAM needs a single network; resnet1d_wang keeps full time resolution | Ensemble attributions: harder to sanity-check |
| 18 | Demo uses seed-0 resnet1d_wang models for 12 / 2 / 1 lead, temperature-scaled | Small (about 2 MB each), fast on a CPU Space | The ensemble: 3x slower, same story |
