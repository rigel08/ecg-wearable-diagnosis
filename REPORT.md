# Twelve to One: how much of a hospital ECG survives on a smartwatch?

*A reproducible study of 12-lead and reduced-lead ECG diagnosis on PTB-XL, with robustness,
calibration, fairness, explainability and external validation.*

> Not for clinical use. All numbers below are generated from `results/*.json` by
> `scripts/fill_docs.py`; a test (`tests/test_results.py`) fails if a 3-decimal number in this file
> is not in the saved results.

## Abstract

We trained 1D convolutional and convolution-transformer networks on PTB-XL (21,388 labelled 10 s
ECGs, official patient-wise folds) to detect five diagnostic superclasses. The main 12-lead model
(resnet1d_wang, 3-seed ensemble) reaches macro AUROC
0.930 (95% CI 0.923-0.936) on the test fold, in line with the published
benchmark (0.930). Training a dedicated model on the smartwatch lead (Lead I) gives
0.839 (0.828-0.849), a paired change of
-0.091 (-0.100 to -0.082); two limb leads give 0.898. Simply
handing the 12-lead model a Lead I recording is far worse (0.571). At the level of
individual conditions, complete bundle-branch blocks and AV block keep all of their discrimination with Lead I alone, while
inferior MI (0.940 -> 0.756) and incomplete RBBB
(0.953 -> 0.743) lose about half of theirs. Lead II alone recovers
inferior MI (0.867). The model is well calibrated (ECE
0.013), robust to moderate noise, fragile to arm-lead reversal, and transfers to a US dataset
with a drop (Georgia macro AUROC 0.852 over four classes).

## 1. Data

| Split | Records | Patients | NORM | MI | STTC | CD | HYP |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 17084 | 14823 | 7596 | 4379 | 4186 | 3907 | 2119 |
| val | 2146 | 1917 | 955 | 540 | 528 | 495 | 268 |
| test | 2158 | 1877 | 963 | 550 | 521 | 496 | 262 |

Patient overlap train/val/test: 0, 0, 0. Records without a diagnostic superclass dropped: 411.

* PTB-XL v1.0.3, 100 Hz records only. Labels: diagnostic SCP statements mapped to 5 superclasses
  with `scp_statements.csv`, every diagnostic statement counted regardless of its likelihood
  value (benchmark convention). Records with no diagnostic statement were dropped.
* Splits: official `strat_fold` (1-8 / 9 / 10). Patient overlap between splits: 0 (tested).
* External: Georgia 12-lead (Emory, PhysioNet/CinC 2021). 500 Hz -> 100 Hz polyphase resampling,
  first 10 s. SNOMED-CT codes mapped by hand to superclasses (`src/external.py`), "sinus rhythm
  only" taken as NORM. 9554 records kept; MI has 7 cases and is not evaluated.

## 2. Methods

**Models.** `resnet1d_wang` (3 residual blocks, 128 channels, kernels 5/3, no downsampling,
0.44 M parameters) and `conv_transformer` (stride-4 convolutional stem, 4 pre-norm Transformer
layers, d = 128, sinusoidal positions, 0.67 M). Both end in concatenated average and max pooling
and a 2-layer head. `inception1d` and `xresnet1d101` were implemented but measured at 165 s and
615 s per epoch on the M2 (vs 20 s), so they were not trained (DECISIONS.md #5).

**Training.** Random 2.5 s crops, AdamW (weight decay 0.01), one-cycle LR 1e-3, batch 128,
20 epochs, BCE loss; the epoch with the best validation macro AUROC is kept. Test-time: 7 windows
of 2.5 s (stride 1.25 s), logits averaged. Normalisation: per-lead mean and SD of the training folds.

**Model selection.** The main architecture is the one with the best mean validation macro AUROC
over seeds, declared before scoring the test fold. Headline = seed ensemble (mean logits).

**Lead ablation.** Lead sets from the CinC 2021 challenge (12, 6 limb, 3 = I/II/V2, 2 = I/II)
plus Lead I and Lead II alone. Three arms: (a) the 12-lead ensemble with missing leads set to 0
after normalisation; (b) dedicated `resnet1d_wang` models trained on each lead set; (c) one model
trained with structured lead dropout (p = 0.5 a sample keeps only one reduced lead set).
Differences vs 12 leads use a paired bootstrap over test records.

**Condition-level analysis.** For each PTB-XL diagnostic subclass with at least 20 test
positives, the parent superclass output is scored on records with that subclass (positives) vs
records without the parent superclass (negatives). "Kept" = (AUROC_k - 0.5) / (AUROC_12 - 0.5).

**Statistics.** Percentile bootstrap, 1,000 resamples of test records (300-500 for the many
robustness and subgroup conditions), seed 12345. Thresholds: Youden's J per class on validation.

**Calibration and referral.** ECE (15 bins, all five outputs pooled), Brier score; one temperature
fitted on validation. Referral: uncertainty = mean binary entropy over the five outputs; cutoff at
the validation 90th percentile.

**Robustness.** Synthetic baseline wander (0.05-0.5 Hz sinusoids), EMG (5-50 Hz filtered Gaussian
noise) and 50 Hz mains, each at 24/18/12/6/0 dB record-level SNR; single-lead and random multi-lead
disconnection (flat 0 mV); all chest leads off; left/right arm reversal.

**Explainability.** Integrated gradients (32 steps, flat-line baseline) and 1D Grad-CAM on
`resnet1d_wang` seed 0 reading full 10 s records. Sanity checks: lead localisation for inferior
vs anterior MI, beat-phase enrichment using automatic R-peak detection, model-randomisation test.

## 3. Results

### 3.1 12-lead performance and the benchmark

| Model | Params | Seeds | Per-seed test AUROC | Seed-ensemble AUROC (95% CI) | Mean val AUROC | Published |
|---|---:|---:|---|---|---:|---:|
| conv_transformer | 0.67 M | 3 | 0.928, 0.927, 0.929 | 0.930 (0.922-0.936) | 0.933 | not in benchmark |
| resnet1d_wang | 0.44 M | 3 | 0.929, 0.927, 0.929 | 0.930 (0.923-0.936) | 0.933 | 0.930 |
| all-architecture ensemble | | 6 runs | | 0.931 (0.924-0.937) | | |

Main architecture (best mean validation AUROC): **resnet1d_wang**.

**Do we match the benchmark?** Yes. The resnet1d_wang seed ensemble scores 0.930
(0.923-0.936), and the published 0.930 lies inside the interval. Individual seeds score
0.928 on average (SD 0.001), slightly below,
as expected from a single 20-epoch schedule without tuning. The convolution-transformer was not better
(ensemble 0.930; mean validation
0.933 vs 0.933), so resnet1d_wang stayed the
main model under the pre-declared rule. Pooling all six networks gives 0.931.
Hypertrophy is the hardest class (0.900), consistent with the benchmark paper.

| Class | AUROC (95% CI) | Threshold (val) | Sensitivity (95% CI) | Specificity (95% CI) |
|---|---|---:|---|---|
| NORM | 0.952 (0.943-0.960) | 0.406 | 0.938 (0.923-0.953) | 0.814 (0.791-0.836) |
| MI | 0.937 (0.927-0.948) | 0.176 | 0.875 (0.847-0.900) | 0.848 (0.829-0.865) |
| STTC | 0.938 (0.927-0.949) | 0.214 | 0.887 (0.859-0.913) | 0.855 (0.839-0.872) |
| CD | 0.922 (0.906-0.936) | 0.168 | 0.839 (0.805-0.869) | 0.868 (0.853-0.885) |
| HYP | 0.900 (0.878-0.920) | 0.092 | 0.805 (0.756-0.852) | 0.838 (0.821-0.854) |
| **macro** | **0.930** (0.923-0.936) | | | |

![ROC](results/figures/roc_main.png)

### 3.2 Lead ablation

| Leads | (a) 12-lead model, leads zeroed | (b) dedicated model | change (b) vs 12 | (c) lead-dropout model | dedicated macro AUPRC |
|---|---|---|---|---|---|
| 12 (all) | 0.930 (0.923-0.936) | 0.930 (0.923-0.936), 3 seed(s) | +0.000 (+0.000 to +0.000) | 0.926 (0.919-0.933) | 0.830 (0.814-0.846) |
| 6-limb (I, II, III, aVR, aVL, aVF) | 0.752 (0.740-0.765) | 0.896 (0.888-0.905), 1 seed(s) | -0.033 (-0.040 to -0.028) | 0.890 (0.881-0.899) | 0.760 (0.744-0.778) |
| 3 (I, II, V2) | 0.758 (0.746-0.771) | 0.918 (0.910-0.925), 1 seed(s) | -0.012 (-0.016 to -0.008) | 0.905 (0.896-0.913) | 0.799 (0.782-0.815) |
| 2 (I, II) | 0.683 (0.671-0.698) | 0.898 (0.889-0.906), 3 seed(s) | -0.032 (-0.039 to -0.026) | 0.884 (0.875-0.893) | 0.763 (0.746-0.781) |
| 1-leadI (I) | 0.571 (0.558-0.584) | 0.839 (0.828-0.849), 3 seed(s) | -0.091 (-0.100 to -0.082) | 0.824 (0.812-0.835) | 0.659 (0.640-0.681) |
| 1-leadII (II) | 0.557 (0.544-0.570) | 0.855 (0.846-0.866), 1 seed(s) | -0.074 (-0.083 to -0.065) | 0.841 (0.830-0.851) | 0.674 (0.657-0.695) |

![Lead ablation](results/figures/lead_ablation.png)

| Leads | NORM | MI | STTC | CD | HYP |
|---|---:|---:|---:|---:|---:|
| 12 | 0.952 | 0.937 | 0.938 | 0.922 | 0.900 |
| 6-limb | 0.932 | 0.890 | 0.919 | 0.886 | 0.855 |
| 3 | 0.943 | 0.931 | 0.930 | 0.920 | 0.866 |
| 2 | 0.932 | 0.891 | 0.920 | 0.889 | 0.857 |
| 1-leadI | 0.894 | 0.794 | 0.875 | 0.823 | 0.809 |
| 1-leadII | 0.902 | 0.825 | 0.878 | 0.871 | 0.801 |

| Leads | NORM | MI | STTC | CD | HYP |
|---|---:|---:|---:|---:|---:|
| 12 | 0.936 (0.45) | 0.861 (0.25) | 0.835 (0.24) | 0.851 (0.23) | 0.669 (0.12) |
| 6-limb | 0.905 (0.45) | 0.767 (0.25) | 0.783 (0.24) | 0.795 (0.23) | 0.552 (0.12) |
| 3 | 0.925 (0.45) | 0.850 (0.25) | 0.813 (0.24) | 0.843 (0.23) | 0.562 (0.12) |
| 2 | 0.908 (0.45) | 0.767 (0.25) | 0.781 (0.24) | 0.800 (0.23) | 0.557 (0.12) |
| 1-leadI | 0.849 (0.45) | 0.575 (0.25) | 0.692 (0.24) | 0.696 (0.23) | 0.481 (0.12) |
| 1-leadII | 0.863 (0.45) | 0.655 (0.25) | 0.687 (0.24) | 0.758 (0.23) | 0.408 (0.12) |

Four observations.

1. **Dedicated models degrade gracefully; reused hospital models collapse.** With Lead I, a model
   trained for Lead I keeps 0.839, but the 12-lead ensemble with the other 11 leads
   flat falls to 0.571. Flat chest leads are far outside its training distribution.
2. **Physics check passed.** The 6 limb leads are linear combinations of I and II, and the two
   dedicated models agree: 0.896 (6 limb) vs 0.898
   (I + II). The re-mixing adds nothing.
3. **One chest lead is worth a lot.** Adding V2 to I and II (3 leads) recovers most of the gap:
   0.918, change -0.012 (-0.016 to -0.008), mostly through MI
   (0.931 vs 0.891 without V2).
4. **One model for every device is nearly free.** The lead-dropout model loses
   0.004 at 12 leads and stays within about 0.015 of the
   dedicated models elsewhere (Lead I 0.824). It was trained on the same lead sets
   it is tested on, so this is not evidence for arbitrary missing-lead patterns.

**At an operating point**, the Lead I model detects MI with sensitivity
0.611 and specificity
0.816, against
0.875 / 0.848 with 12 leads
(thresholds from validation). Seeds: 12-lead, 2-lead and Lead I settings are 3-seed ensembles; 6 limb, 3 leads,
Lead II and the lead-dropout model are single seeds because time ran out.

### 3.3 Which conditions survive on a watch?

| Condition | Parent | n+ | 12 leads | 2 | 1-leadI | 1-leadII | change with Lead I (95% CI) | Lead I keeps |
|---|---|---:|---|---|---|---|---|---:|
| incomplete RBBB | CD | 112 | 0.953 (0.934-0.970) | 0.799 | 0.743 | 0.756 | -0.211 (-0.256 to -0.168) | 54% |
| inferior MI | MI | 327 | 0.940 (0.927-0.952) | 0.928 | 0.756 | 0.867 | -0.184 (-0.209 to -0.161) | 58% |
| fascicular block | CD | 179 | 0.967 (0.949-0.980) | 0.973 | 0.821 | 0.952 | -0.146 (-0.183 to -0.112) | 69% |
| inferior ischaemia | STTC | 40 | 0.924 (0.883-0.959) | 0.947 | 0.796 | 0.963 | -0.128 (-0.180 to -0.083) | 70% |
| LV hypertrophy | HYP | 214 | 0.942 (0.924-0.956) | 0.886 | 0.838 | 0.820 | -0.103 (-0.128 to -0.081) | 77% |
| anterior MI | MI | 306 | 0.957 (0.945-0.968) | 0.875 | 0.859 | 0.817 | -0.098 (-0.118 to -0.078) | 79% |
| ST/T change (other) | STTC | 222 | 0.926 (0.910-0.940) | 0.892 | 0.835 | 0.849 | -0.091 (-0.116 to -0.073) | 79% |
| normal ECG | NORM | 963 | 0.952 (0.943-0.959) | 0.932 | 0.894 | 0.902 | -0.058 (-0.069 to -0.048) | 87% |
| lateral MI | MI | 20 | 0.836 (0.771-0.903) | 0.798 | 0.780 | 0.644 | -0.056 (-0.135 to +0.035) | 83% |
| left atrial enlargement | HYP | 42 | 0.779 (0.710-0.843) | 0.770 | 0.733 | 0.764 | -0.046 (-0.101 to +0.009) | 83% |
| ischaemia (non-specific) | STTC | 128 | 0.972 (0.956-0.984) | 0.956 | 0.936 | 0.923 | -0.036 (-0.057 to -0.020) | 92% |
| non-specific ST change | STTC | 77 | 0.930 (0.903-0.954) | 0.928 | 0.898 | 0.883 | -0.032 (-0.053 to -0.010) | 93% |
| anterior ischaemia | STTC | 93 | 0.952 (0.934-0.968) | 0.938 | 0.930 | 0.870 | -0.022 (-0.046 to +0.001) | 95% |
| IV conduction delay | CD | 79 | 0.771 (0.707-0.822) | 0.774 | 0.755 | 0.746 | -0.016 (-0.063 to +0.029) | 94% |
| complete RBBB | CD | 54 | 1.000 (0.999-1.000) | 0.999 | 0.999 | 0.983 | -0.001 (-0.002 to +0.000) | 100% |
| AV block | CD | 82 | 0.898 (0.865-0.926) | 0.894 | 0.898 | 0.918 | -0.000 (-0.023 to +0.027) | 100% |
| complete LBBB | CD | 54 | 0.999 (0.997-1.000) | 0.999 | 0.999 | 0.991 | +0.001 (+0.000 to +0.002) | 100% |

![Conditions](results/figures/watch_conditions.png)

Before the run (LEARN notes, section 4.2) we predicted big Lead I drops for anterior MI and LVH,
a moderate drop for inferior MI, and small drops for bundle-branch blocks and AV block.

* **Confirmed:** complete LBBB, complete RBBB and AV block lose nothing (all within 0.002 of 12 leads,
  or above). A wide QRS and a long PR interval are visible in any lead.
* **Partly wrong: inferior MI dropped more than anterior MI** (-0.184 vs
  -0.098). Lead I is the one limb lead that does *not* face the inferior wall. Lead II,
  which does, recovers inferior MI to 0.867 and is worse than Lead I for anterior MI
  (0.817). Anterior MI kept more than expected, probably through Q waves and R-wave loss
  that also project onto Lead I.
* **Axis needs two leads.** Fascicular blocks are axis deviations, defined by comparing leads I and
  aVF. Lead I alone: 0.821; I + II: 0.973.
* **Incomplete RBBB is the biggest loss** (0.953 -> 0.743): its
  signature (rSR' in V1) lives in a chest lead. Even 2 limb leads only reach 0.799.
* **LVH** keeps 77% of its skill (0.838), more than voltage criteria suggest,
  but its AUPRC with Lead I is low (HYP superclass 0.481 at 12% prevalence).

Caveats: subclass AUROCs on 20-60 positives have wide intervals; lateral MI (n = 20) and left
atrial enlargement are inconclusive.

### 3.4 Calibration and selective prediction

Temperature fitted on validation: T = 1.077.

| | ECE (95% CI) | Brier (95% CI) |
|---|---|---|
| before | 0.013 (0.010-0.020) | 0.079 (0.075-0.084) |
| after temperature | 0.010 (0.008-0.017) | 0.079 (0.075-0.083) |

Referred on test: 9.5% (206 records).

| | macro AUROC (95% CI) | records with >=1 wrong label |
|---|---|---:|
| all records | 0.930 (0.923-0.936) | 0.488 |
| kept by model | 0.935 (0.928-0.942) | 0.446 |
| referred | 0.804 (0.770-0.832) | 0.883 |

### 3.5 Subgroups

| Group | n | macro AUROC (95% CI) | ECE | NORM AUROC | MI AUROC | STTC AUROC | CD AUROC | HYP AUROC |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| sex=male | 1110 | 0.939 (0.931-0.947) | 0.011 | 0.957 | 0.951 | 0.952 | 0.933 | 0.904 |
| sex=female | 1048 | 0.920 (0.909-0.930) | 0.014 | 0.947 | 0.921 | 0.922 | 0.912 | 0.896 |
| age=0-39 | 284 | 0.940 (0.917-0.961) | 0.016 | 0.891 | 0.990 | 0.948 | 0.898 | 0.973 |
| age=40-59 | 639 | 0.926 (0.911-0.941) | 0.008 | 0.929 | 0.943 | 0.949 | 0.914 | 0.893 |
| age=60-79 | 914 | 0.922 (0.911-0.934) | 0.015 | 0.949 | 0.915 | 0.929 | 0.919 | 0.899 |
| age=80+ | 321 | 0.886 (0.863-0.910) | 0.021 | 0.908 | 0.902 | 0.889 | 0.916 | 0.815 |

Male minus female macro AUROC: +0.020 (95% CI +0.006 to +0.033).

![Calibration, referral, subgroups](results/figures/calibration_selective_fairness.png)

* **Sex:** the model is better for men than women: +0.020 (+0.006 to +0.033), an interval that
  excludes zero. The gap is largest for MI (0.951 vs
  0.921) and STTC. This matches clinical knowledge that ECG criteria
  for ischaemia are less reliable in women, but it could also reflect label mix; we did not adjust.
* **Age:** performance falls in the oldest band (80+: 0.886, HYP
  0.815), where co-existing findings are common. Ages over 89 are coded as 300
  in PTB-XL and were put in this band.
* **Referral:** the 10% least-confident ECGs are much harder (macro AUROC
  0.804), and removing them lifts the rest to 0.935.
  The gain on kept cases is small because 90% of the work stays with the model.

### 3.6 Robustness

| Condition | main model | change | lead-dropout model | change |
|---|---|---|---|---|
| clean | 0.930 |  | 0.926 |  |
| baseline_wander@24dB | 0.930 | -0.000 (-0.000 to +0.000) |  | |
| baseline_wander@18dB | 0.930 | -0.000 (-0.000 to +0.000) |  | |
| baseline_wander@12dB | 0.928 | -0.002 (-0.003 to -0.001) |  | |
| baseline_wander@6dB | 0.924 | -0.006 (-0.008 to -0.005) |  | |
| baseline_wander@0dB | 0.908 | -0.021 (-0.026 to -0.018) |  | |
| emg@24dB | 0.930 | -0.000 (-0.000 to +0.000) |  | |
| emg@18dB | 0.929 | -0.001 (-0.001 to -0.000) |  | |
| emg@12dB | 0.926 | -0.003 (-0.005 to -0.002) |  | |
| emg@6dB | 0.916 | -0.014 (-0.018 to -0.012) |  | |
| emg@0dB | 0.877 | -0.053 (-0.059 to -0.047) |  | |
| powerline@24dB | 0.930 | -0.000 (-0.000 to +0.000) |  | |
| powerline@18dB | 0.929 | -0.000 (-0.001 to -0.000) |  | |
| powerline@12dB | 0.928 | -0.002 (-0.002 to -0.001) |  | |
| powerline@6dB | 0.924 | -0.006 (-0.007 to -0.004) |  | |
| powerline@0dB | 0.917 | -0.013 (-0.015 to -0.010) |  | |
| disconnect:I | 0.923 | -0.007 (-0.009 to -0.005) | 0.904 | -0.022 |
| disconnect:II | 0.926 | -0.003 (-0.005 to -0.002) | 0.904 | -0.022 |
| disconnect:III | 0.922 | -0.007 (-0.009 to -0.005) | 0.923 | -0.003 |
| disconnect:aVR | 0.925 | -0.005 (-0.007 to -0.003) | 0.922 | -0.004 |
| disconnect:aVL | 0.926 | -0.004 (-0.006 to -0.002) | 0.923 | -0.003 |
| disconnect:aVF | 0.927 | -0.003 (-0.005 to -0.001) | 0.923 | -0.003 |
| disconnect:V1 | 0.918 | -0.012 (-0.015 to -0.009) | 0.918 | -0.008 |
| disconnect:V2 | 0.925 | -0.005 (-0.007 to -0.003) | 0.921 | -0.005 |
| disconnect:V3 | 0.925 | -0.005 (-0.007 to -0.003) | 0.924 | -0.003 |
| disconnect:V4 | 0.926 | -0.004 (-0.005 to -0.002) | 0.923 | -0.003 |
| disconnect:V5 | 0.909 | -0.021 (-0.026 to -0.016) | 0.914 | -0.012 |
| disconnect:V6 | 0.921 | -0.009 (-0.012 to -0.006) | 0.918 | -0.008 |
| disconnect:random2 | 0.904 | -0.025 (-0.031 to -0.020) | 0.898 | -0.028 |
| disconnect:random4 | 0.871 | -0.059 (-0.066 to -0.051) | 0.859 | -0.067 |
| disconnect:random6 | 0.823 | -0.107 (-0.117 to -0.097) | 0.811 | -0.115 |
| disconnect:all_precordial | 0.752 | -0.178 (-0.190 to -0.166) | 0.890 | -0.036 |
| arm_lead_reversal | 0.724 | -0.206 (-0.218 to -0.194) | 0.676 | -0.250 |

![Robustness](results/figures/robustness.png)

* **Noise:** the model shrugs off realistic noise down to about 6 dB SNR (largest drop at 6 dB:
  muscle noise, -0.014). At 0 dB, where noise is as strong as the heart signal, muscle
  noise hurts most (0.877), then baseline wander (0.908) and
  powerline (0.917). Training on random 2.5 s crops and standardising per lead probably helps.
* **One electrode off** costs at most 0.021 (worst: V5), so the
  12 leads are redundant enough for single failures. Several leads off adds up: 6 random leads
  0.823, all chest leads 0.752.
* **Arm-lead reversal is the biggest failure:** 0.724
  (-0.206 (-0.218 to -0.194)), worse than any noise we tried, and the model gives no warning. It is a
  common, cheap-to-detect error, so a reversal detector should sit in front of any deployed model.
* **The lead-dropout model is a trade, not a free lunch.** With all chest leads off it keeps
  0.890 (vs 0.752 for the main model),
  because that is a setting it trained on. But it leans harder on leads I and II: losing either costs it
  0.022, and it is even worse under arm reversal
  (0.676).

### 3.7 Explanations and their sanity checks

Model resnet1d_wang_L12_s0 reading full 10 s records: test macro AUROC 0.926.

| Check | Inferior MI (n=185) | Anterior MI (n=179) | Mann-Whitney p |
|---|---:|---:|---:|
| share of MI attribution in II, III, aVF (chance 0.250) | 0.253 | 0.208 | 2.5e-12 |
| share of MI attribution in V1-V4 (chance 0.333) | 0.349 | 0.414 | 6.6e-19 |
| cases with expected region above chance | 54% | 92% | |

Grad-CAM beat-phase enrichment (median; 1 = attention proportional to time share):

| Output | QRS | ST-T | other |
|---|---:|---:|---:|
| MI (n=300) | 1.48 | 1.07 | 0.67 |
| STTC (n=300) | 1.64 | 0.86 | 0.88 |
| NORM (n=300) | 0.86 | 2.35 | 0.04 |

Randomisation test (median Spearman, n=40): trained vs random network IG 0.56; Grad-CAM 0.03; IG vs |input| 0.61.

![Lead share](results/figures/ig_lead_share.png)

Examples (all from the test fold; chosen by rule, not by hand: the strongest success, the worst
localisation among detected inferior MIs, the most confident miss and the most confident false alarm):

| Success: inferior MI | Success: anterior MI |
|---|---|
| ![](results/figures/ig_imi_success.png) | ![](results/figures/ig_ami_success.png) |
| **Failure: mislocalised** | **Failure: missed MI** |
| ![](results/figures/ig_imi_mislocalised.png) | ![](results/figures/ig_mi_missed.png) |

![False alarm](results/figures/ig_norm_false_alarm.png)
![Grad-CAM STTC](results/figures/gradcam_sttc.png)

**Mixed, and we report it as mixed.**

1. **Lead localisation: right direction, weak concentration.** Detected inferior MIs put more of
   their attribution in II/III/aVF than anterior MIs do (median 0.253 vs
   0.208, p = 3e-12), and anterior MIs put more in V1-V4
   (0.414 vs 0.349, p = 7e-19).
   But for inferior MI the share is barely above the 0.250 expected by chance, and only
   54% of inferior-MI cases exceed it (vs
   92% of anterior MIs in V1-V4). The model spreads its inferior-MI
   evidence across many leads, which is consistent with the ablation: inferior MI is still detected
   reasonably well from Lead II alone or even from Lead I.
2. **Beat phase:** Grad-CAM for MI is enriched in the QRS (1.48x its
   time share), where Q waves live. **For STTC it is not enriched in the ST-T segment**
   (0.86x) but in the QRS (1.64x). Either the
   network uses QRS-correlated features for ST/T labels, or our phase windows (fixed offsets from
   the R peak, ignoring heart rate) misplace the ST segment. We cannot tell which; it is a failure
   of the explanation to confirm the expected mechanism.
3. **Randomisation test:** Grad-CAM passes (Spearman 0.03 between trained
   and random-weight maps). **Integrated gradients largely fails** (Spearman
   0.56): input x gradient maps are dominated by the input itself (Spearman with
   |input| 0.61), which is why every map lights up the QRS spikes. The IG lead
   shares above should therefore be read as *differences between groups*, not as proof of where the
   model looks.

The explaining network reads full 10 s records in one pass (test macro AUROC
0.926, close to the 7-window protocol). Example cases were picked by rule: the "missed MI" is
an anterior MI with left atrial enlargement given p(MI) = 0.007, and the "false alarm" is a
normal ECG given p(MI) = 0.940.

### 3.8 External validation

9554 records; prevalence {'NORM': 2605, 'MI': 7, 'STTC': 5004, 'CD': 2235, 'HYP': 2212}. MI not evaluable (too few cases); macro AUROC over NORM, STTC, CD, HYP.

| Model | PTB-XL test, same 4 classes | Georgia macro AUROC (95% CI) | NORM | STTC | CD | HYP |
|---|---:|---|---:|---:|---:|---:|
| main_12lead | 0.928 | 0.852 (0.848-0.857) | 0.879 | 0.827 | 0.894 | 0.809 |
| resnet_12lead | 0.928 | 0.852 (0.848-0.857) | 0.879 | 0.827 | 0.894 | 0.809 |
| resnet_leadI_dedicated | 0.850 | 0.804 (0.799-0.810) | 0.853 | 0.798 | 0.880 | 0.687 |

![External](results/figures/external_georgia.png)

With nothing re-fitted, the 12-lead model drops from 0.928 on PTB-XL to
0.852 (0.848-0.857) on Georgia over the same four classes. (`main_12lead` and
`resnet_12lead` are the same ensemble.) Conduction disturbances transfer best (0.894); ST/T
changes (0.827) and hypertrophy (0.809) transfer worst,
which is where label definitions differ most between a German SCP-coded and a US SNOMED-coded
database (our mapping counts any T-wave abnormality or prolonged QT as STTC, for example). The
Lead I model drops less (0.850 -> 0.804), but it started lower.
Part of the gap is label mapping, not the model, and we cannot separate the two without
re-labelling. MI could not be tested (7 cases).

## 4. Limitations

* **Not watch data.** PTB-XL is resting, supine, clinical-grade 12-lead recordings. "Lead I"
  here is the hospital machine's Lead I, not a watch's wrist-to-finger signal with motion,
  poor contact and a different sampling chain. Real wearable performance will be lower.
* **One dataset for training, 1989-1996, one country.** The Georgia test shows a drop.
* **Label noise.** PTB-XL labels mix automatic and human statements; STTC is notoriously
  inconsistent. Georgia labels were mapped by us from SNOMED codes.
* **Budget.** 20 epochs, no hyper-parameter search, 16 training runs on a laptop shared with
  other jobs. Several reduced-lead settings have 1 seed instead of 3 (see tables).
* **Rhythm not covered.** Atrial fibrillation, the condition watches are actually cleared for,
  is a rhythm statement outside the five superclasses.
* **Synthetic noise.** Real noise is non-stationary; a replication with the MIT-BIH Noise Stress
  Test recordings is future work.
* **Saliency is approximate.** R-peak detection is heuristic; attribution checks cover MI only.

## Related work

* **PTB-XL dataset.** Wagner P, Strodthoff N, Bousseljot R-D, et al. *PTB-XL, a large publicly
  available electrocardiography dataset.* Scientific Data 7, 154 (2020). PhysioNet v1.0.3 (2022).
* **PTB-XL benchmark.** Strodthoff N, Wagner P, Schaeffter T, Samek W. *Deep Learning for ECG
  Analysis: Benchmarks and Insights from PTB-XL.* IEEE J. Biomed. Health Inform. 25(5):1519-1528
  (2021). Superdiagnostic macro AUROC on fold 10: resnet1d_wang 0.930, xresnet1d101 0.928,
  lstm 0.927, fcn_wang 0.925, inception1d 0.921 (values from the authors' repository README).
  Our protocol (folds, 2.5 s crops, sliding-window test-time aggregation, macro AUROC) follows theirs.
* **Reduced-lead ECG.** Reyna MA, Sadr N, Perez Alday EA, et al. *Will Two Do? Varying Dimensions
  in Electrocardiography: the PhysioNet/Computing in Cardiology Challenge 2021.* CinC 2021. Defines
  the 12/6/4/3/2-lead sets used here and found modest drops from 12 to 2 leads for its 26 classes.
  Our contribution is the same question on PTB-XL superclasses with a single-lead (Lead I) arm and
  a like-for-like comparison of zero-out, dedicated and lead-dropout models with paired CIs.
* **Single-lead / wearable ECG.** Smartwatch ECG (Lead I) is cleared for atrial fibrillation
  detection (e.g. Apple Watch ECG app, FDA De Novo DEN180044, 2018). Attia ZI et al. (*Nat Med*
  2019) detected low ejection fraction from 12-lead ECGs and later explored single-lead versions.
  Hannun AY et al. (*Nat Med* 2019) reached cardiologist-level rhythm classification from a
  single-lead patch monitor. Rhythm problems are visible in any lead; structural and ischaemic
  disease (MI, HYP) are expected to need chest leads, which is what our per-class ablation tests.
* **Explanations for ECG models.** Strodthoff et al. 2021 used layer-wise relevance propagation on
  PTB-XL. Grad-CAM (Selvaraju et al. ICCV 2017), integrated gradients (Sundararajan et al. ICML
  2017). Sanity checks for saliency (Adebayo et al. NeurIPS 2018) motivate our randomisation test.
* **Noise.** The MIT-BIH Noise Stress Test Database (Moody et al. 1984) provides recorded
  baseline wander, muscle and electrode-motion noise. We used synthetic equivalents to avoid an
  extra download; a recorded-noise replication is listed as future work.
* **Calibration and selective prediction.** Guo C et al. *On calibration of modern neural
  networks* (ICML 2017); Geifman Y, El-Yaniv R. *Selective classification for deep neural
  networks* (NeurIPS 2017). Our Level 3 project applied both to chest X-rays.
* **External validation set.** Georgia 12-lead ECG Challenge Database (Emory University), part of
  the PhysioNet/CinC Challenge 2021 training data (Perez Alday EA et al., *Physiol Meas* 2020).


## Reproduce

```bash
bash run_experiments.sh     # downloads, cache, tests, 26 training runs, all analyses
```
