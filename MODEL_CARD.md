# Model card: Twelve to One ECG classifiers

> **Not for clinical use.** Research and portfolio project. Not a medical device, not validated
> prospectively, not cleared by any regulator.

## Model details

| | |
|---|---|
| Models | `resnet1d_wang` (0.44 M parameters) and `conv_transformer` (0.67 M), 1D networks re-implemented after the PTB-XL benchmark. One family per lead setting: 12 leads, 6 limb, 3 (I, II, V2), 2 (I, II), Lead I, Lead II |
| Input | 10 s ECG at 100 Hz in millivolts, standardised per lead with training-fold statistics; read as 7 overlapping 2.5 s windows whose logits are averaged |
| Output | 5 independent probabilities: NORM, MI, STTC, CD, HYP (multi-label) |
| Training | PTB-XL folds 1-8, AdamW, one-cycle LR 1e-3, 20 epochs, BCE loss, best epoch by validation macro AUROC; 3 seeds per setting where time allowed |
| Calibration | One temperature fitted on fold 9 (T = 1.077 for the main 12-lead ensemble) |
| Thresholds | Per class, Youden's J on fold 9 |
| Code | `src/models.py`, `src/train.py`; demo in `space/` |

## Intended use

* Research on how much ECG diagnosis depends on lead count: hospital 12-lead vs wearable Lead I.
* Teaching: a complete, reproducible example of evaluating a medical time-series model.

**Out of scope:** diagnosing or triaging real patients; real smartwatch signals (never seen in
training); children (PTB-XL is mostly adults); rhythm diagnoses such as atrial fibrillation (not
one of the five outputs); pacemaker ECGs.

## Data

PTB-XL v1.0.3 (Wagner et al. 2020, CC BY 4.0): 21,799 ECGs from 18,869 patients, Germany,
1989-1996. 21388 records have at least one diagnostic superclass.
Official patient-wise folds: 17084 train / 2146 validation / 2158 test records;
0 patients shared between splits (checked by `tests/test_data.py`).

External: Georgia 12-lead ECG database (PhysioNet/CinC 2021), 9554 records after
mapping SNOMED codes to superclasses, never used for any choice.

## Performance (PTB-XL test fold 10, n = 2158; 95% bootstrap CIs)

| Setting | Macro AUROC | Change vs 12 leads |
|---|---|---|
| 12 leads, main model (resnet1d_wang, 3-seed ensemble) | 0.930 (0.923-0.936) | |
| 2 leads I + II (dedicated) | 0.898 (0.889-0.906) | -0.032 (-0.039 to -0.026) |
| Lead I only (dedicated) | 0.839 (0.828-0.849) | -0.091 (-0.100 to -0.082) |
| 12-lead model given Lead I only (zeroed leads) | 0.571 (0.558-0.584) | -0.359 (-0.372 to -0.345) |

Published reference (Strodthoff et al. 2021): resnet1d_wang 0.930 on the same task and split.

Per class, main model:

| Class | AUROC (95% CI) | Threshold (val) | Sensitivity (95% CI) | Specificity (95% CI) |
|---|---|---:|---|---|
| NORM | 0.952 (0.943-0.960) | 0.406 | 0.938 (0.923-0.953) | 0.814 (0.791-0.836) |
| MI | 0.937 (0.927-0.948) | 0.176 | 0.875 (0.847-0.900) | 0.848 (0.829-0.865) |
| STTC | 0.938 (0.927-0.949) | 0.214 | 0.887 (0.859-0.913) | 0.855 (0.839-0.872) |
| CD | 0.922 (0.906-0.936) | 0.168 | 0.839 (0.805-0.869) | 0.868 (0.853-0.885) |
| HYP | 0.900 (0.878-0.920) | 0.092 | 0.805 (0.756-0.852) | 0.838 (0.821-0.854) |
| **macro** | **0.930** (0.923-0.936) | | | |

Calibration: ECE 0.013 before and 0.010 after
temperature scaling; Brier 0.079 / 0.079.

Subgroups: male minus female macro AUROC +0.020 (+0.006 to +0.033). By age band:
0-39: 0.940, 40-59: 0.926, 60-79: 0.922, 80+: 0.886.

External (Georgia, 4 classes, no re-fitting): macro AUROC 0.852 (0.848-0.857)
vs 0.928 on PTB-XL for the same classes.

## Known failure modes

* **Hospital model on wearable input:** handing the 12-lead model a recording with missing leads
  collapses performance (table above). Use the dedicated or lead-dropout model.
* **Arm-lead reversal (largest failure found):** macro AUROC 0.724 vs 0.930 clean
  (-0.206 (-0.218 to -0.194)). The model does not detect the reversal.
* **Noise:** at 0 dB SNR, macro AUROC falls to 0.908 (baseline wander),
  0.877 (muscle) and 0.917 (50 Hz).
* **Hypertrophy** is the weakest class even with 12 leads (AUROC 0.900); with Lead I its AUPRC is
  only 0.481 at 12% prevalence, so many Lead I HYP alerts would be false.
* **Label noise:** PTB-XL labels are partly automatic; STTC is the least consistent class.
* **Explanations are not proof:** see REPORT.md for how often attributions land in the expected leads.

## Ethical considerations

A watch-based "you may have had a heart attack" alert with the sensitivity shown here would miss
many infarcts and alarm many healthy people. False reassurance is the larger risk: a normal
Lead I result must not be read as "no heart disease".
