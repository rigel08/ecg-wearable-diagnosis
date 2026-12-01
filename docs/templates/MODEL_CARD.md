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
| Calibration | One temperature fitted on fold 9 (T = {{f3(cf['temperature'])}} for the main 12-lead ensemble) |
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
1989-1996. {{s['records_with_superclass']}} records have at least one diagnostic superclass.
Official patient-wise folds: {{s['n_train']}} train / {{s['n_val']}} validation / {{s['n_test']}} test records;
0 patients shared between splits (checked by `tests/test_data.py`).

External: Georgia 12-lead ECG database (PhysioNet/CinC 2021), {{g['n_records']}} records after
mapping SNOMED codes to superclasses, never used for any choice.

## Performance (PTB-XL test fold 10, n = {{s['n_test']}}; 95% bootstrap CIs)

| Setting | Macro AUROC | Change vs 12 leads |
|---|---|---|
| 12 leads, main model ({{m['main_arch']}}, {{len(m['main']['members'])}}-seed ensemble) | {{f3(m['main']['test']['macro'])}} ({{ci(m['main']['test']['macro_ci'])}}) | |
| 2 leads I + II (dedicated) | {{f3(a['configs']['2']['dedicated']['macro'])}} ({{ci(a['configs']['2']['dedicated']['macro_ci'])}}) | {{dci(a['configs']['2']['dedicated']['delta_vs_12'])}} |
| Lead I only (dedicated) | {{f3(a['configs']['1-leadI']['dedicated']['macro'])}} ({{ci(a['configs']['1-leadI']['dedicated']['macro_ci'])}}) | {{dci(a['configs']['1-leadI']['dedicated']['delta_vs_12'])}} |
| 12-lead model given Lead I only (zeroed leads) | {{f3(a['configs']['1-leadI']['zero_out']['macro'])}} ({{ci(a['configs']['1-leadI']['zero_out']['macro_ci'])}}) | {{dci(a['configs']['1-leadI']['zero_out']['delta_vs_12'])}} |

Published reference (Strodthoff et al. 2021): resnet1d_wang 0.930 on the same task and split.

Per class, main model:

{{table('Main model per class')}}

Calibration: ECE {{f3(cf['calibration_test']['before']['ece'])}} before and {{f3(cf['calibration_test']['after_temperature']['ece'])}} after
temperature scaling; Brier {{f3(cf['calibration_test']['before']['brier'])}} / {{f3(cf['calibration_test']['after_temperature']['brier'])}}.

Subgroups: male minus female macro AUROC {{dci(cf['fairness']['gap_male_minus_female'])}}. By age band:
{{', '.join(f"{k.split('=')[1]}: {f3(v['macro'])}" for k, v in cf['fairness'].items() if k.startswith('age='))}}.

External (Georgia, 4 classes, no re-fitting): macro AUROC {{f3(g['main_12lead']['macro'])}} ({{ci(g['main_12lead']['macro_ci'])}})
vs {{f3(g['main_12lead']['ptbxl_test_same4_macro'])}} on PTB-XL for the same classes.

## Known failure modes

* **Hospital model on wearable input:** handing the 12-lead model a recording with missing leads
  collapses performance (table above). Use the dedicated or lead-dropout model.
* **Arm-lead reversal (largest failure found):** macro AUROC {{f3(rb['main']['arm_lead_reversal']['macro'])}} vs {{f3(rb['main']['clean']['macro'])}} clean
  ({{dci(rb['main']['arm_lead_reversal']['delta_vs_clean'])}}). The model does not detect the reversal.
* **Noise:** at 0 dB SNR, macro AUROC falls to {{f3(rb['main']['baseline_wander@0dB']['macro'])}} (baseline wander),
  {{f3(rb['main']['emg@0dB']['macro'])}} (muscle) and {{f3(rb['main']['powerline@0dB']['macro'])}} (50 Hz).
* **Hypertrophy** is the weakest class even with 12 leads (AUROC {{f3(m['main']['test']['per_class']['HYP']['auc'])}}); with Lead I its AUPRC is
  only {{f3(a['configs']['1-leadI']['dedicated']['auprc']['per_class']['HYP']['auprc'])}} at 12% prevalence, so many Lead I HYP alerts would be false.
* **Label noise:** PTB-XL labels are partly automatic; STTC is the least consistent class.
* **Explanations are not proof:** see REPORT.md for how often attributions land in the expected leads.

## Ethical considerations

A watch-based "you may have had a heart attack" alert with the sensitivity shown here would miss
many infarcts and alarm many healthy people. False reassurance is the larger risk: a normal
Lead I result must not be read as "no heart disease".
