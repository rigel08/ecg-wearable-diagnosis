# Twelve to One: how much of a hospital ECG survives on a smartwatch?

**Can a smartwatch replace a hospital ECG?** For five diagnostic categories on 21,388 PTB-XL ECGs:
a network trained on **Lead I alone**, the lead a smartwatch records, reaches macro AUROC
**{{f3(a['configs']['1-leadI']['dedicated']['macro'])}}** against **{{f3(m['main']['test']['macro'])}}** with all 12 leads.
Some diagnoses survive the move to the wrist intact: complete LBBB ({{f3(cond('CLBBB')['auc_1-leadI'])}}), complete RBBB
({{f3(cond('CRBBB')['auc_1-leadI'])}}) and AV block ({{f3(cond('_AVB')['auc_1-leadI'])}} vs {{f3(cond('_AVB')['auc_12'])}}).
Others lose about half of their above-chance skill: **inferior MI falls from {{f3(cond('IMI')['auc_12'])}} to {{f3(cond('IMI')['auc_1-leadI'])}}**,
and incomplete RBBB from {{f3(cond('IRBBB')['auc_12'])}} to {{f3(cond('IRBBB')['auc_1-leadI'])}}. At a validation-chosen threshold, the
Lead I model catches **{{pct(a['configs']['1-leadI']['dedicated']['operating_points_test']['MI']['sensitivity'])}} of infarcts**,
against {{pct(a['configs']['12']['dedicated']['operating_points_test']['MI']['sensitivity'])}} with 12 leads, at similar specificity. And a
hospital model simply handed a watch recording collapses to {{f3(a['configs']['1-leadI']['zero_out']['macro'])}}.

![Which diagnoses survive the move to a watch](results/figures/watch_conditions.png)

> Research project, **not for clinical use**. Every number in this README is generated from
> `results/*.json`. A test fails if one is not.

## Headline numbers (PTB-XL test fold, {{s['n_test']}} ECGs, 95% bootstrap CIs)

| Recording | Model | Macro AUROC | vs 12 leads |
|---|---|---|---|
| **12 leads** (hospital) | {{m['main_arch']}}, {{len(m['main']['members'])}}-seed ensemble | **{{f3(m['main']['test']['macro'])}}** ({{ci(m['main']['test']['macro_ci'])}}) | |
| 3 leads (I, II, V2) | trained for those leads | {{f3(a['configs']['3']['dedicated']['macro'])}} ({{ci(a['configs']['3']['dedicated']['macro_ci'])}}) | {{d3(a['configs']['3']['dedicated']['delta_vs_12']['delta'])}} |
| 2 leads (I, II), patch-style | trained for those leads | {{f3(a['configs']['2']['dedicated']['macro'])}} ({{ci(a['configs']['2']['dedicated']['macro_ci'])}}) | {{d3(a['configs']['2']['dedicated']['delta_vs_12']['delta'])}} |
| **Lead I** (smartwatch) | trained for Lead I | **{{f3(a['configs']['1-leadI']['dedicated']['macro'])}}** ({{ci(a['configs']['1-leadI']['dedicated']['macro_ci'])}}) | {{d3(a['configs']['1-leadI']['dedicated']['delta_vs_12']['delta'])}} |
| Lead I | the 12-lead model, other leads flat | {{f3(a['configs']['1-leadI']['zero_out']['macro'])}} ({{ci(a['configs']['1-leadI']['zero_out']['macro_ci'])}}) | {{d3(a['configs']['1-leadI']['zero_out']['delta_vs_12']['delta'])}} |

Published benchmark for the same task and split (Strodthoff et al. 2021, resnet1d_wang): 0.930.
Our 12-lead ensemble **matches it**: {{f3(m['main']['test']['macro'])}}, with the published value inside the 95% CI. Single
networks average {{f3(m['architectures']['resnet1d_wang']['test_macro_auc_mean'])}} (3 seeds), and the convolution-transformer
ensemble reaches {{f3(m['architectures']['conv_transformer']['seed_ensemble']['macro'])}}, so it is not "stronger" on this task.

![Lead ablation](results/figures/lead_ablation.png)

## What this means for wearables

* **A watch can screen for some things, not replace the 12-lead.** Timing and QRS-width problems
  (complete bundle-branch blocks, AV block) are visible in any lead and survive. Diagnoses that depend on
  *where* in the heart the problem is (inferior MI, fascicular blocks, incomplete RBBB) need the
  leads that face that region.
* **Which single lead matters.** Lead II alone recovers inferior MI ({{f3(cond('IMI')['auc_1-leadII'])}} vs
  {{f3(cond('IMI')['auc_1-leadI'])}} for Lead I) because it faces the inferior wall, and fascicular block
  ({{f3(cond('LAFB/LPFB')['auc_1-leadII'])}} vs {{f3(cond('LAFB/LPFB')['auc_1-leadI'])}}), an axis finding that Lead I alone cannot pin down. Two leads (I + II) keep most of the
  12-lead skill (macro {{f3(a['configs']['2']['dedicated']['macro'])}}), and adding V2 (3 leads) brings anterior MI back
  ({{f3(a['configs']['3']['dedicated']['per_class']['MI']['auc'])}} for MI overall).
* **Never reuse the hospital model on wearable data.** With the missing leads flat, the 12-lead
  model drops to {{f3(a['configs']['1-leadI']['zero_out']['macro'])}}. A model trained for the device's leads is required. One
  model trained with lead dropout serves all settings at a small cost (Lead I
  {{f3(a['configs']['1-leadI']['lead_dropout']['macro'])}} vs {{f3(a['configs']['1-leadI']['dedicated']['macro'])}} dedicated).
* **A normal watch result is not reassurance.** About {{pct(1 - a['configs']['1-leadI']['dedicated']['operating_points_test']['MI']['sensitivity'])}} of
  infarcts are missed from Lead I at a threshold that keeps
  {{pct(a['configs']['1-leadI']['dedicated']['operating_points_test']['MI']['specificity'])}} specificity.
* **Honest caveats.** PTB-XL is resting, supine, clinical-grade signal from German hospitals
  (1989-1996). "Lead I" here is the hospital machine's Lead I, not a watch's wrist-to-finger
  recording with motion artefacts, poor skin contact and different filtering. Real wearable numbers
  will be lower. Atrial fibrillation, the condition watches are cleared for, is a rhythm label
  outside these five classes and was not tested.

## Demo

![Demo](results/figures/demo.png)

```bash
cd space && pip install -r requirements.txt && python app.py
```

Pick a PTB-XL test ECG or upload a WFDB record (`.hea` + `.dat`/`.mat`). Switch between
**12 leads / 2 leads / Lead I** to watch the same recording read as a hospital, a patch or a watch
would read it. Shows temperature-scaled probabilities and an integrated-gradients overlay.
Ready for Hugging Face Spaces (not deployed).

## Safety and failure modes

| Check | Result |
|---|---|
| Calibration (ECE, 5 outputs pooled) | {{f3(cf['calibration_test']['before']['ece'])}} before, {{f3(cf['calibration_test']['after_temperature']['ece'])}} after temperature scaling (T = {{f3(cf['temperature'])}}) |
| Refer the 10% least-confident ECGs | macro AUROC {{f3(cf['selective_prediction']['kept']['macro'])}} on the kept ECGs vs {{f3(cf['selective_prediction']['referred']['macro'])}} on the referred ones |
| Sex | male minus female macro AUROC {{dci(cf['fairness']['gap_male_minus_female'])}} |
| Age | {{', '.join(f"{k.split('=')[1]}: {f3(v['macro'])}" for k, v in cf['fairness'].items() if k.startswith('age='))}} |
| Muscle noise at 6 dB / 0 dB SNR | {{f3(rb['main']['emg@6dB']['macro'])}} / {{f3(rb['main']['emg@0dB']['macro'])}} (clean {{f3(rb['main']['clean']['macro'])}}) |
| Baseline wander at 0 dB | {{f3(rb['main']['baseline_wander@0dB']['macro'])}} |
| One electrode off (worst single lead) | {{(lambda k: f"{k.split(':')[1]}: {f3(rb['main'][k]['macro'])} ({d3(rb['main'][k]['delta_vs_clean']['delta'])})")(min([k for k in rb['main'] if k.startswith('disconnect:') and k.split(':')[1] in C.LEADS], key=lambda k: rb['main'][k]['macro']))}} |
| Left/right arm electrodes swapped | {{f3(rb['main']['arm_lead_reversal']['macro'])}}: **not detected** by the model |
| Explanations: inferior-MI attribution in II/III/aVF | median share {{f3(ex['lead_localisation']['inferior_share_median_IMI'])}} for inferior vs {{f3(ex['lead_localisation']['inferior_share_median_AMI'])}} for anterior MI (chance 0.250): right direction, weak. Integrated gradients largely **fails** a randomisation sanity check; Grad-CAM passes |
| Another country (Georgia, USA; 4 classes; no re-fitting) | {{f3(g['main_12lead']['macro'])}} ({{ci(g['main_12lead']['macro_ci'])}}) vs {{f3(g['main_12lead']['ptbxl_test_same4_macro'])}} on PTB-XL |

Full write-up with methods, every table and limitations: [REPORT.md](REPORT.md).
Model card: [MODEL_CARD.md](MODEL_CARD.md). Choices and why: [DECISIONS.md](DECISIONS.md).

## Data

* **PTB-XL v1.0.3** (Wagner et al. 2020, PhysioNet, CC BY 4.0): 100 Hz records, five diagnostic
  superclasses (NORM, MI, STTC, CD, HYP), official patient-wise folds (1-8 train, 9 val, 10 test).
  0 patients are shared between splits; a test checks it.
* **Georgia 12-lead** (PhysioNet/CinC Challenge 2021) for external validation only.

Neither dataset is redistributed here. The download scripts fetch them from PhysioNet (no login).

## Reproduce

```bash
uv venv .venv -p 3.11 && uv pip install -p .venv -r requirements-lock.txt
bash run_experiments.sh          # downloads (~1.8 GB), cache, tests, training queue, all analyses
.venv/bin/python -m pytest -q    # 32 tests
```

Measured on an Apple M2 with 8 GB RAM (MPS), shared with other jobs. A training run takes 5-30 minutes.
The queue in `scripts/train_all.sh` has 26 runs; the results here come from the first
{{len(list((C.RESULTS/'runs').glob('*.json')))}}, which cover every lead setting (3 seeds for 12 leads, 2 leads and Lead I; 1 seed for
6 limb, 3 leads, Lead II and the lead-dropout model). Time ran out for the rest.

## Repository layout

```
src/            config, data, models, train, evaluate, ablation, calib_fair, robustness, explain, external, noise, metrics, viz
scripts/        downloads, training queue, analysis runner, tables, demo assets, docs rendering, speed test
tests/          unit tests, data-integrity tests (patient leakage), results-consistency tests
results/        JSON results, TABLES.md, figures/, runs/ (per-run histories)
notebooks/      walkthrough.ipynb (executed; reads results, no training)
space/          Gradio demo (Hugging Face Spaces-ready)
```

## Citation of data and benchmark

Wagner P. et al. *PTB-XL, a large publicly available electrocardiography dataset.* Sci Data 7, 154 (2020).
Strodthoff N. et al. *Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL.* IEEE JBHI 25(5), 2021.
Reyna M. A. et al. *Will Two Do? Varying Dimensions in Electrocardiography.* CinC 2021.
Goldberger A. et al. *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation 101(23), 2000.
