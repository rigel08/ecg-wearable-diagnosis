# Twelve to One: how much of a hospital ECG survives on a smartwatch?

[![tests](https://github.com/rigel08/ecg-wearable-diagnosis/actions/workflows/tests.yml/badge.svg)](https://github.com/rigel08/ecg-wearable-diagnosis/actions/workflows/tests.yml)

**[▶ Try it live](https://rigel08.github.io/portfolio-site/demos/ecg/)**: all three lead settings (12 leads, 2 leads, Lead I) run in your browser, so no ECG is uploaded.

**Can a smartwatch replace a hospital ECG?** For five diagnostic categories on 21,388 PTB-XL ECGs:
a network trained on **Lead I alone**, the lead a smartwatch records, reaches macro AUROC
**0.839** against **0.930** with all 12 leads.
Some diagnoses survive the move to the wrist intact: complete LBBB (0.999), complete RBBB
(0.999) and AV block (0.898 vs 0.898).
Others lose about half of their above-chance skill: **inferior MI falls from 0.940 to 0.756**,
and incomplete RBBB from 0.953 to 0.743. At a validation-chosen threshold, the
Lead I model catches **61% of infarcts**,
against 87% with 12 leads, at similar specificity. And a
hospital model simply handed a watch recording collapses to 0.571.

![Which diagnoses survive the move to a watch](results/figures/watch_conditions.png)

![Demo: the same ECG read with all leads and then with Lead I only, as a smartwatch records it](assets/demo.gif)

> Research project, **not for clinical use**. Every number in this README is generated from
> `results/*.json`. A test fails if one is not.

## Headline numbers (PTB-XL test fold, 2158 ECGs, 95% bootstrap CIs)

| Recording | Model | Macro AUROC | vs 12 leads |
|---|---|---|---|
| **12 leads** (hospital) | resnet1d_wang, 3-seed ensemble | **0.930** (0.923-0.936) | |
| 3 leads (I, II, V2) | trained for those leads | 0.918 (0.910-0.925) | -0.012 |
| 2 leads (I, II), patch-style | trained for those leads | 0.898 (0.889-0.906) | -0.032 |
| **Lead I** (smartwatch) | trained for Lead I | **0.839** (0.828-0.849) | -0.091 |
| Lead I | the 12-lead model, other leads flat | 0.571 (0.558-0.584) | -0.359 |

Published benchmark for the same task and split (Strodthoff et al. 2021, resnet1d_wang): 0.930.
Our 12-lead ensemble **matches it**: 0.930, with the published value inside the 95% CI. Single
networks average 0.928 (3 seeds), and the convolution-transformer
ensemble reaches 0.930, so it is not "stronger" on this task.

![Lead ablation](results/figures/lead_ablation.png)

## What this means for wearables

* **A watch can screen for some things, not replace the 12-lead.** Timing and QRS-width problems
  (complete bundle-branch blocks, AV block) are visible in any lead and survive. Diagnoses that depend on
  *where* in the heart the problem is (inferior MI, fascicular blocks, incomplete RBBB) need the
  leads that face that region.
* **Which single lead matters.** Lead II alone recovers inferior MI (0.867 vs
  0.756 for Lead I) because it faces the inferior wall, and fascicular block
  (0.952 vs 0.821), an axis finding that Lead I alone cannot pin down. Two leads (I + II) keep most of the
  12-lead skill (macro 0.898), and adding V2 (3 leads) brings anterior MI back
  (0.931 for MI overall).
* **Never reuse the hospital model on wearable data.** With the missing leads flat, the 12-lead
  model drops to 0.571. A model trained for the device's leads is required. One
  model trained with lead dropout serves all settings at a small cost (Lead I
  0.824 vs 0.839 dedicated).
* **A normal watch result is not reassurance.** About 39% of
  infarcts are missed from Lead I at a threshold that keeps
  82% specificity.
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
| Calibration (ECE, 5 outputs pooled) | 0.013 before, 0.010 after temperature scaling (T = 1.077) |
| Refer the 10% least-confident ECGs | macro AUROC 0.935 on the kept ECGs vs 0.804 on the referred ones |
| Sex | male minus female macro AUROC +0.020 (+0.006 to +0.033) |
| Age | 0-39: 0.940, 40-59: 0.926, 60-79: 0.922, 80+: 0.886 |
| Muscle noise at 6 dB / 0 dB SNR | 0.916 / 0.877 (clean 0.930) |
| Baseline wander at 0 dB | 0.908 |
| One electrode off (worst single lead) | V5: 0.909 (-0.021) |
| Left/right arm electrodes swapped | 0.724: **not detected** by the model |
| Explanations: inferior-MI attribution in II/III/aVF | median share 0.253 for inferior vs 0.208 for anterior MI (chance 0.250): right direction, weak. Integrated gradients largely **fails** a randomisation sanity check; Grad-CAM passes |
| Another country (Georgia, USA; 4 classes; no re-fitting) | 0.852 (0.848-0.857) vs 0.928 on PTB-XL |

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
16, which cover every lead setting (3 seeds for 12 leads, 2 leads and Lead I; 1 seed for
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
