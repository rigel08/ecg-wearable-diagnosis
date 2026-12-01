# Twelve to One: how much of a hospital ECG survives on a smartwatch?

*A reproducible study of 12-lead and reduced-lead ECG diagnosis on PTB-XL, with robustness,
calibration, fairness, explainability and external validation.*

> Not for clinical use. All numbers below are generated from `results/*.json` by
> `scripts/fill_docs.py`; a test (`tests/test_results.py`) fails if a 3-decimal number in this file
> is not in the saved results.

## Abstract

We trained 1D convolutional and convolution-transformer networks on PTB-XL (21,388 labelled 10 s
ECGs, official patient-wise folds) to detect five diagnostic superclasses. The main 12-lead model
({{m['main_arch']}}, {{len(m['main']['members'])}}-seed ensemble) reaches macro AUROC
{{f3(m['main']['test']['macro'])}} (95% CI {{ci(m['main']['test']['macro_ci'])}}) on the test fold, in line with the published
benchmark (0.930). Training a dedicated model on the smartwatch lead (Lead I) gives
{{f3(a['configs']['1-leadI']['dedicated']['macro'])}} ({{ci(a['configs']['1-leadI']['dedicated']['macro_ci'])}}), a paired change of
{{dci(a['configs']['1-leadI']['dedicated']['delta_vs_12'])}}; two limb leads give {{f3(a['configs']['2']['dedicated']['macro'])}}. Simply
handing the 12-lead model a Lead I recording is far worse ({{f3(a['configs']['1-leadI']['zero_out']['macro'])}}). At the level of
individual conditions, complete bundle-branch blocks and AV block keep all of their discrimination with Lead I alone, while
inferior MI ({{f3(cond('IMI')['auc_12'])}} -> {{f3(cond('IMI')['auc_1-leadI'])}}) and incomplete RBBB
({{f3(cond('IRBBB')['auc_12'])}} -> {{f3(cond('IRBBB')['auc_1-leadI'])}}) lose about half of theirs. Lead II alone recovers
inferior MI ({{f3(cond('IMI')['auc_1-leadII'])}}). The model is well calibrated (ECE
{{f3(cf['calibration_test']['before']['ece'])}}), robust to moderate noise, fragile to arm-lead reversal, and transfers to a US dataset
with a drop (Georgia macro AUROC {{f3(g['main_12lead']['macro'])}} over four classes).

## 1. Data

{{table('Data')}}

* PTB-XL v1.0.3, 100 Hz records only. Labels: diagnostic SCP statements mapped to 5 superclasses
  with `scp_statements.csv`, every diagnostic statement counted regardless of its likelihood
  value (benchmark convention). Records with no diagnostic statement were dropped.
* Splits: official `strat_fold` (1-8 / 9 / 10). Patient overlap between splits: 0 (tested).
* External: Georgia 12-lead (Emory, PhysioNet/CinC 2021). 500 Hz -> 100 Hz polyphase resampling,
  first 10 s. SNOMED-CT codes mapped by hand to superclasses (`src/external.py`), "sinus rhythm
  only" taken as NORM. {{g['n_records']}} records kept; MI has 7 cases and is not evaluated.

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
robustness and subgroup conditions), seed {{C.BOOT_SEED}}. Thresholds: Youden's J per class on validation.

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

{{table('Core results (PTB-XL fold 10, macro AUROC)')}}

**Do we match the benchmark?** Yes. The {{m['main_arch']}} seed ensemble scores {{f3(m['main']['test']['macro'])}}
({{ci(m['main']['test']['macro_ci'])}}), and the published 0.930 lies inside the interval. Individual seeds score
{{f3(m['architectures']['resnet1d_wang']['test_macro_auc_mean'])}} on average (SD {{f3(m['architectures']['resnet1d_wang']['test_macro_auc_sd'])}}), slightly below,
as expected from a single 20-epoch schedule without tuning. The convolution-transformer was not better
(ensemble {{f3(m['architectures']['conv_transformer']['seed_ensemble']['macro'])}}; mean validation
{{f3(m['val_macro_auc_by_arch']['conv_transformer'])}} vs {{f3(m['val_macro_auc_by_arch']['resnet1d_wang'])}}), so {{m['main_arch']}} stayed the
main model under the pre-declared rule. Pooling all six networks gives {{f3(m['all_arch_ensemble']['macro'])}}.
Hypertrophy is the hardest class ({{f3(m['main']['test']['per_class']['HYP']['auc'])}}), consistent with the benchmark paper.

{{table('Main model per class')}}

![ROC](results/figures/roc_main.png)

### 3.2 Lead ablation

{{table('Lead ablation (resnet1d_wang, macro AUROC, 95% CI; paired change vs 12 leads)')}}

![Lead ablation](results/figures/lead_ablation.png)

{{table('Per superclass, dedicated models (AUROC)')}}

{{table('Per superclass, dedicated models (AUPRC; prevalence in brackets)')}}

Four observations.

1. **Dedicated models degrade gracefully; reused hospital models collapse.** With Lead I, a model
   trained for Lead I keeps {{f3(a['configs']['1-leadI']['dedicated']['macro'])}}, but the 12-lead ensemble with the other 11 leads
   flat falls to {{f3(a['configs']['1-leadI']['zero_out']['macro'])}}. Flat chest leads are far outside its training distribution.
2. **Physics check passed.** The 6 limb leads are linear combinations of I and II, and the two
   dedicated models agree: {{f3(a['configs']['6-limb']['dedicated']['macro'])}} (6 limb) vs {{f3(a['configs']['2']['dedicated']['macro'])}}
   (I + II). The re-mixing adds nothing.
3. **One chest lead is worth a lot.** Adding V2 to I and II (3 leads) recovers most of the gap:
   {{f3(a['configs']['3']['dedicated']['macro'])}}, change {{dci(a['configs']['3']['dedicated']['delta_vs_12'])}}, mostly through MI
   ({{f3(a['configs']['3']['dedicated']['per_class']['MI']['auc'])}} vs {{f3(a['configs']['2']['dedicated']['per_class']['MI']['auc'])}} without V2).
4. **One model for every device is nearly free.** The lead-dropout model loses
   {{f3(a['configs']['12']['dedicated']['macro'] - a['configs']['12']['lead_dropout']['macro'])}} at 12 leads and stays within about 0.015 of the
   dedicated models elsewhere (Lead I {{f3(a['configs']['1-leadI']['lead_dropout']['macro'])}}). It was trained on the same lead sets
   it is tested on, so this is not evidence for arbitrary missing-lead patterns.

**At an operating point**, the Lead I model detects MI with sensitivity
{{f3(a['configs']['1-leadI']['dedicated']['operating_points_test']['MI']['sensitivity'])}} and specificity
{{f3(a['configs']['1-leadI']['dedicated']['operating_points_test']['MI']['specificity'])}}, against
{{f3(a['configs']['12']['dedicated']['operating_points_test']['MI']['sensitivity'])}} / {{f3(a['configs']['12']['dedicated']['operating_points_test']['MI']['specificity'])}} with 12 leads
(thresholds from validation). Seeds: 12-lead, 2-lead and Lead I settings are 3-seed ensembles; 6 limb, 3 leads,
Lead II and the lead-dropout model are single seeds because time ran out.

### 3.3 Which conditions survive on a watch?

{{table('Which conditions survive on a watch? (dedicated models; parent-superclass output; sorted by Lead I change)')}}

![Conditions](results/figures/watch_conditions.png)

Before the run (LEARN notes, section 4.2) we predicted big Lead I drops for anterior MI and LVH,
a moderate drop for inferior MI, and small drops for bundle-branch blocks and AV block.

* **Confirmed:** complete LBBB, complete RBBB and AV block lose nothing (all within 0.002 of 12 leads,
  or above). A wide QRS and a long PR interval are visible in any lead.
* **Partly wrong: inferior MI dropped more than anterior MI** ({{d3(cond('IMI')['delta_1-leadI'])}} vs
  {{d3(cond('AMI')['delta_1-leadI'])}}). Lead I is the one limb lead that does *not* face the inferior wall. Lead II,
  which does, recovers inferior MI to {{f3(cond('IMI')['auc_1-leadII'])}} and is worse than Lead I for anterior MI
  ({{f3(cond('AMI')['auc_1-leadII'])}}). Anterior MI kept more than expected, probably through Q waves and R-wave loss
  that also project onto Lead I.
* **Axis needs two leads.** Fascicular blocks are axis deviations, defined by comparing leads I and
  aVF. Lead I alone: {{f3(cond('LAFB/LPFB')['auc_1-leadI'])}}; I + II: {{f3(cond('LAFB/LPFB')['auc_2'])}}.
* **Incomplete RBBB is the biggest loss** ({{f3(cond('IRBBB')['auc_12'])}} -> {{f3(cond('IRBBB')['auc_1-leadI'])}}): its
  signature (rSR' in V1) lives in a chest lead. Even 2 limb leads only reach {{f3(cond('IRBBB')['auc_2'])}}.
* **LVH** keeps {{pct(cond('LVH')['retained_1-leadI'])}} of its skill ({{f3(cond('LVH')['auc_1-leadI'])}}), more than voltage criteria suggest,
  but its AUPRC with Lead I is low (HYP superclass {{f3(a['configs']['1-leadI']['dedicated']['auprc']['per_class']['HYP']['auprc'])}} at 12% prevalence).

Caveats: subclass AUROCs on 20-60 positives have wide intervals; lateral MI (n = 20) and left
atrial enlargement are inconclusive.

### 3.4 Calibration and selective prediction

{{table('Calibration (main model, test)')}}

{{table('Selective prediction (refer least-confident 10%, cutoff from validation)')}}

### 3.5 Subgroups

{{table('Subgroups (main model, test)')}}

![Calibration, referral, subgroups](results/figures/calibration_selective_fairness.png)

* **Sex:** the model is better for men than women: {{dci(cf['fairness']['gap_male_minus_female'])}}, an interval that
  excludes zero. The gap is largest for MI ({{f3(cf['fairness']['sex=male']['per_class']['MI']['auc'])}} vs
  {{f3(cf['fairness']['sex=female']['per_class']['MI']['auc'])}}) and STTC. This matches clinical knowledge that ECG criteria
  for ischaemia are less reliable in women, but it could also reflect label mix; we did not adjust.
* **Age:** performance falls in the oldest band (80+: {{f3(cf['fairness']['age=80+']['macro'])}}, HYP
  {{f3(cf['fairness']['age=80+']['per_class']['HYP']['auc'])}}), where co-existing findings are common. Ages over 89 are coded as 300
  in PTB-XL and were put in this band.
* **Referral:** the 10% least-confident ECGs are much harder (macro AUROC
  {{f3(cf['selective_prediction']['referred']['macro'])}}), and removing them lifts the rest to {{f3(cf['selective_prediction']['kept']['macro'])}}.
  The gain on kept cases is small because 90% of the work stays with the model.

### 3.6 Robustness

{{table('Robustness (macro AUROC; change vs clean with paired 95% CI)')}}

![Robustness](results/figures/robustness.png)

* **Noise:** the model shrugs off realistic noise down to about 6 dB SNR (largest drop at 6 dB:
  muscle noise, {{d3(rb['main']['emg@6dB']['delta_vs_clean']['delta'])}}). At 0 dB, where noise is as strong as the heart signal, muscle
  noise hurts most ({{f3(rb['main']['emg@0dB']['macro'])}}), then baseline wander ({{f3(rb['main']['baseline_wander@0dB']['macro'])}}) and
  powerline ({{f3(rb['main']['powerline@0dB']['macro'])}}). Training on random 2.5 s crops and standardising per lead probably helps.
* **One electrode off** costs at most {{f3(-min(rb['main'][f'disconnect:{l}']['delta_vs_clean']['delta'] for l in C.LEADS))}} (worst: V5), so the
  12 leads are redundant enough for single failures. Several leads off adds up: 6 random leads
  {{f3(rb['main']['disconnect:random6']['macro'])}}, all chest leads {{f3(rb['main']['disconnect:all_precordial']['macro'])}}.
* **Arm-lead reversal is the biggest failure:** {{f3(rb['main']['arm_lead_reversal']['macro'])}}
  ({{dci(rb['main']['arm_lead_reversal']['delta_vs_clean'])}}), worse than any noise we tried, and the model gives no warning. It is a
  common, cheap-to-detect error, so a reversal detector should sit in front of any deployed model.
* **The lead-dropout model is a trade, not a free lunch.** With all chest leads off it keeps
  {{f3(rb['lead_dropout']['disconnect:all_precordial']['macro'])}} (vs {{f3(rb['main']['disconnect:all_precordial']['macro'])}} for the main model),
  because that is a setting it trained on. But it leans harder on leads I and II: losing either costs it
  {{f3(-rb['lead_dropout']['disconnect:I']['delta_vs_clean']['delta'])}}, and it is even worse under arm reversal
  ({{f3(rb['lead_dropout']['arm_lead_reversal']['macro'])}}).

### 3.7 Explanations and their sanity checks

{{table('Explainability sanity checks')}}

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
   their attribution in II/III/aVF than anterior MIs do (median {{f3(ex['lead_localisation']['inferior_share_median_IMI'])}} vs
   {{f3(ex['lead_localisation']['inferior_share_median_AMI'])}}, p = {{'%.0e' % ex['lead_localisation']['inferior_mannwhitney_p']}}), and anterior MIs put more in V1-V4
   ({{f3(ex['lead_localisation']['anterior_share_median_AMI'])}} vs {{f3(ex['lead_localisation']['anterior_share_median_IMI'])}}, p = {{'%.0e' % ex['lead_localisation']['anterior_mannwhitney_p']}}).
   But for inferior MI the share is barely above the 0.250 expected by chance, and only
   {{pct(ex['lead_localisation']['IMI_cases_inferior_above_chance'])}} of inferior-MI cases exceed it (vs
   {{pct(ex['lead_localisation']['AMI_cases_anterior_above_chance'])}} of anterior MIs in V1-V4). The model spreads its inferior-MI
   evidence across many leads, which is consistent with the ablation: inferior MI is still detected
   reasonably well from Lead II alone or even from Lead I.
2. **Beat phase:** Grad-CAM for MI is enriched in the QRS ({{f2(ex['beat_phase_enrichment_gradcam']['MI']['QRS']['median_enrichment'])}}x its
   time share), where Q waves live. **For STTC it is not enriched in the ST-T segment**
   ({{f2(ex['beat_phase_enrichment_gradcam']['STTC']['ST-T']['median_enrichment'])}}x) but in the QRS ({{f2(ex['beat_phase_enrichment_gradcam']['STTC']['QRS']['median_enrichment'])}}x). Either the
   network uses QRS-correlated features for ST/T labels, or our phase windows (fixed offsets from
   the R peak, ignoring heart rate) misplace the ST segment. We cannot tell which; it is a failure
   of the explanation to confirm the expected mechanism.
3. **Randomisation test:** Grad-CAM passes (Spearman {{f2(ex['randomisation_test']['spearman_trained_vs_random_gradcam'])}} between trained
   and random-weight maps). **Integrated gradients largely fails** (Spearman
   {{f2(ex['randomisation_test']['spearman_trained_vs_random_IG'])}}): input x gradient maps are dominated by the input itself (Spearman with
   |input| {{f2(ex['randomisation_test']['spearman_IG_vs_abs_input'])}}), which is why every map lights up the QRS spikes. The IG lead
   shares above should therefore be read as *differences between groups*, not as proof of where the
   model looks.

The explaining network reads full 10 s records in one pass (test macro AUROC
{{f3(ex['full_record_test_macro_auc'])}}, close to the 7-window protocol). Example cases were picked by rule: the "missed MI" is
an anterior MI with left atrial enlargement given p(MI) = {{f3(ex['examples']['ig_mi_missed']['p_MI'])}}, and the "false alarm" is a
normal ECG given p(MI) = {{f3(ex['examples']['ig_norm_false_alarm']['p_MI'])}}.

### 3.8 External validation

{{table('External validation: Georgia (no re-fitting)')}}

![External](results/figures/external_georgia.png)

With nothing re-fitted, the 12-lead model drops from {{f3(g['main_12lead']['ptbxl_test_same4_macro'])}} on PTB-XL to
{{f3(g['main_12lead']['macro'])}} ({{ci(g['main_12lead']['macro_ci'])}}) on Georgia over the same four classes. (`main_12lead` and
`resnet_12lead` are the same ensemble.) Conduction disturbances transfer best ({{f3(g['main_12lead']['per_class']['CD']['auc'])}}); ST/T
changes ({{f3(g['main_12lead']['per_class']['STTC']['auc'])}}) and hypertrophy ({{f3(g['main_12lead']['per_class']['HYP']['auc'])}}) transfer worst,
which is where label definitions differ most between a German SCP-coded and a US SNOMED-coded
database (our mapping counts any T-wave abnormality or prolonged QT as STTC, for example). The
Lead I model drops less ({{f3(g['resnet_leadI_dedicated']['ptbxl_test_same4_macro'])}} -> {{f3(g['resnet_leadI_dedicated']['macro'])}}), but it started lower.
Part of the gap is label mapping, not the model, and we cannot separate the two without
re-labelling. MI could not be tested (7 cases).

## 4. Limitations

* **Not watch data.** PTB-XL is resting, supine, clinical-grade 12-lead recordings. "Lead I"
  here is the hospital machine's Lead I, not a watch's wrist-to-finger signal with motion,
  poor contact and a different sampling chain. Real wearable performance will be lower.
* **One dataset for training, 1989-1996, one country.** The Georgia test shows a drop.
* **Label noise.** PTB-XL labels mix automatic and human statements; STTC is notoriously
  inconsistent. Georgia labels were mapped by us from SNOMED codes.
* **Budget.** 20 epochs, no hyper-parameter search, {{len([1 for r in (C.RESULTS/'runs').glob('*.json')])}} training runs on a laptop shared with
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
