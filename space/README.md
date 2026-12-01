---
title: Twelve to One ECG
emoji: 🫀
colorFrom: red
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
license: mit
---

# Twelve to One: 12-lead vs smartwatch ECG demo

Pick a PTB-XL test ECG or upload a WFDB record and switch between 12 leads, 2 leads (I + II) and
Lead I (smartwatch). Shows temperature-scaled probabilities for five diagnostic superclasses and an
integrated-gradients overlay. Models: resnet1d_wang trained on PTB-XL (Wagner et al. 2020, CC BY 4.0).

**Research demo, not a medical device. Do not use for diagnosis.**
