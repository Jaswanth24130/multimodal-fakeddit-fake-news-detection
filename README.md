# Multimodal Fake News Detection on Fakeddit

Comparison of text-only, image-only, and probability-level late-fusion models on stratified 20% samples of the **Fakeddit** dataset for **2-way** (fake vs. true) and **3-way** (true, fake with true text, fake with false text) fake news classification using post titles and images.

## Models & Fusion

* **Text Models:** TF-IDF (100k uni/bi-grams) + Logistic Regression; frozen `distilbert-base-uncased` encoder with a trained classification head.
* **Image Models:** Frozen ImageNet `ResNet-18` baseline; `EfficientNet-B0` with the last two feature blocks and classifier tuned.
* **Late Fusion:** Probability blend `p = w * p_text + (1 - w) * p_img` with `w` selected on validation macro-F1 (`w = 0.60` for 2-way, `w = 0.50` for 3-way).

## Key Findings

* Late fusion achieves the highest test performance on both tasks: **86.35% accuracy / 0.8565 macro-F1 / 0.9372 ROC-AUC** (2-way) and **85.38% accuracy / 0.8272 macro-F1 / 0.9523 ROC-AUC** (3-way).
* Combining title and image predictions outperforms unimodal text and image baselines across both tasks, including on the rare 3-way class (`fake with true text`).

## Repository Contents

* **Documentation:** `Group 8_Project_Report.docx`, `NNDL_Presentation_Group_8.pptx`
* **Metrics (`results/metrics/`):** JSON evaluation files for text, image, and late-fusion runs across 2-way, 3-way, and 6-way baselines.
* **Predictions (`results/predictions/late_fusion/`):** Validation and test prediction CSVs for 2-way and 3-way late fusion.
* **Plots (`results/plots/`):** Confusion matrices, ROC-AUC curves, and training/validation learning curves.

## Course & Team Context

* **Course:** 23CSE473 — Neural Networks and Deep Learning, Amrita School of Computing, Bengaluru (December 2026)
* **Team (Group 8):** Ballani Sampreeth, Jaswanth Kumar, Siddharth Natarajan
