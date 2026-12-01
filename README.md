# Indonesian Text & Emoji Emotion Classification using Hybrid CNN-BiLSTM

Undergraduate thesis repository exploring multi-architecture **CNN-BiLSTM** deep learning models for 5-class emotion classification (`anger`, `fear`, `happy`, `love`, `sadness`) on Indonesian social media text combined with emojis.

## Overview & Motivation
Social media text frequently combines informal slang, abbreviations, and emojis where literal wording can differ from true emotional intent—especially in ambiguous or sarcastic contexts. This project benchmarks four architectures across two design axes:
1. **Text Hybrid Topology:** Serial (`CNN -> BiLSTM`) vs. Parallel (`CNN || BiLSTM` concatenated)
2. **Input Schema:** Single-Input (text with emojis converted to Indonesian descriptions via `demoji`) vs. Dual-Input (text stream + explicit 10-feature numerical emoji vector)

## Dataset & Preprocessing
- **Source:** IndoNLU Emotion Twitter benchmark (`train_preprocess.csv`, `valid_preprocess.csv`, `test_preprocess.csv`), unified into **4,403** records across 5 emotion labels (`Anger`: 1,102 | `Happy`: 1,017 | `Sadness`: 998 | `Fear`: 649 | `Love`: 637).
- **Emoji Augmentation & Feature Engineering:** Programmatic insertion of 1–3 supporting or contradicting emojis based on predefined emotion rules to enrich ambiguous/ironic context. For Dual-Input models (Models 3 & 4), emojis are also encoded into a **10-dimensional numerical feature vector** (supporting and contradicting counts across the 5 emotion classes).
- **Text Normalization & Split:** Case folding, URL/mention/noise removal, slang normalization, selective stopword handling, word tokenization, max sequence length of `37` tokens, and **stratified 80:10:10 split** (`3,520` train / `446` validation / `437` test) prior to intensive preprocessing to prevent data leakage.

## Model Architectures & Training Setup
All four models were implemented with the **Keras Functional API** using frozen `FastText_ID` embeddings (`trainable=False`, `3,745,800` non-trainable parameters), `Adam` optimizer (`lr=0.0005`), `categorical_crossentropy`, `class_weight='balanced'`, `EarlyStopping`, `ReduceLROnPlateau`, and `ModelCheckpoint`:

- **Model 1 (Serial, Single-Input):** `FastText_ID -> Conv1D -> MaxPooling1D -> BiLSTM` (4,234,637 total params | 488,837 trainable)
- **Model 2 (Parallel, Single-Input):** `FastText_ID -> (Conv1D + GlobalMaxPooling1D || BiLSTM) -> Concatenate` (4,427,149 total params | 681,349 trainable)
- **Model 3 (Serial, Dual-Input):** Model 1 text branch + emoji feature `Dense` branch -> `Concatenate` (4,239,085 total params | 493,285 trainable)
- **Model 4 (Parallel, Dual-Input):** Model 2 parallel text branches + emoji feature `Dense` branch -> `Concatenate` (4,431,597 total params | 685,797 trainable)

## Quantitative Results (Test Set — 437 Samples)

| Model | Architecture | Test Accuracy | Test Loss | Macro F1-Score |
| :--- | :--- | :---: | :---: | :---: |
| **Model 1** | Serial, Single-Input | 89.24% | 0.4165 | 0.90 |
| **Model 2** | Parallel, Single-Input | 89.24% | 0.3145 | 0.89 |
| **Model 3** | Serial, Dual-Input | 89.70% | 0.2511 | 0.90 |
| **Model 4** | **Parallel, Dual-Input** | **90.16%** | **0.2355** | **0.90** |

### Best Model Visualizations (Model 4 — Parallel Dual-Input)

**Training & Validation Accuracy / Loss**
![Model 4 Accuracy and Loss](04_results/Akurasi_Loss_Model_4.png)

**Confusion Matrix**
![Model 4 Confusion Matrix](04_results/Confussion_Matrix_Model_4.png)

## Qualitative Stress Test (30 Controlled Cases)
Evaluated across three 10-sentence scenarios (`Normal`, `Conflicting Emojis`, and `Sarcasm`):
- **Normal Sentences:** 100% accuracy across all four models.
- **Conflicting Emojis:** 90% (Model 1) vs. 100% (Models 2, 3, and 4).
- **Sarcasm / Irony:** 80% (Model 1) and 70% (Model 2) vs. **100%** for Dual-Input models (Models 3 & 4), demonstrating the benefit of isolating explicit emoji signals from literal/ironic wording.

## Tech Stack & Environment
- Python `3.11.11`, TensorFlow `2.18.0` (Keras), NumPy `1.26.4`, Pandas `2.2.2`, Scikit-learn `1.6.1`, NLTK `3.9.1`, Sastrawi `1.0.1`, `emoji` `2.14.1`, `demoji` `1.1.0`, Matplotlib `3.10.0`, Seaborn `0.13.2`
- Trained on Google Colab (NVIDIA T4 GPU, ~15 GB VRAM)

## Key Limitations & Future Work
- Domain limited to Indonesian Twitter text and rule-based emoji dictionaries; future work can explore transformer encoders (e.g., IndoBERT), dedicated sarcasm annotations, pre-trained emoji embeddings, and systematic hyperparameter tuning.
