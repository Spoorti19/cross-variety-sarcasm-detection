# Cross-Variety Sarcasm & Sentiment Detection

Multi-model NLP pipeline for sarcasm and sentiment classification across **British (en-UK)**, **Australian (en-AU)**, and **Indian (en-IN)** English varieties using the [BESSTIE-CW-26 benchmark](https://aclanthology.org/2025.findings-acl.441/).

---

## Results

| Task | Best Model | Macro-F1 |
|---|---|---|
| Sentiment | TF-IDF + SVM | 0.8451 |
| Sarcasm (en-AU) | XLM-RoBERTa | 0.7420 |
| Sarcasm (en-UK) | LoRA-Qwen3-1.7B | 0.6129 |
| Sarcasm (en-IN) | LoRA-Qwen3-1.7B | 0.5299 |

---

## Project Structure
NLP_COURSEWORK/

├── 1.Preprocessing.ipynb        # Data cleaning, EDA, vocabulary overlap, POS tagging

├── 2.1_Baseline.ipynb           # TF-IDF + LR/SVM, FastText, RoBERTa baselines

├── 2.2_Cross_variety.ipynb      # XLM-RoBERTa cross-variety evaluation matrix

├── 2.3_LoRA.ipynb               # LoRA/QLoRA fine-tuning on Qwen3-1.7B

└── 4_error_analysis.ipynb       # LIME interpretability + few-shot prompting

## Experiments

### Experiment 1 — Baseline vs Transformer
Compared 4 models on sentiment and sarcasm tasks: TF-IDF + LR, TF-IDF + SVM, FastText + LR, RoBERTa-base.

**Key finding:** TF-IDF + SVM wins on sentiment (F1: 0.8451). Classical models outperform RoBERTa on small datasets due to overfitting (125M params, only 3747 training samples).

### Experiment 2 — Cross-Variety Evaluation (XLM-RoBERTa)
Trained separate models on each variety and tested on all three (3×3 matrix).

**Key finding:** en-AU model achieves best sarcasm detection (F1: 0.7420) due to most balanced class ratio (~2.4:1). en-IN model collapses to majority-class predictor due to code-mixed Hindi vocabulary invisible to the model.

### Experiment 3 — LoRA Adapters on Qwen3-1.7B
Fine-tuned lightweight LoRA adapters (only **0.315% trainable parameters**, ~13MB each) on frozen Qwen3-1.7B using QLoRA (4-bit NF4 quantisation).

Adapters hosted on HuggingFace Hub:
- [minal1356/lora-qwen3-besstie-en-UK](https://huggingface.co/minal1356/lora-qwen3-besstie-en-UK)
- [minal1356/lora-qwen3-besstie-en-IN](https://huggingface.co/minal1356/lora-qwen3-besstie-en-IN)

### Experiment 4 — Error Analysis
Used LIME to inspect cross-variety transfer failures. Hindi code-mixed tokens ("parampara", "sab", "kar") receive near-zero feature importance in UK-trained models. Built a few-shot prompt using 4 annotated error examples — corrected 2 of 6 remaining errors.

---

## Deployment

Gradio web app (**BESSTIE Sarcasm & Sentiment Classifier**) with intelligent model routing:

| Variety | Task | Model |
|---|---|---|
| Any | Sentiment | TF-IDF + SVM |
| en-AU | Sarcasm | XLM-RoBERTa |
| en-UK / en-IN | Sarcasm (LoRA on) | LoRA-Qwen3-1.7B |
| en-UK / en-IN | Sarcasm (LoRA off) | TF-IDF + LR |

---

## Tech Stack

`Python` `XLM-RoBERTa` `Qwen3-1.7B` `LoRA/QLoRA` `TF-IDF` `FastText` `spaCy` `LIME` `Gradio` `HuggingFace Transformers` `scikit-learn` `PyTorch`

---

## Dataset

[BESSTIE-CW-26](https://aclanthology.org/2025.findings-acl.441/) — Benchmark for Sentiment and Sarcasm Classification for Varieties of English. Contains Google Places reviews and Reddit comments across British, Australian, and Indian English.

---

## Setup

```bash
pip install transformers peft datasets scikit-learn gradio lime spacy
python -m spacy download en_core_web_sm
```

> **Note:** To run `2.3_LoRA.ipynb`, set your HuggingFace token as an environment variable:
> ```python
> import os
> os.environ["HF_TOKEN"] = "your_token_here"  # never commit your token
> ```

---

