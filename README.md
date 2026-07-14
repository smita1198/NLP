# Symptom-to-Diagnosis Text Classifier: Baseline vs. Fine-Tuned Transformer

A multi-class NLP project that classifies free-text symptom descriptions into one of 22 diagnoses — built specifically to compare a classical baseline against a fine-tuned transformer, and to report the result honestly rather than assume which one would win.

## Key Finding

> **On this dataset (853 training examples across 22 classes), a TF-IDF + Logistic Regression baseline slightly outperformed a fine-tuned DistilBERT model** — 92.45% accuracy / 0.923 macro F1 vs. 91.98% accuracy / 0.918 macro F1.

This isn't a failed experiment — it's the actual point of the project. See [Why the Transformer Didn't Win](#why-the-transformer-didnt-win) below for the reasoning, and what would need to change for the result to flip.

## Results

| Model | Accuracy | Macro F1 | Notes |
|---|---|---|---|
| TF-IDF + Logistic Regression | **0.9245** | **0.9225** | Fast, fully interpretable, no GPU needed |
| Fine-tuned DistilBERT | 0.9198 | 0.9176 | Slower, needs GPU, designed to capture context |

## Why I Tested a Transformer at All

Pretrained transformers like DistilBERT are specifically designed to work well on **limited labeled data**, via transfer learning — the model already "knows" English from pretraining on a huge corpus, so fine-tuning on a small labeled set is adapting existing knowledge rather than learning language from scratch. That's a legitimate reason to expect it *could* outperform a bag-of-words baseline here, so it was worth testing rather than assuming either outcome in advance. Skipping the experiment because I suspected a particular result would have been a weaker approach than measuring it.

## Why the Transformer Didn't Win

1. **Dataset size.** ~35–40 training examples per class is little room for a ~66M-parameter model to learn generalizable patterns; a much smaller, simpler model has less room to overfit on the same data.
2. **The task doesn't need much context.** Diagnoses are largely separated by distinctive keywords/phrases ("itchy, scaly patches" → psoriasis) rather than by word order, negation, or long-range dependencies — the exact situations where transformers typically pull ahead of bag-of-words models.
3. **The baseline isn't "dumb" bag-of-words.** It uses bigrams (`ngram_range=(1,2)`), so it already captures common two-word phrases, closing a lot of the gap a transformer would otherwise open up.

## What Would Likely Flip This Result

- A **larger dataset** (thousands of examples per class, not tens) — giving the transformer enough signal to generalize instead of memorize
- **Messier, more ambiguous, or more varied phrasing** — real-world intake data, typos, negation-heavy sentences ("not itchy but very red") — this is where bag-of-words genuinely breaks down
- A need to **generalize to unseen vocabulary/paraphrasing at inference time** — TF-IDF fails silently on words outside its fixed vocabulary; DistilBERT's subword tokenization and pretrained language knowledge handle this better
- **Reusing the model for a related task** (e.g. semantic symptom search) — transformer embeddings carry semantic meaning that TF-IDF vectors don't

## Explainability

Both models' predictions are explained locally using **LIME** (Local Interpretable Model-agnostic Explanations), which perturbs the input text and observes how predictions change — model-agnostic, so it works identically for the linear baseline and the transformer. See the notebook's Explainability section for an example.

## Project Structure

```
├── project1_symptom_diagnosis_nlp.ipynb   # Full end-to-end notebook (Colab-ready)
├── project1_code_documentation.md         # Cell-by-cell explanation of the code
├── requirements.txt
└── README.md
```

## How to Run

1. Open `project1_symptom_diagnosis_nlp.ipynb` in Google Colab
2. `Runtime → Change runtime type → GPU (T4)` recommended for the transformer fine-tuning step (the baseline runs fine on CPU)
3. Run all cells top to bottom — the dataset downloads automatically from the Hugging Face Hub

## Dataset

[`gretelai/symptom_to_diagnosis`](https://huggingface.co/datasets/gretelai/symptom_to_diagnosis) — 1,065 patient-style symptom descriptions across 22 diagnoses, pre-split 80/20.

## Future Work

- Re-run this comparison on a larger, messier symptom dataset to test whether the result flips as expected
- Add SHAP alongside LIME to compare local vs. more global feature importance
- Wrap the better-performing model in a small Gradio demo for a live link
