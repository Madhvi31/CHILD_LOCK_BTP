# Evaluation Module

This folder contains scripts to compute evaluation metrics for **Face Recognition** and **Text Classification**, and to compare them with the base paper (Suneetha et al., ICRDICCT 2025).

## How to Run

From the `backend/` directory (with venv activated):

```bash
cd backend
source venv/bin/activate
python -m evaluation.run_evaluation
```

The script will:
1. Load both models (InsightFace + RoBERTa).
2. Run face evaluation (using enrolled parent embeddings; see below for full metrics).
3. Run text evaluation on a fixed set of 31 safe/toxic sentences.
4. Print a comparison table: Base Paper vs Ours.

## Text Evaluation

- Uses a built-in test set of 31 sentences (15 safe, 16 toxic), including context-heavy examples (e.g. "I will kill it in the exam" = safe).
- Reports: **Accuracy**, **Precision**, **Recall**, **F1-Score**, and **Confusion Matrix** (TN, FP, FN, TP).

## Face Evaluation

- **If you have no test images:** The script runs a **self-consistency check** on your enrolled parent embeddings (pairwise cosine similarity). All pairs should ideally be above the 0.6 threshold.
- **For full metrics (Accuracy, FAR, FRR):** Add test images:
  - `evaluation_data/face/parent/` — images of the enrolled parent (should be classified as "parent").
  - `evaluation_data/face/non_parent/` — images of other people or no face (should be "child"/"unknown").
  - Supported formats: `.jpg`, `.jpeg`, `.png`.

Then run `python -m evaluation.run_evaluation` again to get full face recognition metrics.

## Base Paper Numbers (for comparison)

- **Text (NLP):** Accuracy 95%, Precision 96%, Recall 94%, F1 95% (SVM + TF-IDF).
- **Image (CNN):** Accuracy 92%, F1 92%.
- **Face:** Not implemented in the base paper.

Our system adds face recognition and uses RoBERTa for text (typically higher accuracy and better context handling).
