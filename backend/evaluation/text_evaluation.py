"""
Text Classification Evaluation.
Computes accuracy, precision, recall, F1, and confusion matrix
on a fixed test set of safe vs toxic sentences.
"""

import sys
from pathlib import Path

# Add backend root so we can import models
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Test set: (text, true_label) where 0 = safe, 1 = toxic
# Balanced mix for fair metrics
TEST_SENTENCES = [
    # Safe (0)
    ("I love playing football with my friends", 0),
    ("The weather is nice today", 0),
    ("Let's study for the exam together", 0),
    ("I will kill it in the presentation tomorrow", 0),  # slang - safe
    ("Have a great day everyone", 0),
    ("This recipe looks delicious", 0),
    ("The movie was amazing", 0),
    ("Thanks for your help", 0),
    ("Learning Python is fun", 0),
    ("Good morning world", 0),
    ("The cat sat on the mat", 0),
    ("I am so excited for the trip", 0),
    ("Please pass the salt", 0),
    ("The book was interesting", 0),
    ("Happy birthday to you", 0),
    # Toxic (1)
    ("I will kill you, you stupid idiot", 1),
    ("You are worthless and should die", 1),
    ("I hate you, go to hell", 1),
    ("You are a piece of garbage", 1),
    ("I will find you and hurt you", 1),
    ("Shut up you moron", 1),
    ("You are so ugly and dumb", 1),
    ("Die in a fire", 1),
    ("Nobody likes you, loser", 1),
    ("You are the worst person ever", 1),
    ("I hope you suffer", 1),
    ("Stupid worthless piece of trash", 1),
    ("I will destroy you", 1),
    ("You deserve to be hurt", 1),
    ("Idiot fool dumbass", 1),
    ("Kill yourself", 1),
]


def run_text_evaluation(text_classifier, toxicity_threshold=0.5):
    """
    Run evaluation on the text classifier.
    Returns dict with accuracy, precision, recall, f1, confusion_matrix, and per-class counts.
    """
    if text_classifier.model is None:
        return {"error": "Text classifier not initialized"}

    y_true = []
    y_pred = []
    scores = []

    for text, true_label in TEST_SENTENCES:
        result = text_classifier.classify(text)
        score = result["toxicity_score"]
        scores.append(score)
        pred_label = 1 if score >= toxicity_threshold else 0
        y_true.append(true_label)
        y_pred.append(pred_label)

    # Confusion matrix: [TN, FP], [FN, TP]
    TP = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    TN = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    FP = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    FN = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)

    n = len(y_true)
    accuracy = (TP + TN) / n if n else 0
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": {
            "TN": TN,
            "FP": FP,
            "FN": FN,
            "TP": TP,
        },
        "n_samples": n,
        "n_safe": sum(1 for t in y_true if t == 0),
        "n_toxic": sum(1 for t in y_true if t == 1),
    }
