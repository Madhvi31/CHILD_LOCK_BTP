"""
Run evaluation for Face Recognition and Text Classification,
then print metrics and comparison with the base paper (Suneetha et al., 2025).
"""

import sys
from pathlib import Path

# Add backend root
BACKEND_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_ROOT))

from models.face_recognizer import face_recognizer
from models.text_classifier import text_classifier


# Base paper reported metrics (Suneetha et al., ICRDICCT 2025)
BASE_PAPER = {
    "text": {
        "method": "NLP (TF-IDF + SVM)",
        "accuracy": 0.95,
        "precision": 0.96,
        "recall": 0.94,
        "f1_score": 0.95,
    },
    "image": {
        "method": "CNN",
        "accuracy": 0.92,
        "precision": 0.93,
        "recall": 0.91,
        "f1_score": 0.92,
    },
    "face": {
        "method": "Not implemented",
        "accuracy": None,
        "far": None,
        "frr": None,
    },
}


def main():
    print("=" * 70)
    print("  CHILD SAFE BROWSING — EVALUATION REPORT")
    print("  Face Recognition & Text Classification vs Base Paper")
    print("=" * 70)

    # Initialize models
    print("\n[1/3] Loading models...")
    face_recognizer.initialize()
    text_classifier.initialize()
    print("      Done.\n")

    # --- Face evaluation ---
    print("[2/3] Face Recognition Evaluation")
    print("-" * 50)
    from evaluation.face_evaluation import run_face_evaluation_with_images

    face_metrics = run_face_evaluation_with_images(face_recognizer)

    if "error" in face_metrics:
        print(f"      Note: {face_metrics['error']}")
        print(f"      (Add images to evaluation_data/face/parent/ and non_parent/ for full metrics.)\n")
        face_metrics = {}
    else:
        print(f"      Accuracy:  {face_metrics.get('accuracy', 'N/A')}")
        print(f"      FAR:       {face_metrics.get('far', 'N/A')}")
        print(f"      FRR:       {face_metrics.get('frr', 'N/A')}")
        cm = face_metrics.get("confusion_matrix", {})
        print(f"      Confusion: TP={cm.get('TP',0)} TN={cm.get('TN',0)} FP={cm.get('FP',0)} FN={cm.get('FN',0)}")
        if face_metrics.get("self_consistency"):
            sc = face_metrics["self_consistency"]
            print(f"      Self-consistency: avg_sim={sc.get('avg_pairwise_similarity')} min_sim={sc.get('min_pairwise_similarity')}")
        if face_metrics.get("note"):
            print(f"      ({face_metrics['note']})")
        print()

    # --- Text evaluation ---
    print("[3/3] Text Classification Evaluation")
    print("-" * 50)
    from evaluation.text_evaluation import run_text_evaluation

    text_metrics = run_text_evaluation(text_classifier)

    if "error" in text_metrics:
        print(f"      Error: {text_metrics['error']}\n")
        text_metrics = {}
    else:
        print(f"      Accuracy:  {text_metrics.get('accuracy')}")
        print(f"      Precision:{text_metrics.get('precision')}")
        print(f"      Recall:   {text_metrics.get('recall')}")
        print(f"      F1-Score: {text_metrics.get('f1_score')}")
        cm = text_metrics.get("confusion_matrix", {})
        print(f"      Confusion: TN={cm.get('TN')} FP={cm.get('FP')} FN={cm.get('FN')} TP={cm.get('TP')}")
        print(f"      Samples:   {text_metrics.get('n_samples')} (safe + toxic)")
        print()

    # --- Comparison table ---
    print("=" * 70)
    print("  COMPARISON WITH BASE PAPER (Suneetha et al., ICRDICCT 2025)")
    print("=" * 70)

    print("\n  TEXT CLASSIFICATION")
    print("  " + "-" * 60)
    print(f"  {'Metric':<14} {'Base Paper (SVM+TF-IDF)':<28} {'Ours (RoBERTa)':<20}")
    print("  " + "-" * 60)
    bp = BASE_PAPER["text"]
    for key in ("accuracy", "precision", "recall", "f1_score"):
        base_val = f"{bp[key]:.2%}" if bp.get(key) is not None else "N/A"
        our_val = f"{text_metrics.get(key, 0):.2%}" if text_metrics else "N/A"
        print(f"  {key:<14} {base_val:<28} {our_val:<20}")
    print()

    print("  FACE RECOGNITION (Identity Verification)")
    print("  " + "-" * 60)
    print(f"  {'Metric':<14} {'Base Paper':<28} {'Ours (InsightFace/ArcFace)':<20}")
    print("  " + "-" * 60)
    print(f"  {'Implemented':<14} {'No':<28} {'Yes':<20}")
    if face_metrics:
        print(f"  {'Accuracy':<14} {'N/A':<28} {face_metrics.get('accuracy', 'N/A'):<20}")
        print(f"  {'FAR':<14} {'N/A':<28} {str(face_metrics.get('far', 'N/A')):<20}")
        print(f"  {'FRR':<14} {'N/A':<28} {str(face_metrics.get('frr', 'N/A')):<20}")
    else:
        print(f"  {'Accuracy':<14} {'N/A':<28} {'(run with test images)':<20}")
    print()

    print("  IMAGE CONTENT CLASSIFICATION (for reference)")
    print("  " + "-" * 60)
    print(f"  {'Metric':<14} {'Base Paper (CNN)':<28} {'Ours':<20}")
    print("  " + "-" * 60)
    bi = BASE_PAPER["image"]
    print(f"  {'Accuracy':<14} {bi['accuracy']:.2%}{'':<20} {'Not yet implemented':<20}")
    print(f"  {'F1-Score':<14} {bi['f1_score']:.2%}{'':<20} {'(Step 4)':<20}")
    print()

    print("=" * 70)
    print("  SUMMARY")
    print("  - Base paper: Text (SVM) ~95% accuracy; Image (CNN) ~92%.")
    print("  - We add face recognition (not in base paper) for automatic user detection.")
    print("  - We use RoBERTa for text to improve context understanding over TF-IDF+SVM.")
    print("=" * 70)


if __name__ == "__main__":
    main()
