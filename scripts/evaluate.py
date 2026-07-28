"""
evaluate.py
-----------
Evaluates the best trained model separately on the val split and the test split.

Why evaluate on both?
    - val split was seen during training (used to pick the best epoch via mAP).
      Its metrics tell you how well the model fits the training distribution.
    - test split was NEVER seen during training or model selection.
      Its metrics give an honest, unbiased estimate of real-world performance.
    Reporting both is standard practice in ML projects.

Usage:
    python scripts/evaluate.py
    (Run AFTER training is complete)
"""

from ultralytics import YOLO

# ── Path to the best model weights saved by training ─────────────────────────
WEIGHTS_PATH = "runs/detect/person_detector/weights/best.pt"


def main():
    # ── Load the best trained model ───────────────────────────────────────────
    print(f"[INFO] Loading model from: {WEIGHTS_PATH}")
    model = YOLO(WEIGHTS_PATH)

    # ── Evaluate on the VALIDATION split ─────────────────────────────────────
    # This split was used during training to select the best epoch.
    print("\n[INFO] Evaluating on VAL split ...")
    val_metrics = model.val(
        data  = "data.yaml",
        split = "val",          # uses person_dataset/images/val/
    )

    # Extract and display the key metrics
    val_map50    = val_metrics.box.map50      # mAP at IoU threshold 0.50
    val_map5095  = val_metrics.box.map        # mAP averaged over IoU 0.50:0.95

    print("\n[RESULT] Validation split metrics:")
    print(f"  mAP50    : {val_map50:.4f}")
    print(f"  mAP50-95 : {val_map5095:.4f}")

    # ── Evaluate on the TEST split ────────────────────────────────────────────
    # This split was held out completely — provides an unbiased final score.
    print("\n[INFO] Evaluating on TEST split ...")
    test_metrics = model.val(
        data  = "data.yaml",
        split = "test",         # uses person_dataset/images/test/
    )

    test_map50   = test_metrics.box.map50
    test_map5095 = test_metrics.box.map

    print("\n[RESULT] Test split metrics:")
    print(f"  mAP50    : {test_map50:.4f}")
    print(f"  mAP50-95 : {test_map5095:.4f}")

    # ── Side-by-side summary ──────────────────────────────────────────────────
    print("\n" + "=" * 40)
    print("  EVALUATION SUMMARY")
    print("=" * 40)
    print(f"  {'Split':<10} {'mAP50':>10} {'mAP50-95':>12}")
    print(f"  {'-'*34}")
    print(f"  {'Val':<10} {val_map50:>10.4f} {val_map5095:>12.4f}")
    print(f"  {'Test':<10} {test_map50:>10.4f} {test_map5095:>12.4f}")
    print("=" * 40)


if __name__ == "__main__":
    main()
