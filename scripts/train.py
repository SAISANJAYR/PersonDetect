"""
train.py
--------
Fine-tunes a YOLOv8n model on the custom person detection dataset using
transfer learning from COCO-pretrained weights (yolov8n.pt).

What transfer learning means here:
    Instead of training from random weights, we start from yolov8n.pt which
    already knows how to detect 80 COCO classes. We then specialize it on
    our single "person" class — this converges much faster and needs far
    fewer images than training from scratch.

Why augmentation matters here:
    With only ~100 images, the model risks memorizing the training set
    (overfitting) instead of learning to generalize. YOLO's built-in
    augmentations synthetically increase the effective variety of the
    dataset by transforming images on-the-fly during training.
    We tune the params slightly above YOLO's defaults to get more diversity
    without making images so distorted the model can't learn from them.

Usage:
    python scripts/train.py
"""

from ultralytics import YOLO


def main():
    # ── Load the pretrained YOLOv8 Nano checkpoint ───────────────────────────
    # yolov8n.pt is the smallest YOLOv8 model — good choice for a small dataset
    # because it has fewer parameters and is less likely to overfit.
    # Ultralytics downloads it automatically if not present locally.
    model = YOLO("yolov8n.pt")

    # ── Train the model ───────────────────────────────────────────────────────
    model.train(
        # ── Core training config ──────────────────────────────────────────────
        data    = "data.yaml",          # dataset config (paths + class names)
        epochs  = 50,                   # max training epochs
        imgsz   = 640,                  # input image size (pixels)
        batch   = 8,                    # images per gradient update step
        name    = "person_detector",    # output folder: runs/detect/person_detector/
        patience= 15,                   # early stopping: stop if mAP doesn't improve
                                        # for 15 consecutive epochs

        # ── Augmentation params (slightly above YOLO defaults) ────────────────
        # These transformations are applied ON-THE-FLY to each batch during
        # training. They do NOT modify your original files in mock_data/ or
        # person_dataset/ — every epoch sees freshly randomized transforms.

        # Mosaic: combines 4 training images into one grid.
        # Forces the model to detect persons at unusual scales/positions.
        # Default=1.0, we keep it maxed — most impactful aug for small datasets.
        mosaic       = 1.0,

        # Horizontal flip probability — a person facing left = same as facing right
        # Default=0.5, keeping at 0.5 (already good)
        fliplr       = 0.5,

        # HSV Hue shift — slightly randomizes the color hue of the image.
        # Helps generalize across different lighting tones.
        # Default=0.015, slightly raised to 0.02
        hsv_h        = 0.02,

        # HSV Saturation shift — randomizes color intensity.
        # Default=0.7, slightly raised to 0.75
        hsv_s        = 0.75,

        # HSV Value (brightness) shift — simulates different lighting conditions.
        # Especially useful since our images were captured in varied lighting.
        # Default=0.4, slightly raised to 0.5
        hsv_v        = 0.5,

        # Degree of random image rotation (+/- degrees).
        # Default=0.0, raised to 5.0 — slight rotation simulates tilted cameras.
        degrees      = 5.0,

        # Image scale — randomly zooms in or out.
        # Default=0.5, keeping at 0.5 (already varied)
        scale        = 0.5,

        # Shear transformation — slants the image slightly.
        # Default=0.0, raised to 2.0 for mild perspective-like distortion.
        shear        = 2.0,

        # Perspective distortion — simulates different camera angles.
        # Default=0.0, raised to 0.0005 (very subtle — too much breaks labels).
        perspective  = 0.0005
    )

    print("\n[DONE] Training complete.")
    print("  Best weights saved to: runs/detect/person_detector/weights/best.pt")


if __name__ == "__main__":
    main()
