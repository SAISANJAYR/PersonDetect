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

        # ── Augmentation params (conservative tuning for ~77 training images) ──
        # These transformations are applied ON-THE-FLY to each batch during
        # training. They do NOT modify your original files in mock_data/ or
        # person_dataset/ — every epoch sees freshly randomized transforms.
        #
        # LESSON LEARNED: With only 77 training images, stacking too many
        # aggressive augmentations (shear + perspective + copy_paste together)
        # makes images too distorted for the model to learn from. The model
        # started from strong COCO pretrained weights (already knows "person")
        # and heavy augmentation confused it rather than helping it.
        # We now keep augmentations mild and focused on the most impactful ones.

        # Mosaic: combines 4 images into one — biggest win for small datasets.
        # Forces detection at unusual scales/positions. Keep maxed.
        mosaic       = 1.0,

        # Horizontal flip — person facing left = same as facing right.
        # Default=0.5, keeping at 0.5 (already a great augmentation).
        fliplr       = 0.5,

        # HSV colour jitter — simulates different lighting and camera settings.
        # Slightly above default to help generalize across our varied lighting.
        hsv_h        = 0.02,   # hue shift      (default: 0.015)
        hsv_s        = 0.75,   # saturation     (default: 0.70)
        hsv_v        = 0.45,   # brightness     (default: 0.40)

        # Scale — randomly zooms in/out. Helps detect persons at any distance.
        scale        = 0.5,    # default: 0.5, keeping as-is

        # Translate — shifts the subject within the frame.
        translate    = 0.1,    # default: 0.1, keeping conservative

        # Rotation — very mild tilt to simulate slightly angled cameras.
        degrees      = 3.0     # default: 0.0, keeping small
    )

    print("\nTraining complete.\n")


if __name__ == "__main__":
    main()
