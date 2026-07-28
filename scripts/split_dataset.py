"""
split_dataset.py
----------------
Reads the manually annotated dataset from mock_data/ and splits it into
train / val / test at a 70% / 15% / 15% ratio.

Images and their matching YOLO label files are COPIED (not moved) into:
    person_dataset/images/{train,val,test}/
    person_dataset/labels/{train,val,test}/

Usage:
    python scripts/split_dataset.py
"""

import os
import shutil
import random
from pathlib import Path

# ─── CONFIG ───────────────────────────────────────────────────────────────────
# Source: raw annotated data (read-only — never modified)
MOCK_DATA_DIR = Path("mock_data")

# Destination: structured dataset for YOLO training
DATASET_DIR   = Path("person_dataset")

# Split ratios — must sum to 1.0
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

# Fixed seed ensures the same split every time (reproducibility)
RANDOM_SEED = 42
# ──────────────────────────────────────────────────────────────────────────────


def main():
    random.seed(RANDOM_SEED)

    images_src = MOCK_DATA_DIR / "images"
    labels_src = MOCK_DATA_DIR / "labels"

    # ── Create all output directories ────────────────────────────────────────
    for split in ["train", "val", "test"]:
        (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    # ── Gather all image files (PNG and JPG) ─────────────────────────────────
    image_files = sorted(
        list(images_src.glob("*.png")) + list(images_src.glob("*.jpg"))
    )

    if not image_files:
        print("[ERROR] No images found in mock_data/images/")
        return

    # ── Shuffle for randomness, then split ───────────────────────────────────
    random.shuffle(image_files)

    total      = len(image_files)
    train_end  = int(total * TRAIN_RATIO)
    val_end    = train_end + int(total * VAL_RATIO)
    # Remaining goes to test (avoids rounding gaps)

    splits = {
        "train": image_files[:train_end],
        "val":   image_files[train_end:val_end],
        "test":  image_files[val_end:],
    }

    # ── Copy each image and its label into the correct split folder ──────────
    counts = {"train": 0, "val": 0, "test": 0}

    for split_name, files in splits.items():
        for img_path in files:
            stem       = img_path.stem                    # filename without extension
            label_path = labels_src / f"{stem}.txt"      # expected YOLO label file

            # Warn if the label file is missing for this image
            if not label_path.exists():
                print(f"[WARNING] No label found for {img_path.name} — skipping.")
                continue

            # Copy image into person_dataset/images/<split>/
            shutil.copy2(img_path, DATASET_DIR / "images" / split_name / img_path.name)

            # Copy label into person_dataset/labels/<split>/
            shutil.copy2(label_path, DATASET_DIR / "labels" / split_name / f"{stem}.txt")

            counts[split_name] += 1

    # ── Print final summary ───────────────────────────────────────────────────
    print("\n[DONE] Dataset split complete!")
    print(f"  Total images processed : {sum(counts.values())} / {total}")
    print(f"  Train (70%)            : {counts['train']} images")
    print(f"  Val   (15%)            : {counts['val']}   images")
    print(f"  Test  (15%)            : {counts['test']}  images")
    print(f"\n  Output directory: {DATASET_DIR.resolve()}")


if __name__ == "__main__":
    main()
