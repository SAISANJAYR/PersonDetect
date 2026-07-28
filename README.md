# Custom Person Detection using YOLOv8

A production-ready person detection system built from scratch using **YOLOv8 Nano** (Ultralytics) and a fully self-collected, manually annotated dataset. This project was completed as part of a **Computer Vision Club intake evaluation**.

---

## Project Overview

**Problem:** Detect the presence and location of persons in images, videos, and live webcam feeds using a custom-trained object detection model.

**Approach:** The complete ML pipeline was built from scratch — data collection → manual annotation → YOLO dataset preparation → transfer learning → evaluation → inference — without using any pre-made or public datasets (no Roboflow, Kaggle, or COCO subsets).

---

## Dataset Collection & Annotation

### Collection
Images were self-collected using a **phone/webcam** in various real-world conditions:
- Different distances (close-up to far)
- Different backgrounds (indoors, outdoors)
- Different lighting conditions (natural, artificial, low-light)
- Different poses and orientations

### Annotation
Bounding boxes were manually drawn using **Label Studio** (an open-source annotation tool available at [labelstud.io](https://labelstud.io/)). Each person in every image was annotated with a tight bounding box.

### YOLO Label Format
Each image has a matching `.txt` file containing one line per detected object:

```
<class_id> <x_center> <y_center> <width> <height>
```

All four coordinates are **normalized** between 0.0 and 1.0 relative to image width/height. Example:

```
0 0.5748 0.7338 0.1943 0.4705
```

This means: class 0 (person), centered at 57.5% across and 73.4% down the image, with a bounding box 19.4% wide and 47% tall.

---

## Dataset Split — Why 70 / 15 / 15?

| Split | Ratio | Purpose |
|-------|-------|---------|
| **Train** | 70% | Used to update model weights during gradient descent |
| **Val** | 15% | Monitored during training to select the best epoch (not used for gradient updates) |
| **Test** | 15% | Held out completely — evaluated only once after training to give an honest, unbiased performance estimate |

**Why a separate test split?**  
The validation split influences training indirectly (via early stopping and best-model selection). Evaluating on it would give an optimistic/biased result. The test split was never seen by the model during training or selection — so its metrics represent true real-world generalization.

---

## Model Architecture

- **Model:** YOLOv8 Nano (`yolov8n.pt`)
- **Training method:** Transfer learning from COCO-pretrained weights
- **Why Nano?** The smallest YOLOv8 variant — fewer parameters mean less risk of overfitting on a small custom dataset (~100 images). It also trains significantly faster on CPU.
- **Why transfer learning?** Starting from COCO-pretrained weights (which already know edges, shapes, and even the "person" class in a general context) lets the model converge quickly with far fewer training images than training from random weights.

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Base model | yolov8n.pt (COCO pretrained) |
| Epochs (max) | 50 |
| Image size | 640 × 640 px |
| Batch size | 8 |
| Early stopping patience | 15 epochs |
| Optimizer | Auto (AdamW) |
| Device | Auto (GPU if available, else CPU) |

---

## Results & Metrics

> These placeholders should be filled in after running `python scripts/evaluate.py`

### Validation Split

| Metric | Score |
|--------|-------|
| mAP50 | [FILL IN AFTER TRAINING] |
| mAP50-95 | [FILL IN AFTER TRAINING] |

### Test Split (unbiased, held-out)

| Metric | Score |
|--------|-------|
| mAP50 | [FILL IN AFTER TRAINING] |
| mAP50-95 | [FILL IN AFTER TRAINING] |

---

## Challenges Faced

| Challenge | How It Was Solved |
|-----------|-------------------|
| **Small dataset size (~100 images)** | With only 100 images, the model risked memorizing the training set (overfitting) instead of generalizing. To counter this, I relied on **YOLO's built-in mosaic, color-jitter (HSV), and geometric augmentations** (rotation, shear, perspective, copy-paste) to increase effective data diversity. These are applied on-the-fly per batch — so each epoch the model sees slightly different versions of the same images, effectively multiplying the training variety without collecting new data. Parameters were tuned slightly above YOLO's defaults to maximize diversity while keeping images realistic enough to learn from. |
| **Annotation consistency** | [FILL IN — e.g. ensuring tight, consistent bounding boxes around all persons, not cutting off heads or feet] |
| **Lighting and background variation** | [FILL IN — e.g. images captured indoors and outdoors at different times of day created inconsistent appearance; HSV augmentation helped the model adapt] |
| **Python version compatibility** | Running Python 3.14 caused import errors in several dependencies (`pkgutil.find_loader` was removed). Switched to Python 3.12 which has full compatibility with ultralytics, opencv, and Label Studio. |

---

## Project Structure

```
person-detection-yolo/
├── mock_data/                  # Source annotated data — read-only, never modified
│   ├── images/
│   ├── labels/
│   └── classes.txt
├── person_dataset/             # Generated by split_dataset.py
│   ├── images/{train,val,test}/
│   └── labels/{train,val,test}/
├── scripts/
│   ├── split_dataset.py        # Splits mock_data → person_dataset (70/15/15)
│   ├── train.py                # Fine-tunes YOLOv8n on person_dataset
│   ├── evaluate.py             # Evaluates on val and test splits
│   └── inference.py            # Image / video / webcam inference
├── test_media/                 # Add your own fresh test images/videos here
├── runs/                       # Auto-generated by YOLO during training
├── data.yaml                   # YOLO dataset config
├── requirements.txt
└── README.md
```

---

## How to Reproduce

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/person-detection-yolo.git
cd person-detection-yolo
```

### 2. Set up environment (Python 3.10+ recommended)
```bash
pip install -r requirements.txt
```

### 3. Split the dataset
```bash
python scripts/split_dataset.py
```
This creates `person_dataset/` with `train/`, `val/`, and `test/` subfolders.

### 4. Train the model
```bash
python scripts/train.py
```
Training output and weights are saved to `runs/detect/person_detector/`.

### 5. Evaluate on val and test
```bash
python scripts/evaluate.py
```
Prints mAP50 and mAP50-95 for both splits side by side.

### 6. Run inference
```bash
python scripts/inference.py
```
Edit the `__main__` block inside `inference.py` to choose between image, video, or webcam mode.

**Quick examples:**
```python
# In scripts/inference.py __main__ block:
run_on_image("test_media/")           # detect on all images in test_media/
run_on_video("test_media/video.mp4")  # detect on a video file
run_on_webcam()                        # live webcam detection
```

---

## Note on Large Files

`person_dataset/` (images) and `runs/detect/person_detector/weights/best.pt` (trained model) may be too large to push directly to GitHub (GitHub has a 100 MB per-file limit). If so:

- Upload the dataset and weights to **Google Drive** or **Hugging Face** and link them in this README.
- Add only the `data.yaml`, scripts, and documentation to the GitHub repository.

---

## Credits & License

**Author:** [Your Name]  
**Institution:** [Your College / University]  
**Project Type:** Computer Vision Club Intake Assignment  
**Tools Used:** Python 3.10, YOLOv8 (Ultralytics), OpenCV, Label Studio  

This project is for **educational purposes** only. All training images were self-collected. No public datasets were used.
