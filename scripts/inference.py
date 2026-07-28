"""
inference.py
------------
Runs person detection using the trained YOLOv8 model in three modes:
    1. run_on_image(path)  — single image or folder of images
    2. run_on_video(path)  — MP4/AVI video file
    3. run_on_webcam()     — live webcam feed (press 'q' to quit)

Usage:
    python scripts/inference.py
    (Edit the __main__ block at the bottom to choose your mode)
"""

import cv2
from pathlib import Path
from ultralytics import YOLO

# ─── CONFIG ───────────────────────────────────────────────────────────────────
# Path to the best trained weights
WEIGHTS_PATH = "runs/detect/person_detector/weights/best.pt"

# Minimum confidence score to show a detection (0.0 - 1.0)
# Lower = more detections (but more false positives)
# Higher = fewer detections (but more precise)
CONFIDENCE = 0.4
# ──────────────────────────────────────────────────────────────────────────────


def run_on_image(path):
    """
    Run person detection on a single image file or a folder of images.
    Annotated results are saved automatically by Ultralytics into runs/detect/.

    Args:
        path (str): Path to an image file or a directory containing images.
    """
    # Load the trained model
    model = YOLO(WEIGHTS_PATH)

    print(f"[INFO] Running inference on image(s): {path}")

    # model.predict saves annotated images to runs/detect/predict*/
    results = model.predict(
        source = path,
        conf   = CONFIDENCE,
        save   = True,          # saves annotated copy of the image
    )

    # Print a summary of detections for each image
    for r in results:
        count = len(r.boxes)
        print(f"  -> {Path(r.path).name}: {count} person(s) detected")

    print("[INFO] Annotated results saved to runs/detect/")


def run_on_video(path):
    """
    Run person detection on a video file.
    Annotated video is saved automatically by Ultralytics into runs/detect/.

    Args:
        path (str): Path to a video file (.mp4, .avi, etc.)
    """
    # Load the trained model
    model = YOLO(WEIGHTS_PATH)

    print(f"[INFO] Running inference on video: {path}")

    # Ultralytics handles video frame-by-frame internally when given a video path
    model.predict(
        source = path,
        conf   = CONFIDENCE,
        save   = True,          # saves the annotated video to runs/detect/
    )

    print("[INFO] Annotated video saved to runs/detect/")


def run_on_webcam():
    """
    Run real-time person detection on the default webcam (device index 0).
    Draws bounding boxes on each frame using results[0].plot().
    Press 'q' to quit the live window.
    """
    # Load the trained model
    model = YOLO(WEIGHTS_PATH)

    # Open the default webcam (index 0)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[ERROR] Could not open webcam. Check if it is connected.")
        return

    print("[INFO] Webcam started. Press 'q' to quit.")

    while True:
        # Read one frame from the webcam
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read frame from webcam.")
            break

        # Run YOLOv8 inference on the current frame
        # verbose=False suppresses per-frame console output
        results = model.predict(source=frame, conf=CONFIDENCE, verbose=False)

        # results[0].plot() returns the frame with bounding boxes + labels drawn
        annotated_frame = results[0].plot()

        # Show the annotated frame in a live window
        cv2.imshow("Person Detection - YOLOv8 (press q to quit)", annotated_frame)

        # Exit cleanly when 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("[INFO] Quit signal received.")
            break

    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Webcam closed.")


# ─── EXAMPLE USAGE ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # ── Mode 1: Single image (or folder of images) ────────────────────────────
    # Change the path below to any image file or folder you want to test.
    run_on_image("test_media/")

    # ── Mode 2: Video file ────────────────────────────────────────────────────
    # Uncomment and set path to a real video file to use this mode.
    # run_on_video("test_media/sample_video.mp4")

    # ── Mode 3: Live webcam ───────────────────────────────────────────────────
    # Uncomment to run live detection on your default webcam.
    # run_on_webcam()
