"""
inference.py
------------
Runs real-time person detection on a live webcam feed using the
trained YOLOv8 model. Press 'q' to quit the window.

Usage:
    python scripts/inference.py
"""

import cv2
from ultralytics import YOLO

# ─── CONFIG ───────────────────────────────────────────────────────────────────
# Path to the best trained weights (generated after running train.py)
WEIGHTS_PATH = "runs/person_detect/weights/best.pt"

# Minimum confidence to show a detection (0.0 - 1.0)
# 0.4 = only show detections the model is at least 40% confident about
CONFIDENCE = 0.4
# ──────────────────────────────────────────────────────────────────────────────


def run_on_webcam():
    """
    Opens the default webcam (device 0) and runs person detection
    on every frame in real time. Annotated frames are displayed in
    a live OpenCV window. Press 'q' to quit cleanly.
    """
    # Load the trained model from the saved weights file
    model = YOLO(WEIGHTS_PATH)

    # cv2.VideoCapture(0) opens the default webcam
    # Use 1, 2, etc. if you have multiple cameras connected
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[ERROR] Could not open webcam. Check if it is connected.")
        return

    print("[INFO] Webcam started. Press 'q' to quit.")

    while True:
        # Read one frame from the webcam
        # ret = True if frame was grabbed successfully, False if camera disconnected
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read frame from webcam.")
            break

        # Run YOLOv8 inference on the current frame
        # verbose=False suppresses per-frame console spam
        results = model.predict(source=frame, conf=CONFIDENCE, verbose=False)

        # results[0].plot() draws bounding boxes, class labels, and confidence %
        # on the frame and returns it as a numpy array ready for display
        annotated_frame = results[0].plot()

        # Count how many persons were detected in this frame
        person_count = len(results[0].boxes)

        # Show count in top-left corner of the window
        cv2.putText(
            annotated_frame,
            f"Persons: {person_count}",
            (15, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0) if person_count > 0 else (0, 0, 255),
            2
        )

        # Display the annotated frame in a named window
        cv2.imshow("Person Detection - YOLOv8 (press q to quit)", annotated_frame)

        # waitKey(1) waits 1ms for a keypress — keeps the video smooth
        # & 0xFF isolates the ASCII byte on systems where waitKey returns extra bits
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("[INFO] Quit signal received.")
            break

    # Always release the webcam and close windows, even if an error occurred
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Webcam closed.")


# ─── Other inference modes (available but not active) ─────────────────────────
# To run on a saved image:
#   results = model.predict(source="path/to/image.jpg", conf=0.4, save=True)
#
# To run on a video file:
#   results = model.predict(source="path/to/video.mp4", conf=0.4, save=True)
#   (Ultralytics saves the annotated video to runs/detect/predict/ automatically)
# ──────────────────────────────────────────────────────────────────────────────


if __name__ == "__main__":
    run_on_webcam()
