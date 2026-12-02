
from pathlib import Path

import torch
from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent

WEIGHTS_PATH = (
    ROOT_DIR
    / "runs/detect/yolov9t_vehicle_freeze_20261202_183005-2/weights/best.pt"
)

VIDEO_PATH = (
    ROOT_DIR
    / "data/raw/eval/eval.mp4"
)

OUTPUT_DIR = ROOT_DIR / "runs" / "video_predictions"

IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.6
IOU_THRESHOLD = 0.70

VEHICLE_CLASS_ID = 0

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("YOLO VIDEO INFERENCE")
    print("=" * 70)

    print(f"Weights: {WEIGHTS_PATH}")
    print(f"Video:   {VIDEO_PATH}")
    print(f"Device:  {DEVICE}")

    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {WEIGHTS_PATH}"
        )

    if not VIDEO_PATH.exists():
        raise FileNotFoundError(
            f"Video not found: {VIDEO_PATH}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Load trained model
    print("\nLoading model...")

    model = YOLO(str(WEIGHTS_PATH))

    print("Model loaded successfully.")

    # Run inference
    print("\nRunning inference...")

    results = model.predict(
        source=str(VIDEO_PATH),
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE_THRESHOLD,
        iou=IOU_THRESHOLD,
        classes=[VEHICLE_CLASS_ID],
        device=DEVICE,
        save=True,
        project=str(OUTPUT_DIR),
        name="eval",
        exist_ok=True,
        show=False,
        verbose=True,
    )

    print("\nInference completed.")

    print(f"Output directory: {OUTPUT_DIR / 'eval'}")


if __name__ == "__main__":
    main()
