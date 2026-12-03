
from pathlib import Path
import json

import cv2
import torch

from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent

WEIGHTS_PATH = (
    ROOT_DIR / "runs/detect/yolov9t_vehicle_freeze_20261202_225018-2/weights/best.pt"
)

IMAGES_DIR = (
    ROOT_DIR / "data" / "frames" / "eval" / "eval"
)

OUTPUT_DIR = (
    ROOT_DIR / "runs" / "inference"
)

# YOLO inference parameters
IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.7
IOU_THRESHOLD = 0.50

VEHICLE_CLASS_ID = 0

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)


# ============================================================
# LOAD MODEL
# ============================================================

def load_model(weights_path: Path) -> YOLO:
    """
    Loads a complete structurally pruned PyTorch model.

    Supported:
        torch.save(model, path)
        torch.save({"model": model}, path)
        torch.save({"ema": model}, path)

    A state_dict alone cannot reconstruct a structurally
    pruned architecture.
    """

    if not weights_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {weights_path}"
        )

    print(f"Loading model: {weights_path}")

    checkpoint = torch.load(
        weights_path,
        map_location="cpu",
        weights_only=False,
    )

    if isinstance(checkpoint, dict):

        model = checkpoint.get("ema")

        if model is None:
            model = checkpoint.get("model")

        if model is None:
            raise ValueError(
                "Checkpoint does not contain a complete model. "
                "It may contain only state_dict weights."
            )

    else:
        model = checkpoint

    if isinstance(model, YOLO):
        yolo = model

    elif isinstance(model, torch.nn.Module):

        # Wrap the pruned DetectionModel with Ultralytics
        yolo = YOLO("yolov9t.yaml")
        yolo.model = model
        yolo.task = "detect"

    else:
        raise TypeError(
            f"Unsupported checkpoint type: {type(model)}"
        )

    yolo.model.to(DEVICE)
    yolo.model.eval()

    print("Model loaded successfully.")
    print(f"Device: {DEVICE}")

    return yolo


# ============================================================
# INFERENCE
# ============================================================

def run_inference(model: YOLO):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    image_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
    }

    image_paths = sorted(
        path
        for path in IMAGES_DIR.rglob("*")
        if path.suffix.lower() in image_extensions
    )

    if not image_paths:
        raise RuntimeError(
            f"No images found in: {IMAGES_DIR}"
        )

    print(f"\nFound {len(image_paths)} images.")
    print("Starting inference...\n")

    all_results = []

    for image_index, image_path in enumerate(image_paths, start=1):

        print(
            f"[{image_index}/{len(image_paths)}] "
            f"Processing: {image_path.name}"
        )

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"WARNING: Could not read {image_path}")
            continue

        results = model.predict(
            source=image,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE_THRESHOLD,
            iou=IOU_THRESHOLD,
            classes=[VEHICLE_CLASS_ID],
            device=DEVICE,
            verbose=False,
        )

        result = results[0]

        detections = []

        if result.boxes is not None:

            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy()

            for box, confidence, class_id in zip(
                boxes,
                confidences,
                class_ids,
            ):

                detection = {
                    "class_id": int(class_id),
                    "class_name": "vehicle",
                    "confidence": float(confidence),
                    "bbox_xyxy": [
                        round(float(value), 2)
                        for value in box
                    ],
                }

                detections.append(detection)

        # Save annotated image
        annotated_image = result.plot()

        relative_path = image_path.relative_to(IMAGES_DIR)

        output_image_path = (
            OUTPUT_DIR
            / "images"
            / relative_path.parent
            / image_path.name
        )

        output_image_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        cv2.imwrite(
            str(output_image_path),
            annotated_image,
        )

        # Store detections
        image_result = {
            "image": str(relative_path),
            "detections_count": len(detections),
            "detections": detections,
        }

        all_results.append(image_result)

        print(
            f"  Detected vehicles: {len(detections)}"
        )

        for index, detection in enumerate(detections, start=1):

            print(
                f"    Vehicle {index}: "
                f"confidence={detection['confidence']:.3f}, "
                f"bbox={detection['bbox_xyxy']}"
            )

    # ========================================================
    # SAVE JSON
    # ========================================================

    json_path = OUTPUT_DIR / "predictions.json"

    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            all_results,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # ========================================================
    # SAVE TXT
    # ========================================================

    txt_path = OUTPUT_DIR / "predictions.txt"

    with open(
        txt_path,
        "w",
        encoding="utf-8",
    ) as file:

        for image_result in all_results:

            file.write(
                f"Image: {image_result['image']}\n"
            )

            file.write(
                f"Detections: {image_result['detections_count']}\n"
            )

            for detection in image_result["detections"]:

                file.write(
                    f"  class={detection['class_name']} "
                    f"confidence={detection['confidence']:.4f} "
                    f"bbox={detection['bbox_xyxy']}\n"
                )

            file.write("\n")

    print("\n" + "=" * 60)
    print("INFERENCE COMPLETED")
    print("=" * 60)

    print(f"Images processed: {len(all_results)}")
    print(f"JSON saved: {json_path}")
    print(f"TXT saved:  {txt_path}")
    print(f"Annotated images: {OUTPUT_DIR / 'images'}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("YOLO PRUNED MODEL - INFERENCE")
    print("=" * 60)

    print(f"Weights: {WEIGHTS_PATH}")
    print(f"Images:  {IMAGES_DIR}")
    print(f"Device:  {DEVICE}")

    if not IMAGES_DIR.exists():
        raise FileNotFoundError(
            f"Evaluation images directory not found: {IMAGES_DIR}"
        )

    model = load_model(WEIGHTS_PATH)

    run_inference(model)


if __name__ == "__main__":
    main()
