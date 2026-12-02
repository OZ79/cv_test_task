
import argparse
import json
import logging
from pathlib import Path
from typing import Any, Optional, Tuple

import cv2
from tqdm import tqdm
from ultralytics import YOLO


# ============================================================
# PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent

FRAMES_DIR = ROOT_DIR / "data" / "frames"
ANNOTATIONS_DIR = ROOT_DIR / "data" / "annotations" / "candidates"

LABELS_DIR = ANNOTATIONS_DIR / "labels"
PREVIEWS_DIR = ANNOTATIONS_DIR / "previews"
METADATA_DIR = ANNOTATIONS_DIR / "metadata"


# ============================================================
# CONFIGURATION
# ============================================================

# Training videos only.
# Evaluation video must not be used for pseudo-labeling.
TRAIN_VIDEOS = [
    "train_A",
    "train_B",
    "train_C",
    "train_D",
]

# COCO class IDs:
# 2 = car
# 3 = motorcycle
# 5 = bus
# 7 = truck
COCO_VEHICLE_CLASS_IDS = [2, 3, 5, 7]

# Our custom dataset has only one class.
TARGET_CLASS_ID = 0
TARGET_CLASS_NAME = "vehicle"

# Teacher model.
DEFAULT_MODEL = "yolov9e.pt"

# Prediction parameters.
DEFAULT_CONFIDENCE = 0.20
DEFAULT_IOU = 0.50
DEFAULT_IMAGE_SIZE = 1280

# Preview settings.
BOX_COLOR = (0, 255, 0)  # Green, BGR
TEXT_COLOR = (255, 255, 255)
BOX_THICKNESS = 2

# Supported image formats.
IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)

logger = logging.getLogger(__name__)


# ============================================================
# DIRECTORY HELPERS
# ============================================================

def get_image_paths(video_name: str) -> list[Path]:
    """Return sorted image paths for a training video."""

    image_dir = FRAMES_DIR / "train" / video_name

    if not image_dir.exists():
        raise FileNotFoundError(
            f"Frame directory not found: {image_dir}"
        )

    image_paths = [
        path
        for path in image_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    return sorted(image_paths)


def create_output_directories(video_name: str) -> dict[str, Path]:
    """Create directories for labels, previews and metadata."""

    paths = {
        "labels": LABELS_DIR / video_name,
        "previews": PREVIEWS_DIR / video_name,
        "metadata": METADATA_DIR,
    }

    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)

    return paths


# ============================================================
# MODEL
# ============================================================

def load_model(model_path: str) -> YOLO:
    """Load pretrained YOLO teacher model."""

    logger.info("Loading YOLO model: %s", model_path)

    model = YOLO(model_path)

    logger.info("Model loaded successfully.")

    return model


# ============================================================
# YOLO LABEL CONVERSION
# ============================================================

def convert_box_to_yolo(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    image_width: int,
    image_height: int,
) -> Optional[Tuple[float, float, float, float]]:
    """
    Convert pixel xyxy coordinates to normalized YOLO xywh.

    YOLO format:
        class_id x_center y_center width height
    """

    # Clip coordinates to image boundaries.
    x1 = max(0.0, min(x1, float(image_width)))
    y1 = max(0.0, min(y1, float(image_height)))
    x2 = max(0.0, min(x2, float(image_width)))
    y2 = max(0.0, min(y2, float(image_height)))

    box_width = x2 - x1
    box_height = y2 - y1

    if box_width <= 0 or box_height <= 0:
        return None

    x_center = (x1 + x2) / 2.0
    y_center = (y1 + y2) / 2.0

    # Normalize coordinates to [0, 1].
    x_center /= image_width
    y_center /= image_height

    box_width /= image_width
    box_height /= image_height

    return (
        x_center,
        y_center,
        box_width,
        box_height,
    )


# ============================================================
# DETECTION EXTRACTION
# ============================================================

def extract_vehicle_detections(
    result: Any,
    image_width: int,
    image_height: int,
) -> list[dict[str, Any]]:
    """
    Extract vehicle detections from YOLO Results.

    All COCO vehicle classes are mapped to target class 0.
    """

    detections = []

    if result.boxes is None:
        return detections

    boxes = result.boxes.xyxy.cpu().numpy()
    confidences = result.boxes.conf.cpu().numpy()
    class_ids = result.boxes.cls.cpu().numpy().astype(int)

    for box, confidence, class_id in zip(
        boxes,
        confidences,
        class_ids,
    ):

        # Keep only vehicle classes.
        if class_id not in COCO_VEHICLE_CLASS_IDS:
            continue

        x1, y1, x2, y2 = map(float, box)

        yolo_box = convert_box_to_yolo(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            image_width=image_width,
            image_height=image_height,
        )

        if yolo_box is None:
            continue

        x_center, y_center, width, height = yolo_box

        detections.append({
            "class_id": TARGET_CLASS_ID,
            "class_name": TARGET_CLASS_NAME,
            "source_class_id": int(class_id),
            "source_class_name": result.names[int(class_id)],
            "confidence": float(confidence),
            "bbox_xyxy": [
                x1,
                y1,
                x2,
                y2,
            ],
            "bbox_yolo": [
                x_center,
                y_center,
                width,
                height,
            ],
        })

    return detections


# ============================================================
# SAVE YOLO LABELS
# ============================================================

def save_yolo_labels(
    detections: list[dict[str, Any]],
    label_path: Path,
) -> None:
    """
    Save detections in YOLO txt format.

    Each line:
        class_id x_center y_center width height

    Empty file means no vehicles were detected by the teacher.
    It does NOT guarantee that the image contains no vehicles.
    """

    with open(label_path, "w", encoding="utf-8") as file:

        for detection in detections:

            x_center, y_center, width, height = (
                detection["bbox_yolo"]
            )

            line = (
                f'{TARGET_CLASS_ID} '
                f'{x_center:.6f} '
                f'{y_center:.6f} '
                f'{width:.6f} '
                f'{height:.6f}\n'
            )

            file.write(line)


# ============================================================
# DRAW PREVIEW
# ============================================================

def draw_detections(
    image,
    detections: list[dict[str, Any]],
):
    """
    Draw only filtered vehicle detections.

    We do not use result.plot() because it would also display
    other COCO classes that are not part of our dataset.
    """

    preview = image.copy()

    for detection in detections:

        x1, y1, x2, y2 = map(
            int,
            detection["bbox_xyxy"],
        )

        confidence = detection["confidence"]

        cv2.rectangle(
            preview,
            (x1, y1),
            (x2, y2),
            BOX_COLOR,
            BOX_THICKNESS,
        )

        label = (
            f"{TARGET_CLASS_NAME} "
            f"{confidence:.2f}"
        )

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1

        (text_width, text_height), baseline = (
            cv2.getTextSize(
                label,
                font,
                font_scale,
                thickness,
            )
        )

        # Place label above the bounding box if possible.
        label_y = max(y1, text_height + 8)

        cv2.rectangle(
            preview,
            (x1, label_y - text_height - 8),
            (x1 + text_width + 6, label_y + baseline - 4),
            BOX_COLOR,
            cv2.FILLED,
        )

        cv2.putText(
            preview,
            label,
            (x1 + 3, label_y - 5),
            font,
            font_scale,
            TEXT_COLOR,
            thickness,
            cv2.LINE_AA,
        )

    return preview


# ============================================================
# PROCESS ONE IMAGE
# ============================================================

def annotate_image(
    model: YOLO,
    image_path: Path,
    label_path: Path,
    preview_path: Path,
    confidence: float,
    iou: float,
    image_size: int,
    device: Optional[str] = None,
) -> dict[str, Any]:
    """Run YOLO inference and save candidate annotations."""

    image = cv2.imread(str(image_path))

    if image is None:
        raise RuntimeError(
            f"Cannot read image: {image_path}"
        )

    image_height, image_width = image.shape[:2]

    predict_kwargs = {
        "source": image,
        "conf": confidence,
        "iou": iou,
        "imgsz": image_size,
        "classes": COCO_VEHICLE_CLASS_IDS,
        "verbose": False,
    }

    if device is not None:
        predict_kwargs["device"] = device

    results = model.predict(**predict_kwargs)

    if not results:
        detections = []
    else:
        detections = extract_vehicle_detections(
            result=results[0],
            image_width=image_width,
            image_height=image_height,
        )

    # Save labels, including empty labels.
    save_yolo_labels(
        detections=detections,
        label_path=label_path,
    )

    # Draw only vehicle detections.
    preview = draw_detections(
        image=image,
        detections=detections,
    )

    if not cv2.imwrite(str(preview_path), preview):
        raise RuntimeError(
            f"Cannot save preview: {preview_path}"
        )

    return {
        "image_name": image_path.name,
        "image_path": str(image_path),
        "label_path": str(label_path),
        "preview_path": str(preview_path),
        "image_width": image_width,
        "image_height": image_height,
        "num_detections": len(detections),
        "detections": detections,
    }


# ============================================================
# PROCESS ONE VIDEO
# ============================================================

def annotate_video(
    model: YOLO,
    video_name: str,
    confidence: float,
    iou: float,
    image_size: int,
    device: Optional[str] = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Annotate all extracted frames from one training video."""

    logger.info("=" * 60)
    logger.info("Annotating video: %s", video_name)
    logger.info("=" * 60)

    image_paths = get_image_paths(video_name)

    if not image_paths:
        raise RuntimeError(
            f"No images found for {video_name}"
        )

    output_dirs = create_output_directories(video_name)

    label_dir = output_dirs["labels"]
    preview_dir = output_dirs["previews"]

    # Skip completed videos unless overwrite is requested.
    if not overwrite:
        existing_labels = list(label_dir.glob("*.txt"))

        if len(existing_labels) == len(image_paths):
            logger.warning(
                "%s already has labels for all images. Skipping.",
                video_name,
            )

            return {
                "video_name": video_name,
                "status": "skipped",
                "num_images": len(image_paths),
                "num_detections": None,
            }

    image_results = []

    total_detections = 0
    empty_images = 0
    failed_images = 0

    progress = tqdm(
        image_paths,
        desc=f"Annotating {video_name}",
        unit="image",
    )

    for image_path in progress:

        label_path = (
            label_dir / f"{image_path.stem}.txt"
        )

        preview_path = (
            preview_dir / f"{image_path.stem}.jpg"
        )

        try:
            result = annotate_image(
                model=model,
                image_path=image_path,
                label_path=label_path,
                preview_path=preview_path,
                confidence=confidence,
                iou=iou,
                image_size=image_size,
                device=device,
            )

            image_results.append(result)

            num_detections = result["num_detections"]

            total_detections += num_detections

            if num_detections == 0:
                empty_images += 1

            progress.set_postfix(
                detections=total_detections,
                current=num_detections,
            )

        except Exception as error:
            failed_images += 1

            logger.exception(
                "Failed to annotate image: %s",
                image_path,
            )

    summary = {
        "video_name": video_name,
        "status": "success" if failed_images == 0 else "partial",
        "model": DEFAULT_MODEL,
        "confidence_threshold": confidence,
        "iou_threshold": iou,
        "image_size": image_size,
        "target_class": TARGET_CLASS_NAME,
        "source_classes": COCO_VEHICLE_CLASS_IDS,
        "num_images": len(image_paths),
        "num_successfully_processed": len(image_results),
        "num_failed_images": failed_images,
        "num_empty_images": empty_images,
        "num_detections": total_detections,
        "average_detections_per_image": (
            total_detections / len(image_results)
            if image_results else 0.0
        ),
        "images": image_results,
    }

    metadata_path = (
        METADATA_DIR / f"{video_name}.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False,
        )

    logger.info(
        "%s finished: %d detections across %d images",
        video_name,
        total_detections,
        len(image_results),
    )

    logger.info(
        "Empty images: %d | Failed images: %d",
        empty_images,
        failed_images,
    )

    return summary


# ============================================================
# PROCESS ALL TRAINING VIDEOS
# ============================================================

def annotate_all_videos(
    model: YOLO,
    confidence: float,
    iou: float,
    image_size: int,
    device: Optional[str] = None,
    overwrite: bool = False,
) -> list[dict[str, Any]]:

    results = []

    for video_name in TRAIN_VIDEOS:

        try:
            result = annotate_video(
                model=model,
                video_name=video_name,
                confidence=confidence,
                iou=iou,
                image_size=image_size,
                device=device,
                overwrite=overwrite,
            )

        except Exception as error:

            logger.exception(
                "Failed to annotate video: %s",
                video_name,
            )

            result = {
                "video_name": video_name,
                "status": "failed",
                "error": str(error),
            }

        results.append(result)

    return results


# ============================================================
# GLOBAL SUMMARY
# ============================================================

def print_summary(
    results: list[dict[str, Any]],
) -> None:

    logger.info("\n" + "=" * 70)
    logger.info("AUTO ANNOTATION SUMMARY")
    logger.info("=" * 70)

    total_images = 0
    total_detections = 0

    for result in results:

        video_name = result["video_name"]
        status = result["status"]

        images = result.get(
            "num_successfully_processed",
            0,
        )

        detections = result.get(
            "num_detections",
            0,
        )

        if detections is not None:
            total_images += images
            total_detections += detections

        logger.info(
            "%-12s | %-10s | Images: %-5s | Detections: %s",
            video_name,
            status.upper(),
            images,
            detections,
        )

    logger.info("-" * 70)
    logger.info("Total processed images: %d", total_images)
    logger.info("Total vehicle detections: %d", total_detections)


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Automatically annotate vehicle images with YOLO."
    )

    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="YOLO model path or pretrained model name.",
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONFIDENCE,
        help="Confidence threshold.",
    )

    parser.add_argument(
        "--iou",
        type=float,
        default=DEFAULT_IOU,
        help="NMS IoU threshold.",
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMAGE_SIZE,
        help="Inference image size.",
    )

    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Inference device, e.g. cpu, mps, 0.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing candidate annotations.",
    )

    args = parser.parse_args()

    if not 0 < args.conf < 1:
        parser.error("--conf must be between 0 and 1")

    if not 0 < args.iou < 1:
        parser.error("--iou must be between 0 and 1")

    if args.imgsz <= 0:
        parser.error("--imgsz must be positive")

    # Create output directories.
    for directory in [
        LABELS_DIR,
        PREVIEWS_DIR,
        METADATA_DIR,
    ]:
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    # Load teacher model once.
    model = load_model(args.model)

    # Annotate training videos only.
    results = annotate_all_videos(
        model=model,
        confidence=args.conf,
        iou=args.iou,
        image_size=args.imgsz,
        device=args.device,
        overwrite=args.overwrite,
    )

    print_summary(results)


if __name__ == "__main__":
    main()