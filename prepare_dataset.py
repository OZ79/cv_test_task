
import logging
import random
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent

FRAMES_DIR = ROOT_DIR / "data" / "frames" / "train"
REVIEWED_DIR = ROOT_DIR / "data" / "annotations" / "reviewed"
OUTPUT_DIR = ROOT_DIR / "data" / "dataset"

# Split by source video to avoid temporal leakage.
TRAIN_VIDEOS = ["train_A", "train_B", "train_C"]
VAL_VIDEOS = ["train_D"]

CLASS_NAMES = {
    0: "vehicle",
}

NUM_CLASSES = len(CLASS_NAMES)

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}

RANDOM_SEED = 42

# If True, remove the old dataset before preparing a new one.
OVERWRITE = True

# If True, fail when an image has no corresponding label file.
# An empty .txt file is valid and means no objects were annotated.
REQUIRE_LABEL_FOR_EVERY_IMAGE = True

# If True, copy only images that have a corresponding label file.
COPY_ONLY_LABELED_IMAGES = True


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
# FILE HELPERS
# ============================================================

def get_images(directory: Path) -> List[Path]:
    """Return sorted image paths from a directory."""

    if not directory.exists():
        return []

    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def get_label_path(
    labels_dir: Path,
    image_path: Path,
) -> Path:
    """Find YOLO label file corresponding to an image."""

    return labels_dir / f"{image_path.stem}.txt"


# ============================================================
# LABEL VALIDATION
# ============================================================

def validate_label_file(
    label_path: Path,
) -> Tuple[bool, Optional[str]]:
    """
    Validate YOLO detection annotation.

    Expected format:
        class_id x_center y_center width height

    Coordinates must be normalized to [0, 1].
    """

    if not label_path.exists():
        return False, "Label file does not exist"

    try:
        with label_path.open("r", encoding="utf-8") as file:
            lines = file.readlines()

    except OSError as error:
        return False, str(error)

    # Empty file is valid: no objects in the image.
    if not lines:
        return True, None

    for line_number, line in enumerate(lines, start=1):
        values = line.strip().split()

        if len(values) != 5:
            return (
                False,
                f"Line {line_number}: expected 5 values, got {len(values)}",
            )

        try:
            class_id = int(values[0])

            x_center = float(values[1])
            y_center = float(values[2])
            width = float(values[3])
            height = float(values[4])

        except ValueError:
            return False, f"Line {line_number}: invalid numeric values"

        if class_id not in CLASS_NAMES:
            return (
                False,
                f"Line {line_number}: unknown class_id {class_id}",
            )

        coordinates = [
            x_center,
            y_center,
            width,
            height,
        ]

        if not all(0.0 <= value <= 1.0 for value in coordinates):
            return (
                False,
                f"Line {line_number}: coordinates must be between 0 and 1",
            )

        if width <= 0 or height <= 0:
            return (
                False,
                f"Line {line_number}: bbox width and height must be positive",
            )

        # Ensure bbox does not extend outside the image.
        x1 = x_center - width / 2
        y1 = y_center - height / 2
        x2 = x_center + width / 2
        y2 = y_center + height / 2

        if (
            x1 < -1e-6
            or y1 < -1e-6
            or x2 > 1.0 + 1e-6
            or y2 > 1.0 + 1e-6
        ):
            return (
                False,
                f"Line {line_number}: bbox extends outside image boundaries",
            )

    return True, None


# ============================================================
# VIDEO VALIDATION
# ============================================================

def validate_video(
    video_name: str,
) -> Tuple[List[Path], List[Path]]:
    """
    Validate images and labels for one source video.

    Returns:
        valid_images, invalid_images
    """

    image_dir = FRAMES_DIR / video_name
    labels_dir = REVIEWED_DIR / video_name / "labels"

    if not image_dir.exists():
        raise FileNotFoundError(
            f"Images directory does not exist: {image_dir}"
        )

    if not labels_dir.exists():
        raise FileNotFoundError(
            f"Labels directory does not exist: {labels_dir}"
        )

    images = get_images(image_dir)

    if not images:
        raise RuntimeError(
            f"No images found for {video_name}: {image_dir}"
        )

    valid_images = []
    invalid_images = []

    for image_path in images:
        label_path = get_label_path(labels_dir, image_path)

        if REQUIRE_LABEL_FOR_EVERY_IMAGE and not label_path.exists():
            invalid_images.append(image_path)
            logger.error(
                "[%s] Missing label: %s",
                video_name,
                label_path.name,
            )
            continue

        if not label_path.exists():
            continue

        is_valid, error = validate_label_file(label_path)

        if not is_valid:
            invalid_images.append(image_path)
            logger.error(
                "[%s] Invalid label %s: %s",
                video_name,
                label_path.name,
                error,
            )
            continue

        valid_images.append(image_path)

    logger.info(
        "%s: %d images, %d valid, %d invalid",
        video_name,
        len(images),
        len(valid_images),
        len(invalid_images),
    )

    return valid_images, invalid_images


# ============================================================
# DATASET PREPARATION
# ============================================================

def prepare_output_directories() -> None:
    """Create or recreate output dataset directories."""

    if OUTPUT_DIR.exists() and OVERWRITE:
        shutil.rmtree(OUTPUT_DIR)

    for split in ["train", "val"]:
        (OUTPUT_DIR / "images" / split).mkdir(
            parents=True,
            exist_ok=True,
        )

        (OUTPUT_DIR / "labels" / split).mkdir(
            parents=True,
            exist_ok=True,
        )


def copy_video_data(
    video_name: str,
    split: str,
    valid_images: List[Path],
) -> int:
    """Copy images and labels into the target split."""

    source_labels_dir = REVIEWED_DIR / video_name / "labels"

    target_images_dir = OUTPUT_DIR / "images" / split
    target_labels_dir = OUTPUT_DIR / "labels" / split

    copied_count = 0

    for image_path in valid_images:
        label_path = get_label_path(
            source_labels_dir,
            image_path,
        )

        if COPY_ONLY_LABELED_IMAGES and not label_path.exists():
            continue

        # Add video name to avoid filename collisions.
        new_name = f"{video_name}_{image_path.name}"
        new_label_name = f"{Path(new_name).stem}.txt"

        shutil.copy2(
            image_path,
            target_images_dir / new_name,
        )

        shutil.copy2(
            label_path,
            target_labels_dir / new_label_name,
        )

        copied_count += 1

    logger.info(
        "%s -> %s: copied %d images",
        video_name,
        split,
        copied_count,
    )

    return copied_count


# ============================================================
# YOLO DATA CONFIG
# ============================================================

def create_data_yaml() -> None:
    """Create Ultralytics data.yaml."""

    yaml_path = OUTPUT_DIR / "data.yaml"

    lines = [
        f"path: {OUTPUT_DIR.as_posix()}",
        "train: images/train",
        "val: images/val",
        "",
        "names:",
    ]

    for class_id, class_name in CLASS_NAMES.items():
        lines.append(f"  {class_id}: {class_name}")

    lines.append("")

    yaml_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    logger.info("Created data.yaml: %s", yaml_path)


# ============================================================
# DATASET SUMMARY
# ============================================================

def print_dataset_summary() -> None:
    """Print dataset statistics."""

    logger.info("=" * 55)
    logger.info("DATASET SUMMARY")
    logger.info("=" * 55)

    total_images = 0
    total_objects = 0

    for split in ["train", "val"]:
        images_dir = OUTPUT_DIR / "images" / split
        labels_dir = OUTPUT_DIR / "labels" / split

        images = get_images(images_dir)

        object_count = 0
        empty_labels = 0

        for image_path in images:
            label_path = labels_dir / f"{image_path.stem}.txt"

            if not label_path.exists():
                continue

            content = label_path.read_text(
                encoding="utf-8"
            ).strip()

            if not content:
                empty_labels += 1
            else:
                object_count += len(content.splitlines())

        total_images += len(images)
        total_objects += object_count

        logger.info(
            "%s: images=%d, objects=%d, empty_labels=%d",
            split,
            len(images),
            object_count,
            empty_labels,
        )

    logger.info("-" * 55)
    logger.info("Total images: %d", total_images)
    logger.info("Total objects: %d", total_objects)
    logger.info("=" * 55)


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    random.seed(RANDOM_SEED)

    logger.info("Starting dataset preparation")

    logger.info("Root directory: %s", ROOT_DIR)
    logger.info("Frames directory: %s", FRAMES_DIR)
    logger.info("Reviewed annotations: %s", REVIEWED_DIR)
    logger.info("Output directory: %s", OUTPUT_DIR)

    # Validate split configuration.
    all_videos = set(TRAIN_VIDEOS + VAL_VIDEOS)

    if len(all_videos) != len(TRAIN_VIDEOS) + len(VAL_VIDEOS):
        raise ValueError(
            "A video cannot belong to both train and val splits"
        )

    # Prepare output folders.
    prepare_output_directories()

    total_copied = 0

    # Process training videos.
    for video_name in TRAIN_VIDEOS:

        valid_images, invalid_images = validate_video(video_name)

        if invalid_images:
            raise RuntimeError(
                f"{video_name} contains {len(invalid_images)} invalid "
                "or missing annotations. Fix them before training."
            )

        total_copied += copy_video_data(
            video_name,
            "train",
            valid_images,
        )

    # Process validation videos.
    for video_name in VAL_VIDEOS:

        valid_images, invalid_images = validate_video(video_name)

        if invalid_images:
            raise RuntimeError(
                f"{video_name} contains {len(invalid_images)} invalid "
                "or missing annotations. Fix them before training."
            )

        total_copied += copy_video_data(
            video_name,
            "val",
            valid_images,
        )

    if total_copied == 0:
        raise RuntimeError("No images were copied to the dataset.")

    # Create YOLO config.
    create_data_yaml()

    # Print statistics.
    print_dataset_summary()

    logger.info("Dataset preparation completed successfully.")


if __name__ == "__main__":
    main()