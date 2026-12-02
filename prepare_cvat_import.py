import argparse
import logging
import zipfile

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent

FRAMES_DIR = ROOT_DIR / "data" / "frames" / "train"
LABELS_DIR = (
    ROOT_DIR
    / "data"
    / "annotations"
    / "candidates"
    / "labels"
)

OUTPUT_DIR = ROOT_DIR / "data" / "annotations" / "cvat_import"

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


def prepare_cvat_archive(video_name: str) -> Path:
    """
    Create an Ultralytics YOLO Detection archive
    for importing annotations into CVAT.
    """

    image_dir = FRAMES_DIR / video_name
    label_dir = LABELS_DIR / video_name

    if not image_dir.exists():
        raise FileNotFoundError(image_dir)

    if not label_dir.exists():
        raise FileNotFoundError(label_dir)

    images = sorted(
        path
        for path in image_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not images:
        raise RuntimeError("No images found.")

    # Validate that every image has a corresponding label.
    missing_labels = [
        image.stem
        for image in images
        if not (label_dir / f"{image.stem}.txt").exists()
    ]

    if missing_labels:
        raise RuntimeError(
            f"Missing {len(missing_labels)} label files. "
            f"Examples: {missing_labels[:5]}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    archive_path = (
        OUTPUT_DIR / f"{video_name}_cvat.zip"
    )

    with zipfile.ZipFile(
        archive_path,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:

        # data.yaml
        data_yaml = """path: ./
train: train.txt

names:
  0: vehicle
"""

        archive.writestr(
            "data.yaml",
            data_yaml,
        )

        # train.txt
        train_list = "\n".join(
            f"images/train/{image.name}"
            for image in images
        )

        archive.writestr(
            "train.txt",
            train_list + "\n",
        )

        # Add images and corresponding labels.
        for image in images:

            label = label_dir / f"{image.stem}.txt"

            archive.write(
                image,
                f"images/train/{image.name}",
            )

            archive.write(
                label,
                f"labels/train/{label.name}",
            )

    logger.info("Archive created: %s", archive_path)
    logger.info("Images: %d", len(images))
    logger.info("Labels: %d", len(images))

    return archive_path


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--video",
        type=str,
        required=True,
        choices=[
            "train_A",
            "train_B",
            "train_C",
            "train_D",
        ],
    )

    args = parser.parse_args()

    prepare_cvat_archive(args.video)


if __name__ == "__main__":
    main()