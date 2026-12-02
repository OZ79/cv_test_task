
import argparse
import json
import logging
from pathlib import Path
from typing import Any

import cv2
from tqdm import tqdm


# ============================================================
# PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent

RAW_DIR = ROOT_DIR / "data" / "raw"
FRAMES_DIR = ROOT_DIR / "data" / "frames"
METADATA_DIR = ROOT_DIR / "data" / "metadata"


# ============================================================
# CONFIGURATION
# ============================================================

VIDEOS = {
    "train": [
        "train_A",
        "train_B",
        "train_C",
        "train_D",
    ],
    "eval": [
        "eval",
    ],
}

SAMPLE_FPS = 2.0
IMAGE_FORMAT = "jpg"
JPEG_QUALITY = 95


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
# VIDEO INFORMATION
# ============================================================

def get_video_info(video_path: Path) -> dict[str, Any]:
    """Read basic video metadata."""

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    cap.release()

    if fps <= 0 or frame_count <= 0:
        raise ValueError(f"Invalid video metadata: {video_path}")

    return {
        "video_name": video_path.stem,
        "video_path": str(video_path),
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration_seconds": frame_count / fps,
    }


# ============================================================
# FRAME EXTRACTION
# ============================================================

def extract_frames(
    video_path: Path,
    output_dir: Path,
    sample_fps: float = SAMPLE_FPS,
    image_format: str = IMAGE_FORMAT,
    jpeg_quality: int = JPEG_QUALITY,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Extract frames at the requested sampling FPS."""

    if sample_fps <= 0:
        raise ValueError("sample_fps must be greater than 0")

    image_format = image_format.lower().lstrip(".")

    if image_format not in {"jpg", "png"}:
        raise ValueError("image_format must be 'jpg' or 'png'")

    if not 0 <= jpeg_quality <= 100:
        raise ValueError("jpeg_quality must be between 0 and 100")

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    if overwrite:
        for file in output_dir.iterdir():
            if file.is_file() and file.suffix.lower() in {
                ".jpg", ".jpeg", ".png"
            }:
                file.unlink()

    existing_frames = list(output_dir.glob(f"*.{image_format}"))

    if existing_frames and not overwrite:
        logger.warning(
            "%s already contains frames. Skipping.",
            output_dir,
        )

        return {
            "video_name": video_path.stem,
            "status": "skipped",
            "frames_extracted": len(existing_frames),
            "output_dir": str(output_dir),
        }

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if source_fps <= 0 or total_frames <= 0:
        cap.release()
        raise ValueError(f"Invalid video metadata: {video_path}")

    duration = total_frames / source_fps
    sample_interval = 1.0 / sample_fps

    if image_format == "jpg":
        extension = ".jpg"
        image_params = [
            cv2.IMWRITE_JPEG_QUALITY,
            jpeg_quality,
        ]
    else:
        extension = ".png"
        image_params = [
            cv2.IMWRITE_PNG_COMPRESSION,
            3,
        ]

    video_name = video_path.stem

    extracted_count = 0
    failed_count = 0
    target_time = 0.0

    logger.info("Extracting: %s", video_name)
    logger.info(
        "Source FPS: %.2f | Sampling FPS: %.2f | Duration: %.2fs",
        source_fps,
        sample_fps,
        duration,
    )

    progress = tqdm(
        total=total_frames,
        desc=video_name,
        unit="frame",
    )

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

        if timestamp + 1e-6 >= target_time:

            filename = (
                f"{video_name}_"
                f"{extracted_count:05d}_"
                f"{timestamp:07.3f}s"
                f"{extension}"
            )

            frame_path = output_dir / filename

            success = cv2.imwrite(
                str(frame_path),
                frame,
                image_params,
            )

            if success:
                extracted_count += 1
                target_time = extracted_count * sample_interval
            else:
                failed_count += 1
                logger.error("Cannot save frame: %s", frame_path)

        progress.update(1)

    progress.close()
    cap.release()

    return {
        "video_name": video_name,
        "video_path": str(video_path),
        "status": "success" if failed_count == 0 else "partial",
        "source_fps": source_fps,
        "sample_fps": sample_fps,
        "duration_seconds": duration,
        "total_source_frames": total_frames,
        "frames_extracted": extracted_count,
        "frames_failed": failed_count,
        "output_dir": str(output_dir),
    }


# ============================================================
# PROCESS ALL VIDEOS
# ============================================================

def extract_all_videos(
    overwrite: bool = False,
) -> list[dict[str, Any]]:

    results = []

    for split, video_names in VIDEOS.items():

        logger.info("=" * 60)
        logger.info("Processing: %s", split.upper())
        logger.info("=" * 60)

        for video_name in video_names:

            video_path = (
                RAW_DIR / split / f"{video_name}.mp4"
            )

            output_dir = (
                FRAMES_DIR / split / video_name
            )

            try:
                video_info = get_video_info(video_path)

                logger.info(
                    "%s: %dx%d, %.2f FPS, %.2f seconds",
                    video_name,
                    video_info["width"],
                    video_info["height"],
                    video_info["fps"],
                    video_info["duration_seconds"],
                )

                result = extract_frames(
                    video_path=video_path,
                    output_dir=output_dir,
                    sample_fps=SAMPLE_FPS,
                    image_format=IMAGE_FORMAT,
                    jpeg_quality=JPEG_QUALITY,
                    overwrite=overwrite,
                )

                result["video_info"] = video_info

            except Exception as error:
                logger.exception(
                    "Failed to process %s",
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
# SAVE METADATA
# ============================================================

def save_metadata(results: list[dict[str, Any]]) -> None:

    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    metadata_path = (
        METADATA_DIR / "frame_extraction.json"
    )

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False,
        )

    logger.info("Metadata saved: %s", metadata_path)


# ============================================================
# SUMMARY
# ============================================================

def print_summary(results: list[dict[str, Any]]) -> None:

    logger.info("\n" + "=" * 60)
    logger.info("FRAME EXTRACTION SUMMARY")
    logger.info("=" * 60)

    total_extracted = 0

    for result in results:

        name = result["video_name"]
        status = result["status"]
        count = result.get("frames_extracted", 0)

        total_extracted += count

        logger.info(
            "%-12s | %-10s | %d frames",
            name,
            status.upper(),
            count,
        )

    logger.info("-" * 60)
    logger.info("Total extracted frames: %d", total_extracted)


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Extract frames from aerial vehicle videos."
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite previously extracted frames.",
    )

    args = parser.parse_args()

    results = extract_all_videos(
        overwrite=args.overwrite,
    )

    save_metadata(results)
    print_summary(results)


if __name__ == "__main__":
    main()
