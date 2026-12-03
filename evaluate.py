
from pathlib import Path
import csv
import json

import cv2
import numpy as np
import torch

from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent

#WEIGHTS_PATH = (
#    ROOT_DIR
#    / "runs/detect/yolov9t_vehicle_freeze_20261202_183005-2/weights/best.pt"
#

WEIGHTS_PATH = (
    ROOT_DIR / "runs/detect/yolov9t_vehicle_freeze_20261202_225018-2/weights/best.pt"
)

IMAGES_DIR = ROOT_DIR / "data" / "dataset" / "images" / "val"
LABELS_DIR = ROOT_DIR / "data" / "dataset" / "labels" / "val"

OUTPUT_DIR = ROOT_DIR / "runs" / "val_evaluation"

# Annotated images output directory
ANNOTATED_DIR = OUTPUT_DIR / "annotated"

# Inference
IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.1
AP_CONFIDENCE_THRESHOLD = 0.001
IOU_THRESHOLD = 0.50
NMS_IOU_THRESHOLD = 0.70

# Frame extraction frequency
SAMPLE_FPS = 1.0

# Distance estimation assumptions
HORIZONTAL_FOV_DEGREES = 90.0
AVERAGE_VEHICLE_LENGTH_METERS = 4.5

# Dataset
VEHICLE_CLASS_ID = 0

DISTANCE_BANDS = {
    "0-200m": (0.0, 200.0),
    "200-400m": (200.0, 400.0),
}

# Drawing configuration
DRAW_GROUND_TRUTH = True
DRAW_CONFIDENCE = True
DRAW_DISTANCE = True

BOX_THICKNESS = 2
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.45
FONT_THICKNESS = 1

# OpenCV uses BGR colors
COLOR_TP = (0, 200, 0)       # Green
COLOR_FP = (0, 0, 255)       # Red
COLOR_FN = (255, 100, 0)     # Blue
COLOR_TEXT_BG = (30, 30, 30)
COLOR_TEXT = (255, 255, 255)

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
    Supports a complete model saved with:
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

    print(f"Loading checkpoint: {weights_path}")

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
# DISTANCE ESTIMATION
# ============================================================

def estimate_distance(
    bbox_width: float,
    image_width: int,
) -> float:
    """
    Pinhole camera approximation:

        distance = focal_length_px * vehicle_length_m
                   / bbox_width_px

        focal_length_px =
            image_width_px / (2 * tan(FOV / 2))
    """

    if bbox_width <= 0:
        return float("inf")

    focal_length = (
        image_width
        / (
            2.0
            * np.tan(
                np.radians(HORIZONTAL_FOV_DEGREES) / 2.0
            )
        )
    )

    return float(
        focal_length
        * AVERAGE_VEHICLE_LENGTH_METERS
        / bbox_width
    )


def get_distance_band(distance: float):
    for band, (minimum, maximum) in DISTANCE_BANDS.items():
        if minimum <= distance < maximum:
            return band

    return None


def get_bbox_distance_band(box, image_width):
    bbox_width = box[2] - box[0]

    distance = estimate_distance(
        bbox_width,
        image_width,
    )

    return get_distance_band(distance)


# ============================================================
# DRAWING HELPERS
# ============================================================

def draw_label(
    image,
    text,
    x,
    y,
    color,
):
    """
    Draw readable text with a filled background.
    """

    (text_width, text_height), baseline = cv2.getTextSize(
        text,
        FONT,
        FONT_SCALE,
        FONT_THICKNESS,
    )

    image_height, image_width = image.shape[:2]

    x = max(0, min(int(x), image_width - text_width - 6))
    y = max(text_height + 6, min(int(y), image_height - baseline - 2))

    cv2.rectangle(
        image,
        (x, y - text_height - 6),
        (x + text_width + 6, y + baseline),
        color,
        thickness=-1,
    )

    cv2.putText(
        image,
        text,
        (x + 3, y - 3),
        FONT,
        FONT_SCALE,
        COLOR_TEXT,
        FONT_THICKNESS,
        cv2.LINE_AA,
    )


def draw_bbox(
    image,
    box,
    color,
    label,
    thickness=BOX_THICKNESS,
):
    """
    Draw one bounding box and its label.
    """

    x1, y1, x2, y2 = map(int, box)

    height, width = image.shape[:2]

    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width - 1))
    y2 = max(0, min(y2, height - 1))

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        color,
        thickness,
    )

    draw_label(
        image,
        label,
        x1,
        y1 - 5,
        color,
    )


def save_annotated_image(
    image,
    image_path,
    relative_path,
    predictions,
    ground_truth,
    matches,
    unmatched_gt,
):
    """
    Draw:
        Green: TP predictions
        Red:   FP predictions
        Blue:  FN ground-truth boxes

    Save the annotated image preserving the original
    directory structure.
    """

    annotated = image.copy()

    image_height, image_width = annotated.shape[:2]

    # --------------------------------------------------------
    # Draw predictions
    # --------------------------------------------------------

    for prediction_index, prediction in enumerate(predictions):

        box = prediction["box"]
        confidence = prediction["confidence"]

        is_tp = prediction_index in matches

        if is_tp:
            color = COLOR_TP
            status = "TP"
        else:
            color = COLOR_FP
            status = "FP"

        label_parts = ["vehicle", status]

        if DRAW_CONFIDENCE:
            label_parts.append(
                f"{confidence:.2f}"
            )

        if DRAW_DISTANCE:
            distance = estimate_distance(
                box[2] - box[0],
                image_width,
            )

            if np.isfinite(distance):
                label_parts.append(
                    f"{distance:.0f}m"
                )

        label = " | ".join(label_parts)

        draw_bbox(
            annotated,
            box,
            color,
            label,
        )

    # --------------------------------------------------------
    # Draw missed ground-truth objects
    # --------------------------------------------------------

    if DRAW_GROUND_TRUTH:

        for gt_index in unmatched_gt:

            gt_box = ground_truth[gt_index]

            distance = estimate_distance(
                gt_box[2] - gt_box[0],
                image_width,
            )

            label = "GT | FN"

            if DRAW_DISTANCE and np.isfinite(distance):
                label += f" | {distance:.0f}m"

            draw_bbox(
                annotated,
                gt_box,
                COLOR_FN,
                label,
                thickness=2,
            )

    # --------------------------------------------------------
    # Add image information
    # --------------------------------------------------------

    info_text = (
        f"Image: {image_path.name} | "
        f"Predictions: {len(predictions)} | "
        f"TP: {len(matches)} | "
        f"FN: {len(unmatched_gt)}"
    )

    cv2.putText(
        annotated,
        info_text,
        (10, 25),
        FONT,
        0.55,
        COLOR_TEXT,
        2,
        cv2.LINE_AA,
    )

    # --------------------------------------------------------
    # Save image
    # --------------------------------------------------------

    output_path = ANNOTATED_DIR / relative_path

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    success = cv2.imwrite(
        str(output_path),
        annotated,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    if not success:
        raise RuntimeError(
            f"Could not save annotated image: {output_path}"
        )


# ============================================================
# LOAD YOLO LABELS
# ============================================================

def load_ground_truth(
    label_path: Path,
    image_width: int,
    image_height: int,
):
    """
    YOLO format:
        class_id x_center y_center width height

    Returns:
        List of pixel-coordinate boxes.
    """

    if not label_path.exists():
        raise FileNotFoundError(
            f"Missing annotation: {label_path}"
        )

    boxes = []

    with open(label_path, "r", encoding="utf-8") as file:
        lines = file.readlines()

    for line_number, line in enumerate(lines, start=1):

        values = line.strip().split()

        if not values:
            continue

        if len(values) != 5:
            raise ValueError(
                f"Invalid annotation: {label_path}, "
                f"line {line_number}"
            )

        class_id, xc, yc, width, height = map(float, values)

        if int(class_id) != VEHICLE_CLASS_ID:
            continue

        x1 = (xc - width / 2) * image_width
        y1 = (yc - height / 2) * image_height

        x2 = (xc + width / 2) * image_width
        y2 = (yc + height / 2) * image_height

        x1 = max(0.0, x1)
        y1 = max(0.0, y1)
        x2 = min(float(image_width), x2)
        y2 = min(float(image_height), y2)

        if x2 <= x1 or y2 <= y1:
            raise ValueError(
                f"Invalid bbox in {label_path}, "
                f"line {line_number}"
            )

        boxes.append([x1, y1, x2, y2])

    return np.asarray(
        boxes,
        dtype=np.float32,
    ).reshape(-1, 4)


# ============================================================
# IOU
# ============================================================

def calculate_iou(box_a, box_b):

    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])

    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection = (
        max(0.0, x2 - x1)
        * max(0.0, y2 - y1)
    )

    area_a = (
        max(0.0, box_a[2] - box_a[0])
        * max(0.0, box_a[3] - box_a[1])
    )

    area_b = (
        max(0.0, box_b[2] - box_b[0])
        * max(0.0, box_b[3] - box_b[1])
    )

    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union


# ============================================================
# MATCH PREDICTIONS WITH GT
# ============================================================

def match_predictions(
    predictions,
    ground_truth,
    iou_threshold,
):
    """
    Greedy one-to-one matching.

    Predictions are processed by descending confidence.

    Returns:
        matches: {prediction_index: gt_index}
        unmatched_predictions: set
        unmatched_gt: set
    """

    sorted_indices = sorted(
        range(len(predictions)),
        key=lambda i: predictions[i]["confidence"],
        reverse=True,
    )

    matches = {}
    matched_gt = set()

    for prediction_index in sorted_indices:

        prediction_box = predictions[prediction_index]["box"]

        best_iou = 0.0
        best_gt_index = None

        for gt_index, gt_box in enumerate(ground_truth):

            if gt_index in matched_gt:
                continue

            iou = calculate_iou(
                prediction_box,
                gt_box,
            )

            if iou > best_iou:
                best_iou = iou
                best_gt_index = gt_index

        if (
            best_gt_index is not None
            and best_iou >= iou_threshold
        ):
            matches[prediction_index] = best_gt_index
            matched_gt.add(best_gt_index)

    unmatched_predictions = (
        set(range(len(predictions))) - set(matches.keys())
    )

    unmatched_gt = (
        set(range(len(ground_truth))) - matched_gt
    )

    return matches, unmatched_predictions, unmatched_gt


# ============================================================
# PRECISION / RECALL / F1
# ============================================================

def calculate_metrics(tp, fp, fn):

    precision = (
        tp / (tp + fp)
        if tp + fp > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return {
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


# ============================================================
# AP@0.5
# ============================================================

def calculate_ap(
    predictions,
    ground_truth_by_image,
    total_gt,
    iou_threshold=0.5,
):
    """
    Calculates interpolated AP for one distance band.

    Predictions are globally sorted by confidence.
    Matching is performed independently per image.
    """

    if total_gt == 0:
        return 0.0

    predictions = sorted(
        predictions,
        key=lambda x: x["confidence"],
        reverse=True,
    )

    if not predictions:
        return 0.0

    matched_gt = {
        image_id: set()
        for image_id in ground_truth_by_image
    }

    tp_list = []
    fp_list = []

    for prediction in predictions:

        image_id = prediction["image_id"]
        box = prediction["box"]

        gt_boxes = ground_truth_by_image[image_id]

        best_iou = 0.0
        best_gt_index = None

        for gt_index, gt_box in enumerate(gt_boxes):

            if gt_index in matched_gt[image_id]:
                continue

            iou = calculate_iou(box, gt_box)

            if iou > best_iou:
                best_iou = iou
                best_gt_index = gt_index

        if (
            best_gt_index is not None
            and best_iou >= iou_threshold
        ):
            tp_list.append(1)
            fp_list.append(0)

            matched_gt[image_id].add(best_gt_index)

        else:
            tp_list.append(0)
            fp_list.append(1)

    tp_cumulative = np.cumsum(tp_list)
    fp_cumulative = np.cumsum(fp_list)

    recalls = tp_cumulative / total_gt

    precisions = tp_cumulative / np.maximum(
        tp_cumulative + fp_cumulative,
        1e-10,
    )

    recalls = np.concatenate(([0.0], recalls, [1.0]))
    precisions = np.concatenate(([1.0], precisions, [0.0]))

    # Precision envelope
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(
            precisions[i],
            precisions[i + 1],
        )

    indices = np.where(
        recalls[1:] != recalls[:-1]
    )[0]

    ap = np.sum(
        (recalls[indices + 1] - recalls[indices])
        * precisions[indices + 1]
    )

    return float(ap)


# ============================================================
# INFERENCE
# ============================================================

def predict_image(model, image, confidence):

    results = model.predict(
        source=image,
        imgsz=IMAGE_SIZE,
        conf=confidence,
        iou=NMS_IOU_THRESHOLD,
        classes=[VEHICLE_CLASS_ID],
        device=DEVICE,
        verbose=False,
    )

    result = results[0]

    predictions = []

    if result.boxes is None:
        return predictions

    boxes = result.boxes.xyxy.cpu().numpy()
    confidences = result.boxes.conf.cpu().numpy()
    class_ids = result.boxes.cls.cpu().numpy()

    for box, conf, class_id in zip(
        boxes,
        confidences,
        class_ids,
    ):

        if int(class_id) != VEHICLE_CLASS_ID:
            continue

        predictions.append({
            "box": box.astype(float).tolist(),
            "confidence": float(conf),
        })

    return predictions


# ============================================================
# MAIN EVALUATION
# ============================================================

def evaluate(model):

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
            f"No validation images found: {IMAGES_DIR}"
        )

    print(f"\nValidation images: {len(image_paths)}")

    # Create output directories
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    ANNOTATED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"Annotated images: {ANNOTATED_DIR}")

    # Global statistics
    stats = {
        band: {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "total_gt": 0,
            "first_detection_frame": None,
            "ap_predictions": [],
            "gt_by_image": {},
        }
        for band in DISTANCE_BANDS
    }

    frame_results = []

    # --------------------------------------------------------
    # Process each image
    # --------------------------------------------------------

    for image_index, image_path in enumerate(image_paths):

        print(
            f"[{image_index + 1}/{len(image_paths)}] "
            f"{image_path.name}"
        )

        image = cv2.imread(str(image_path))

        if image is None:
            raise RuntimeError(
                f"Could not read image: {image_path}"
            )

        height, width = image.shape[:2]

        relative_path = image_path.relative_to(IMAGES_DIR)

        label_path = (
            LABELS_DIR
            / relative_path.parent
            / f"{image_path.stem}.txt"
        )

        # Load GT
        ground_truth = load_ground_truth(
            label_path,
            width,
            height,
        )

        # Run inference with low confidence for AP
        all_predictions = predict_image(
            model,
            image,
            AP_CONFIDENCE_THRESHOLD,
        )

        # Predictions for Precision / Recall / F1
        metric_predictions = [
            prediction
            for prediction in all_predictions
            if prediction["confidence"] >= CONFIDENCE_THRESHOLD
        ]

        # Assign GT objects to distance bands
        gt_band_indices = {
            band: []
            for band in DISTANCE_BANDS
        }

        for gt_index, gt_box in enumerate(ground_truth):

            band = get_bbox_distance_band(
                gt_box,
                width,
            )

            if band is not None:
                gt_band_indices[band].append(gt_index)

        # Store GT boxes per band for AP
        for band in DISTANCE_BANDS:

            stats[band]["gt_by_image"][image_index] = [
                ground_truth[index]
                for index in gt_band_indices[band]
            ]

            stats[band]["total_gt"] += len(
                gt_band_indices[band]
            )

        # ----------------------------------------------------
        # Match predictions globally, not separately by band
        # ----------------------------------------------------

        (
            metric_matches,
            metric_unmatched_preds,
            metric_unmatched_gt,
        ) = match_predictions(
            metric_predictions,
            ground_truth,
            IOU_THRESHOLD,
        )

        # Calculate TP / FP / FN by distance band
        for band in DISTANCE_BANDS:

            band_gt_indices = set(
                gt_band_indices[band]
            )

            tp = 0
            fp = 0
            fn = 0

            # TP: assign matched prediction to GT band
            for prediction_index, gt_index in metric_matches.items():

                if gt_index in band_gt_indices:
                    tp += 1

            # FN: unmatched GT objects
            for gt_index in metric_unmatched_gt:

                if gt_index in band_gt_indices:
                    fn += 1

            # FP: assign unmatched predictions by estimated distance
            for prediction_index in metric_unmatched_preds:

                prediction_box = metric_predictions[
                    prediction_index
                ]["box"]

                prediction_band = get_bbox_distance_band(
                    prediction_box,
                    width,
                )

                if prediction_band == band:
                    fp += 1

            stats[band]["tp"] += tp
            stats[band]["fp"] += fp
            stats[band]["fn"] += fn

            # First correct detection
            if (
                tp > 0
                and stats[band]["first_detection_frame"] is None
            ):
                stats[band]["first_detection_frame"] = image_index

        # ----------------------------------------------------
        # Assign all predictions to bands for AP calculation
        # ----------------------------------------------------

        ap_matches, _, _ = match_predictions(
            all_predictions,
            ground_truth,
            IOU_THRESHOLD,
        )

        for prediction_index, prediction in enumerate(all_predictions):

            # If matched, use GT distance band.
            # Otherwise use predicted bbox distance band.
            if prediction_index in ap_matches:

                gt_index = ap_matches[prediction_index]

                prediction_band = get_bbox_distance_band(
                    ground_truth[gt_index],
                    width,
                )

            else:

                prediction_band = get_bbox_distance_band(
                    prediction["box"],
                    width,
                )

            if prediction_band is None:
                continue

            stats[prediction_band]["ap_predictions"].append({
                "confidence": prediction["confidence"],
                "box": prediction["box"],
                "image_id": image_index,
            })

        # ----------------------------------------------------
        # Save annotated image
        # ----------------------------------------------------

        save_annotated_image(
            image=image,
            image_path=image_path,
            relative_path=relative_path,
            predictions=metric_predictions,
            ground_truth=ground_truth,
            matches=metric_matches,
            unmatched_gt=metric_unmatched_gt,
        )

        # ----------------------------------------------------
        # Frame information
        # ----------------------------------------------------

        frame_record = {
            "image": str(relative_path),
            "frame_index": image_index,
            "timestamp_seconds": image_index / SAMPLE_FPS,
            "ground_truth_count": len(ground_truth),
            "prediction_count": len(metric_predictions),
        }

        for band in DISTANCE_BANDS:

            band_gt_indices = set(gt_band_indices[band])

            band_tp = sum(
                1
                for gt_index in metric_matches.values()
                if gt_index in band_gt_indices
            )

            band_fn = sum(
                1
                for gt_index in metric_unmatched_gt
                if gt_index in band_gt_indices
            )

            band_fp = 0

            for prediction_index in metric_unmatched_preds:

                box = metric_predictions[prediction_index]["box"]

                if get_bbox_distance_band(box, width) == band:
                    band_fp += 1

            frame_record[f"{band}_TP"] = band_tp
            frame_record[f"{band}_FP"] = band_fp
            frame_record[f"{band}_FN"] = band_fn

        frame_results.append(frame_record)

    # ========================================================
    # FINAL METRICS
    # ========================================================

    final_results = {}

    for band in DISTANCE_BANDS:

        band_stats = stats[band]

        metrics = calculate_metrics(
            band_stats["tp"],
            band_stats["fp"],
            band_stats["fn"],
        )

        ap = calculate_ap(
            predictions=band_stats["ap_predictions"],
            ground_truth_by_image=band_stats["gt_by_image"],
            total_gt=band_stats["total_gt"],
            iou_threshold=IOU_THRESHOLD,
        )

        first_frame = band_stats["first_detection_frame"]

        if first_frame is None:
            frames_to_detection = None
            time_to_detection = None
        else:
            frames_to_detection = first_frame + 1
            time_to_detection = first_frame / SAMPLE_FPS

        metrics["AP@0.5"] = ap
        metrics["frames_to_first_detection"] = frames_to_detection
        metrics["time_to_first_detection_seconds"] = time_to_detection
        metrics["total_ground_truth"] = band_stats["total_gt"]

        final_results[band] = metrics

    # ========================================================
    # mAP@0.5
    # ========================================================

    valid_aps = [
        result["AP@0.5"]
        for result in final_results.values()
        if result["total_ground_truth"] > 0
    ]

    map50 = (
        float(np.mean(valid_aps))
        if valid_aps
        else None
    )

    # ========================================================
    # PRINT TABLE
    # ========================================================

    print("\n" + "=" * 75)
    print("VALIDATION METRICS")
    print("=" * 75)

    print(
        f"{'Metric':<38}"
        f"{'0-200 m':>16}"
        f"{'200-400 m':>16}"
    )

    print("-" * 75)

    metric_names = [
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("F1", "f1"),
        ("Frames to first detection", "frames_to_first_detection"),
        (
            "Time to first detection (seconds)",
            "time_to_first_detection_seconds",
        ),
        ("AP@0.5", "AP@0.5"),
    ]

    for label, key in metric_names:

        values = []

        for band in DISTANCE_BANDS:
            value = final_results[band][key]

            if value is None:
                values.append("N/A")
            elif isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))

        print(
            f"{label:<38}"
            f"{values[0]:>16}"
            f"{values[1]:>16}"
        )

    print("-" * 75)

    print(
        f"{'mAP@0.5 (mean of bands)':<38}"
        f"{'':>16}"
        f"{str(round(map50, 4) if map50 is not None else 'N/A'):>16}"
    )

    print("=" * 75)

    # ========================================================
    # PRINT COUNTS
    # ========================================================

    print("\nOBJECT COUNTS")
    print("-" * 75)

    for band, metrics in final_results.items():

        print(f"\n{band}")
        print(f"  Ground truth: {metrics['total_ground_truth']}")
        print(f"  TP:           {metrics['TP']}")
        print(f"  FP:           {metrics['FP']}")
        print(f"  FN:           {metrics['FN']}")

    # ========================================================
    # SAVE JSON
    # ========================================================

    report = {
        "model": str(WEIGHTS_PATH),
        "device": DEVICE,
        "images_evaluated": len(image_paths),
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "iou_threshold": IOU_THRESHOLD,
        "ap_confidence_threshold": AP_CONFIDENCE_THRESHOLD,
        "sample_fps": SAMPLE_FPS,
        "distance_estimation": {
            "method": "pinhole_camera_model",
            "horizontal_fov_degrees": HORIZONTAL_FOV_DEGREES,
            "average_vehicle_length_meters": (
                AVERAGE_VEHICLE_LENGTH_METERS
            ),
        },
        "results_by_distance": final_results,
        "mAP@0.5": map50,
    }

    json_path = OUTPUT_DIR / "metrics.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # ========================================================
    # SAVE CSV
    # ========================================================

    csv_path = OUTPUT_DIR / "frame_metrics.csv"

    if frame_results:

        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(frame_results[0].keys()),
            )

            writer.writeheader()
            writer.writerows(frame_results)

    print(f"\nJSON report:       {json_path}")
    print(f"CSV report:        {csv_path}")
    print(f"Annotated images:  {ANNOTATED_DIR}")
    print(f"Images saved:      {len(image_paths)}")

    return final_results


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("YOLO VALIDATION EVALUATION")
    print("=" * 75)

    print(f"Weights: {WEIGHTS_PATH}")
    print(f"Images:  {IMAGES_DIR}")
    print(f"Labels:  {LABELS_DIR}")
    print(f"Device:  {DEVICE}")

    if not IMAGES_DIR.exists():
        raise FileNotFoundError(
            f"Images directory not found: {IMAGES_DIR}"
        )

    if not LABELS_DIR.exists():
        raise FileNotFoundError(
            f"Labels directory not found: {LABELS_DIR}"
        )

    model = load_model(WEIGHTS_PATH)

    evaluate(model)


if __name__ == "__main__":
    main()
