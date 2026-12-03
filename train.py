
import json
import logging
import random
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent

# Model configuration.
WEIGHTS_DIR = ROOT_DIR / "weights"

# Official smallest Ultralytics YOLOv9 checkpoint.
MODEL_FILENAME = "yolov9t.pt"

MODEL_PATH = WEIGHTS_DIR / MODEL_FILENAME

MODEL_URL = (
    "https://github.com/ultralytics/assets/releases/"
    "download/v8.4.0/yolov9t.pt"
)

BASE_MODEL = 'yolov9e'
BASE_MODEL_WEIGHTS = f'{BASE_MODEL}.pt'

# Dataset.
DATA_YAML = ROOT_DIR / "data" / "dataset" / "data.yaml"

# Output.
PROJECT_DIR = ROOT_DIR / "runs" / "detect"

# Training.
EPOCHS = 100
IMAGE_SIZE = 640
BATCH_SIZE = 4

# Optimizer.
OPTIMIZER = "AdamW"
LEARNING_RATE = 1e-3
FINAL_LR_FACTOR = 0.01
WEIGHT_DECAY = 5e-4

# Early stopping.
PATIENCE = 50

# Reproducibility.
SEED = 42
DETERMINISTIC = True

# DataLoader.
# 0 is a safe starting point on macOS.
WORKERS = 0

# Checkpoints.
SAVE_PERIOD = 10

# Device selection.
if torch.cuda.is_available():
    DEVICE = 0
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

# Experiment name.
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

EXPERIMENT_NAME = (
    f"yolov9t_vehicle_freeze_{TIMESTAMP}"
)

OUTPUT_DIR = PROJECT_DIR / EXPERIMENT_NAME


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
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    """Set random seeds."""

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if DETERMINISTIC:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ============================================================
# ENVIRONMENT
# ============================================================

def print_environment():
    """Print environment information."""

    logger.info("=" * 60)
    logger.info("TRAINING ENVIRONMENT")
    logger.info("=" * 60)

    logger.info("PyTorch: %s", torch.__version__)
    logger.info("CUDA available: %s", torch.cuda.is_available())
    logger.info("MPS available: %s", torch.backends.mps.is_available())
    logger.info("Device: %s", DEVICE)

    if torch.cuda.is_available():
        logger.info(
            "GPU: %s",
            torch.cuda.get_device_name(0),
        )

    logger.info("Model: %s", MODEL_FILENAME)
    logger.info("Dataset: %s", DATA_YAML)

    logger.info("Epochs: %d", EPOCHS)
    logger.info("Image size: %d", IMAGE_SIZE)
    logger.info("Batch size: %d", BATCH_SIZE)

    logger.info("=" * 60)


# ============================================================
# DOWNLOAD MODEL
# ============================================================

def download_model():
    """
    Download pretrained YOLOv9 weights if they do not exist.
    """

    WEIGHTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 100_000:
        logger.info(
            "Model already exists: %s",
            MODEL_PATH,
        )
        return

    logger.info("=" * 60)
    logger.info("DOWNLOADING PRETRAINED MODEL")
    logger.info("=" * 60)

    logger.info("URL: %s", MODEL_URL)

    temp_path = MODEL_PATH.with_suffix(".pt.download")

    try:
        urllib.request.urlretrieve(
            MODEL_URL,
            temp_path,
        )

        if not temp_path.exists() or temp_path.stat().st_size < 100_000:
            raise RuntimeError(
                "Downloaded model file is missing or too small."
            )

        temp_path.replace(MODEL_PATH)

        logger.info(
            "Model downloaded successfully: %s",
            MODEL_PATH,
        )

    except Exception:
        if temp_path.exists():
            temp_path.unlink()

        raise


# ============================================================
# DATASET VALIDATION
# ============================================================

def validate_dataset():
    """Validate dataset structure."""

    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"Dataset YAML not found: {DATA_YAML}"
        )

    required_directories = [
        ROOT_DIR / "data" / "dataset" / "images" / "train",
        ROOT_DIR / "data" / "dataset" / "images" / "val",
        ROOT_DIR / "data" / "dataset" / "labels" / "train",
        ROOT_DIR / "data" / "dataset" / "labels" / "val",
    ]

    for directory in required_directories:
        if not directory.exists():
            raise FileNotFoundError(
                f"Directory not found: {directory}"
            )

    logger.info("Dataset validation passed.")


# ============================================================
# MODEL INITIALIZATION
# ============================================================

def initialize_model():
    """Load pretrained YOLOv9 model."""

    #download_model()

    #logger.info("Loading model: %s", MODEL_PATH)

    #model = YOLO(str(MODEL_PATH))

    model = YOLO(BASE_MODEL_WEIGHTS)

    return model


# ============================================================
# BACKBONE DETECTION
# ============================================================

def get_backbone_layers(model):
    """
    Determine Backbone size from model architecture YAML.

    The number of entries in the YAML backbone section
    corresponds to the top-level Backbone modules.
    """

    model_yaml = model.model.yaml

    backbone_config = model_yaml.get("backbone")

    if not backbone_config:
        raise RuntimeError(
            "Cannot find Backbone section in model YAML."
        )

    backbone_layers = len(backbone_config)

    total_layers = len(model.model.model)

    if backbone_layers >= total_layers:
        raise RuntimeError(
            "Invalid Backbone configuration: "
            "no Neck/Head modules would remain trainable."
        )

    logger.info("=" * 60)
    logger.info("MODEL ARCHITECTURE")
    logger.info("=" * 60)

    logger.info("Total modules: %d", total_layers)
    logger.info("Backbone modules: %d", backbone_layers)

    logger.info(
        "Frozen modules: 0-%d",
        backbone_layers - 1,
    )

    logger.info(
        "Trainable modules: %d-%d",
        backbone_layers,
        total_layers - 1,
    )

    return backbone_layers


# ============================================================
# MODEL SUMMARY
# ============================================================

def print_model_architecture(model, backbone_layers):
    """Print model architecture and expected trainability."""

    logger.info("=" * 60)
    logger.info("MODEL LAYERS")
    logger.info("=" * 60)

    for index, module in enumerate(model.model.model):

        params = sum(
            parameter.numel()
            for parameter in module.parameters()
        )

        status = (
            "FROZEN"
            if index < backbone_layers
            else "TRAINABLE"
        )

        logger.info(
            "Layer %02d | %-20s | params=%10d | %s",
            index,
            module.__class__.__name__,
            params,
            status,
        )


# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

def save_experiment_config(backbone_layers):
    """Save experiment parameters."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    config = {
        "experiment": EXPERIMENT_NAME,
        "timestamp": TIMESTAMP,
        "model": MODEL_FILENAME,
        "model_path": str(MODEL_PATH),
        "dataset": str(DATA_YAML),
        "epochs": EPOCHS,
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "optimizer": OPTIMIZER,
        "learning_rate": LEARNING_RATE,
        "final_lr_factor": FINAL_LR_FACTOR,
        "weight_decay": WEIGHT_DECAY,
        "backbone_frozen_layers": backbone_layers,
        "patience": PATIENCE,
        "seed": SEED,
        "workers": WORKERS,
        "device": str(DEVICE),
        "deterministic": DETERMINISTIC,
    }

    config_path = OUTPUT_DIR / "experiment_config.json"

    with config_path.open("w", encoding="utf-8") as file:
        json.dump(
            config,
            file,
            indent=4,
            ensure_ascii=False,
        )

    logger.info(
        "Experiment config saved: %s",
        config_path,
    )


# ============================================================
# TRAINING
# ============================================================

def train_model(model, backbone_layers):
    """Train YOLOv9 with frozen Backbone."""

    logger.info("=" * 60)
    logger.info("STARTING TRAINING")
    logger.info("=" * 60)

    results = model.train(

        # Dataset
        data=str(DATA_YAML),
        task="detect",

        # Freeze entire Backbone
        freeze=backbone_layers,

        # Training duration
        epochs=EPOCHS,
        patience=PATIENCE,

        # Image and batch
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,

        # Optimizer
        optimizer=OPTIMIZER,
        lr0=LEARNING_RATE,
        lrf=FINAL_LR_FACTOR,
        weight_decay=WEIGHT_DECAY,

        # Scheduler
        cos_lr=True,
        warmup_epochs=3.0,

        # DataLoader
        workers=WORKERS,

        # Hardware
        device=DEVICE,

        # Reproducibility
        seed=SEED,
        deterministic=DETERMINISTIC,

        # Validation
        val=True,
        plots=True,

        # Checkpoints
        save=True,
        save_period=SAVE_PERIOD,

        # Augmentation
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,

        degrees=5.0,
        translate=0.1,
        scale=0.3,

        shear=0.0,
        perspective=0.0,

        flipud=0.0,
        fliplr=0.5,

        mosaic=0.5,
        mixup=0.0,
        close_mosaic=10,

        # Single class: vehicle
        single_cls=True,

        # Output
        project=str(PROJECT_DIR),
        name=EXPERIMENT_NAME,
        exist_ok=False,

        verbose=True,
    )

    logger.info("Training completed.")

    return results


# ============================================================
# FINAL VALIDATION
# ============================================================

def validate_model():
    """Validate best checkpoint."""

    best_weights = OUTPUT_DIR / "weights" / "best.pt"

    if not best_weights.exists():
        logger.warning(
            "Best weights not found: %s",
            best_weights,
        )
        return

    logger.info("=" * 60)
    logger.info("FINAL VALIDATION")
    logger.info("=" * 60)

    best_model = YOLO(str(best_weights))

    metrics = best_model.val(
        data=str(DATA_YAML),
        split="val",
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        plots=True,
        project=str(PROJECT_DIR),
        name=f"{EXPERIMENT_NAME}_validation",
        verbose=True,
    )

    logger.info("Precision: %.4f", metrics.box.mp)
    logger.info("Recall: %.4f", metrics.box.mr)
    logger.info("mAP50: %.4f", metrics.box.map50)
    logger.info("mAP50-95: %.4f", metrics.box.map)


# ============================================================
# MAIN
# ============================================================

def main():

    logger.info("Preparing YOLOv9 training pipeline.")

    # 1. Reproducibility
    set_seed(SEED)

    # 2. Environment
    print_environment()

    # 3. Dataset validation
    validate_dataset()

    # 4. Download and initialize model
    model = initialize_model()

    # 5. Detect Backbone size
    backbone_layers = get_backbone_layers(model)

    # 6. Print architecture
    print_model_architecture(
        model,
        backbone_layers,
    )

    # 7. Save experiment configuration
    save_experiment_config(backbone_layers)

    # 8. Train
    train_model(
        model,
        backbone_layers,
    )

    # 9. Validate best checkpoint
    validate_model()

    # 10. Final information
    logger.info("=" * 60)
    logger.info("TRAINING PIPELINE COMPLETED")
    logger.info("=" * 60)

    logger.info(
        "Best weights: %s",
        OUTPUT_DIR / "weights" / "best.pt",
    )

    logger.info(
        "Last weights: %s",
        OUTPUT_DIR / "weights" / "last.pt",
    )


if __name__ == "__main__":
    main()
