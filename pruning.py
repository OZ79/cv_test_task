
from pathlib import Path
import sys
import traceback

import torch
import torch.nn as nn
import torch_pruning as tp

from ultralytics import YOLO
from ultralytics.nn.modules.head import Detect


# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent

# IMPORTANT:
# Change this path to your actual fine-tuned best.pt.
WEIGHTS = (
    ROOT_DIR
    / "runs"
    / "detect"
    / "yolov9t_vehicle_freeze_20261202_183005-2"
    / "weights"
    / "best.pt"
)

OUTPUT_DIR = ROOT_DIR / "weights"
OUTPUT_WEIGHTS = OUTPUT_DIR / "yolov9t_pruned.pth"

IMAGE_SIZE = 640

PRUNING_RATIO = 0.72
ITERATIVE_STEPS = 1
ROUND_TO = 8

SEED = 42


# ============================================================
# DEVICE
# ============================================================

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


# ============================================================
# MODEL UTILITIES
# ============================================================

def count_parameters(model):
    return sum(
        parameter.numel()
        for parameter in model.parameters()
    )


def count_trainable_parameters(model):
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def get_detection_head(model):
    """
    Returns the final YOLO Detect module.
    """

    for module in reversed(list(model.modules())):
        if isinstance(module, Detect):
            return module

    raise RuntimeError("YOLO Detect module was not found.")


def get_ignored_layers(model):
    """
    Protect final prediction layers.

    cv2:
        Bounding box regression output layers.

    cv3:
        Classification output layers.

    dfl:
        Distribution Focal Loss projection.
    """

    detect = get_detection_head(model)

    ignored_layers = []

    # Protect final bbox prediction convolutions.
    for branch in detect.cv2:
        ignored_layers.append(branch[-1])

    # Protect final classification convolutions.
    for branch in detect.cv3:
        ignored_layers.append(branch[-1])

    # Protect DFL projection.
    ignored_layers.append(detect.dfl.conv)

    return ignored_layers


def print_model_info(model):
    detect = get_detection_head(model)

    print("\n" + "=" * 70)
    print("MODEL INFORMATION")
    print("=" * 70)

    print(f"Number of classes: {detect.nc}")
    print(f"Parameters: {count_parameters(model):,}")
    print(
        f"Trainable parameters: "
        f"{count_trainable_parameters(model):,}"
    )

    print(f"Detection head: {type(detect).__name__}")

    print("=" * 70)


# ============================================================
# DEBUG IMPORTANCE
# ============================================================

def create_debug_importance():
    """
    Wraps MagnitudeImportance.

    If Torch-Pruning tries to access an invalid channel index,
    prints detailed information about the problematic group.
    """

    base_importance = tp.importance.MagnitudeImportance(p=2)

    def debug_importance(group):

        try:
            return base_importance(group)

        except IndexError:

            print("\n")
            print("#" * 90)
            print("PRUNING GROUP INDEX ERROR")
            print("#" * 90)

            print("\nFull group:")
            print(group)

            print("\nDetailed group information:")

            for index, item in enumerate(group):

                try:
                    dep, idxs = item

                    layer = dep.target.module
                    handler = dep.handler

                    indices = list(idxs)

                    print("\n" + "-" * 70)
                    print(f"Group item: {index}")
                    print(f"Layer: {layer}")
                    print(
                        f"Layer type: "
                        f"{type(layer).__name__}"
                    )
                    print(f"Handler: {handler}")

                    print(f"Indices count: {len(indices)}")

                    if indices:
                        print(f"Min index: {min(indices)}")
                        print(f"Max index: {max(indices)}")

                    if hasattr(layer, "weight"):

                        weight_shape = tuple(layer.weight.shape)

                        print(f"Weight shape: {weight_shape}")

                        if layer.weight.ndim > 0:

                            out_channels = layer.weight.shape[0]

                            print(
                                f"Output channels: {out_channels}"
                            )

                            if indices:

                                invalid = [
                                    idx
                                    for idx in indices
                                    if idx >= out_channels or idx < 0
                                ]

                                print(
                                    f"Invalid output indices: {invalid[:20]}"
                                )

                except Exception as debug_error:
                    print(
                        f"Could not inspect group item "
                        f"{index}: {debug_error}"
                    )

            print("\n" + "#" * 90)
            print("END OF PRUNING GROUP DIAGNOSTICS")
            print("#" * 90)

            raise

    return debug_importance


# ============================================================
# MODEL VALIDATION
# ============================================================

def validate_model(model):

    detect = get_detection_head(model)

    print("\nChecking model...")

    if detect.nc != 1:
        raise ValueError(
            f"Expected 1 class (vehicle), got {detect.nc}"
        )

    # Torch-Pruning needs trainable parameters to build
    # the dependency graph correctly in this setup.
    for parameter in model.parameters():
        parameter.requires_grad_(True)

    model.eval()

    print("All parameters set to requires_grad=True")

    print(
        f"Trainable parameters: "
        f"{count_trainable_parameters(model):,}"
    )


def validate_forward(model, device):

    print("\nTesting forward pass...")

    dummy_input = torch.randn(
        1,
        3,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=device,
    )

    model.eval()

    with torch.no_grad():
        output = model(dummy_input)

    print("Forward pass: OK")

    return dummy_input


# ============================================================
# PRUNING
# ============================================================

def run_pruning(model, example_inputs):

    print("\nPreparing pruning...")

    ignored_layers = get_ignored_layers(model)

    print(f"Ignored layers: {len(ignored_layers)}")

    importance = tp.importance.MagnitudeImportance(p=2)

    pruner = tp.pruner.MagnitudePruner(
        model,
        example_inputs,
        importance=importance,
        pruning_ratio=PRUNING_RATIO,
        iterative_steps=ITERATIVE_STEPS,
        ignored_layers=ignored_layers,
        round_to=ROUND_TO,
    )

    module_names = {
        id(module): name
        for name, module in model.named_modules()
    }

    model.eval()

    successful_groups = 0
    skipped_groups = 0

    print("\nStarting safe interactive pruning...")

    for group_index, group in enumerate(
        pruner.step(interactive=True),
        start=1
    ):

        print("\n" + "=" * 80)
        print(f"PRUNING GROUP {group_index}")
        print("=" * 80)

        group_modules = []

        for dep, idxs in group:

            module = dep.target.module

            module_name = module_names.get(
                id(module),
                type(module).__name__
            )

            module_type = type(module).__name__

            group_modules.append(
                (module_name, module_type, dep, idxs)
            )

            print(
                f"{module_name}: "
                f"{module_type}, "
                f"indices={list(idxs)[:10]}"
            )

        # ----------------------------------------------------
        # Detect unsupported Split / Concat dependencies.
        # ----------------------------------------------------

        unsupported_operations = [
            item
            for item in group_modules
            if item[1] in ("_SplitOp", "_ConcatOp")
        ]

        if unsupported_operations:

            skipped_groups += 1

            print("\nSKIPPING GROUP")

            print(
                "Reason: group contains Split/Concat operations."
            )

            for module_name, module_type, _, _ in unsupported_operations:
                print(f"  {module_type}: {module_name}")

            continue

        # ----------------------------------------------------
        # Apply pruning only to groups without Split/Concat.
        # ----------------------------------------------------

        group.prune()

        # ----------------------------------------------------
        # Validate immediately.
        # ----------------------------------------------------

        model.eval()

        try:

            with torch.no_grad():
                model(example_inputs)

        except Exception as error:

            print("\nPRUNING VALIDATION FAILED")

            print(f"Group: {group_index}")
            print(f"Error: {error}")

            print(
                "\nReload original best.pt. "
                "Do not save this model."
            )

            raise

        successful_groups += 1

        print("\nFORWARD PASS OK")

        print(
            f"Parameters: "
            f"{count_parameters(model):,}"
        )

    print("\n" + "=" * 80)
    print("SAFE PRUNING FINISHED")
    print("=" * 80)

    print(f"Successful groups: {successful_groups}")
    print(f"Skipped groups: {skipped_groups}")

    return model


# ============================================================
# MAIN
# ============================================================

def main():

    torch.manual_seed(SEED)

    print(f"PyTorch: {torch.__version__}")
    print(f"Torch-Pruning: {tp.__version__}")

    device = get_device()

    print(f"Device: {device}")

    if not WEIGHTS.exists():
        raise FileNotFoundError(
            f"\nWeights not found:\n{WEIGHTS}\n\n"
            "Find available checkpoints with:\n"
            "find runs weights -name '*.pt' -type f"
        )

    print(f"\nLoading weights:\n{WEIGHTS}")

    yolo = YOLO(str(WEIGHTS))

    model = yolo.model

    model = model.to(device)
    model.eval()

    validate_model(model)

    print_model_info(model)

    params_before = count_parameters(model)

    print(f"\nParameters before: {params_before:,}")

    example_inputs = validate_forward(model, device)

    # --------------------------------------------------------
    # PRUNING
    # --------------------------------------------------------

    model = run_pruning(
        model,
        example_inputs,
    )

    # --------------------------------------------------------
    # VALIDATE AFTER PRUNING
    # --------------------------------------------------------

    print("\nValidating pruned model...")

    params_after = count_parameters(model)

    print(f"Parameters before: {params_before:,}")
    print(f"Parameters after:  {params_after:,}")

    removed = params_before - params_after

    if params_before > 0:
        reduction = removed / params_before * 100
    else:
        reduction = 0.0

    print(f"Removed parameters: {removed:,}")
    print(f"Parameter reduction: {reduction:.2f}%")

    validate_forward(model, device)

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save the structurally modified model.
    # This is a PyTorch model object, not a standard
    # Ultralytics training checkpoint.
    torch.save(
        model,
        OUTPUT_WEIGHTS,
    )

    print("\n" + "=" * 70)
    print("PRUNING COMPLETED")
    print("=" * 70)

    print(f"Saved to: {OUTPUT_WEIGHTS}")
    print(f"Parameters before: {params_before:,}")
    print(f"Parameters after:  {params_after:,}")
    print(f"Reduction: {reduction:.2f}%")

    if params_after < 500_000:
        print("Deployment parameter constraint: PASSED")
    else:
        print("Deployment parameter constraint: NOT YET PASSED")

    print("=" * 70)


if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        print("\n" + "=" * 70)
        print("ERROR")
        print("=" * 70)

        print(f"{type(error).__name__}: {error}")

        traceback.print_exc()

        sys.exit(1)