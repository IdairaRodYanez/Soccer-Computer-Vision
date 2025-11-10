"""
Workflow to train, fine-tune, evaluate, and test a YOLO object detection model
using a specified dataset.
"""

import argparse
import json
import logging
import os
import shutil
from typing import Any, Dict, Tuple

import cv2
from ultralytics import YOLO

# ----------------------- LOGGER CONFIG -----------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)

# ----------------------- DEFAULT PARAMS ----------------------------
DEVICE = "cuda" if cv2.cuda.getCudaEnabledDeviceCount() > 0 else "cpu"


def train_model(dataset_path: str, model_name: str) -> Tuple[YOLO, Any]:
    """
    Train a YOLO model from scratch using the specified dataset.

    Parameters
    ----------
    dataset_path : str
        Path to the YOLO dataset configuration file (`data.yaml`).
    model_name : str
        YOLO model version to use (e.g., "yolo11n.pt", "yolov8s.pt").

    Returns
    -------
    tuple[YOLO, Any]
        The YOLO model instance and the training results object.
    """
    logger.info("Training YOLO model: %s", model_name)
    model = YOLO(model_name)

    results = model.train(
        data=dataset_path,
        epochs=300,
        save=True,
        save_period=50,
        imgsz=640,
        batch=16,
        project="runs/train",
        name="best_yolo",
        device=DEVICE
    )
    return model, results


def tune_hyperparameters(model: YOLO, dataset_path: str) -> Any:
    """
    Fine-tune the hyperparameters of a trained YOLO model.

    Parameters
    ----------
    model : YOLO
        The trained YOLO model to be fine-tuned.
    dataset_path : str
        Path to the YOLO dataset configuration file (`data.yaml`).

    Returns
    -------
    Any
        The tuning results object containing performance metrics and best configuration.
    """
    logger.info("Fine-tuning hyperparameters...")
    tuned_results = model.tune(
        data=dataset_path,
        epochs=50,
        imgsz=640,
        optimizer="AdamW",
        project="runs/tune",
        name="best_yolo_tuned",
        device=0
    )
    return tuned_results


def save_best_model() -> str:
    """
    Save the best YOLO model weights after training or fine-tuning.

    Returns
    -------
    str
        Path to the final saved model file (`best_yolo.pt`).
    """
    logger.info("Saving the best model...")

    best_model_path = "runs/tune/best_yolo_tuned/weights/best.pt"

    # Fallback to training best weights if tuning results are unavailable
    if not os.path.exists(best_model_path):
        best_model_path = "runs/train/best_yolo/weights/best.pt"

    shutil.copy(best_model_path, "outputs/best_yolo.pt")
    logger.info("Final model saved as: outputs/best_yolo.pt")


def evaluate_model(model: YOLO, dataset_path: str) -> Dict[str, Any]:
    """
    Evaluate a trained YOLO model using the validation dataset. Save main metrics as .json.

    Parameters
    ----------
    model : YOLO
        The trained YOLO model to evaluate.
    dataset_path : str
        Path to the YOLO dataset configuration file (`data.yaml`).

    Returns
    -------
    dict[str, Any]
        Dictionary containing evaluation metrics such as precision, recall, and mAP.
    """
    logger.info("Evaluating model...")
    results = model.val(data=dataset_path)
    # Extract relevant metrics
    metrics = {
        "recall": float(results.box.recall if hasattr(results.box, 'recall') 
                        else results.results_dict.get("metrics/recall", 0)),
        "precision": float(results.box.precision if hasattr(results.box, 'precision') 
                           else results.results_dict.get("metrics/precision", 0)),
        "mAP50": float(results.box.map50 if hasattr(results.box, 'map50') 
                       else results.results_dict.get("metrics/mAP50", 0)),
        "mAP50-95": float(results.box.map if hasattr(results.box, 'map') 
                          else results.results_dict.get("metrics/mAP50-95", 0)),
    }

    # Ensure outputs directory exists
    os.makedirs("outputs", exist_ok=True)

    # Save metrics to JSON file
    output_path = os.path.join("outputs", "metrics.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    logger.info(f"Evaluation metrics saved to {output_path}")
    return metrics


def test_inference(model: YOLO, image_path: str) -> None:
    """
    Run a test inference using a sample image to verify model predictions.

    Parameters
    ----------
    model : YOLO
        The trained YOLO model used for inference.
    image_path : str, optional
        Path to the image file used for testing.
    """
    logger.info("Running inference test...")

    if os.path.exists(image_path):
        preds = model.predict(source=image_path, save=True, conf=0.25)
        logger.info("Inference result saved at: %s", preds[0].save_dir)
    else:
        logger.warning(
            f"Test image not found. Please place {image_path} in the current directory."
        )


def parse_arguments() -> argparse.Namespace:
    """
    Parse command-line arguments for training and tuning workflow.

    Returns
    -------
    argparse.Namespace
        Parsed command-line arguments including YOLO version and dataset path.
    """
    parser = argparse.ArgumentParser(description="Train and fine-tune a YOLO model.")
    parser.add_argument(
        "--yolo_version",
        type=str,
        default= 'yolo11n.pt',
        help="YOLO model version (e.g., 'yolo11n.pt', 'yolov8m.pt', etc.)."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="dataset/data.yaml",
        help="Path to the YOLO dataset configuration file."
    )
    return parser.parse_args()


def main() -> None:
    """
    Execute the full YOLO training and evaluation workflow.

    This function performs:
    - Model training
    - Hyperparameter tuning
    - Model saving
    - Validation evaluation
    - Inference testing
    """
    args = parse_arguments()
    dataset_path = args.dataset
    yolo_version = args.yolo_version

    logger.info("Starting YOLO training workflow...")
    logger.info("Dataset: %s | Model: %s" , dataset_path, yolo_version)

    model, _ = train_model(dataset_path, yolo_version)
    tune_hyperparameters(model, dataset_path)
    save_best_model()
    # evaluate_model(model, dataset_path)
    # test_inference(model, image_path)

    logger.info("Process completed successfully.")


if __name__ == "__main__":
    main()