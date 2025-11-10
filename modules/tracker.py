"""This script implements a DeepSORT-based tracker designed to work with YOLO detections.
It also uses the Hungarian algorithm (IoU-based) to ensure one-to-one matching between
tracked objects and current frame detections."""

from typing import Any

import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort
from scipy.optimize import linear_sum_assignment

class DeepSortTracker:
    def __init__(self,
                class_list: list[str] = ['person', 'sports ball'],
                max_iou_distance: int = 0.7,
                max_age: int = 30,
                n_init: int = 3,
                nms_max_overlap: float = 0.6,
                max_cosine_distance: float = 0.4,
                nn_budget: int | None = None,
                override_track_class: int | None = None,
                embedder: str = "mobilenet",
                half: bool = True,
                bgr: bool = True,
                embedder_model_name: str | None = None,
                embedder_wts: str | None = None,
                polygon: bool = False,
                today=None):
        """
        Initialize DeepSORT tracker with configurable parameters.

        Parameters
        ----------
        
        class_list : list[str]
            List of class names that must be tracked. Default ['person', 'ball']
        
        max_iou_distance : float
            Maximum allowed Intersection-over-Union (IoU) distance between predicted track positions
            and current detections during association. Lower values enforce stricter spatial matching,
            while higher values make the tracker more tolerant to positional inaccuracies or fast motion.

        max_age : int
            Maximum number of frames an object can miss before being deleted from tracking.
            Higher values make the tracker more tolerant to occlusion.

        n_init : int
            Number of consecutive detections required before a new track is confirmed.
            Higher values increase stability but may delay new tracks.

        nms_max_overlap : float
            Maximum allowed overlap between detections during Non-Maximum Suppression (NMS).
            Lower values enforce stricter separation between bounding boxes.

        max_cosine_distance : float
            Maximum cosine distance between feature embeddings for association.
            Lower values enforce stricter matching; higher values are more tolerant.

        nn_budget : int or None
            Maximum size of the appearance descriptor gallery per track.
            Limits memory usage; None disables the limit.

        override_track_class : int or None
            Force all tracks to use a specific class ID instead of detected classes.
            Useful for single-class tracking (e.g., only "person").

        embedder : str
            Backbone used for feature extraction in DeepSORT (e.g. "mobilenet", "resnet50").

        half : bool
            Whether to use FP16 precision for faster inference (if supported by the GPU).

        bgr : bool
            Whether the input images are in BGR format (True for OpenCV frames).

        embedder_model_name : str or None
            Optional name of a custom embedder model.

        embedder_wts : str or None
            Optional path to custom weights for the embedder model.

        polygon : bool
            If True, enables tracking of polygon-shaped detections instead of rectangular boxes.

        today : datetime or None
            Optional timestamp or date reference for logs or time-based processing.
        """
        self.class_list = class_list
        self.tracker = DeepSort(
            max_iou_distance = max_iou_distance,
            max_age=max_age,
            n_init=n_init,
            nms_max_overlap=nms_max_overlap,
            max_cosine_distance=max_cosine_distance,
            nn_budget=nn_budget,
            override_track_class=override_track_class,
            embedder=embedder,
            half=half,
            bgr=bgr,
            embedder_model_name=embedder_model_name,
            embedder_wts=embedder_wts,
            polygon=polygon,
            today=today
        )

    def update(self, model_prediction: Any, frame: np.ndarray) -> list[dict]:
        """
        Update the DeepSORT tracker state based on the current YOLO model predictions.

        Parameters
        ----------
        model_prediction : Any
            YOLO model output for the current frame. Must include:
            - boxes.xyxy : Bounding boxes
            - boxes.conf : Confidence scores
            - boxes.cls  : Class indices
            - names       : Mapping from class index to class name
        frame : np.ndarray
            The current video frame, used by DeepSORT for appearance embedding extraction.

        Returns
        -------
        list[dict]
            List of detected or tracked objects, where each element is:
            {
                "bbox": [x1, y1, x2, y2],
                "class": int,
                "conf": float,
                "track_id": int | None,
                "matched": bool
            }
        """
        detections, yolo_objects = self._prepare_yolo_detections(model_prediction)
        tracks = self.tracker.update_tracks(detections, frame=frame) if detections else []
        if len(tracks) != len(yolo_objects):
            print('1')
        yolo_objects = assign_tracks_to_detections(tracks, yolo_objects)
        return yolo_objects
    
    def _prepare_yolo_detections(self, model_prediction: Any) -> tuple[list[tuple], list[dict]]:
        """
        Convert YOLO model predictions into a format compatible with the DeepSORT tracker.

        Parameters
        ----------
        model_prediction : Any
            YOLO model output for the current frame. Must include:
            - boxes.xyxy : Bounding boxes in XYXY format
            - boxes.conf : Confidence scores
            - boxes.cls  : Class indices
            - names       : Mapping from class index to class name

        Returns
        -------
        tuple[list[tuple], list[dict]]
            detections : list[tuple]
                Each element is a tuple ([x, y, w, h], class_id, confidence) for DeepSORT input.
            yolo_objects : list[dict]
                Structured YOLO detections for subsequent track association:
                {
                    "bbox": [x1, y1, x2, y2],
                    "class": int,
                    "conf": float,
                    "track_id": None,
                    "matched": False
                }
        """
        boxes = model_prediction.boxes
        detections = []
        yolo_objects = []

        for box in boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Skip detections not belonging to tracked classes
            if self.class_list and model_prediction.names[cls] not in self.class_list:
                continue

            w, h = x2 - x1, y2 - y1
            detections.append(([x1, y1, w, h], cls, conf))

            yolo_objects.append({
                "bbox": [x1, y1, x2, y2],
                "class": cls,
                "conf": conf,
                "track_id": None,
                "matched": False
            })

        return detections, yolo_objects

def compute_iou(box1: list[int], box2: list[int]) -> float:
    """
    Compute the Intersection-over-Union (IoU) between two bounding boxes.

    Parameters
    ----------
    box1 : list[int]
        Coordinates [x1, y1, x2, y2] of the first bounding box.
    box2 : list[int]
        Coordinates [x1, y1, x2, y2] of the second bounding box.

    Returns
    -------
    float
        IoU value between 0.0 and 1.0.
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    if inter_area == 0:
        return 0.0

    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return inter_area / (box1_area + box2_area - inter_area)

def assign_tracks_to_detections(
    tracks: list,
    yolo_objects: list[dict],
    iou_thresh: float = 0.1
) -> list[dict]:
    """
    Assign YOLO detections to existing DeepSORT tracks using the Hungarian algorithm
    based on IoU scores, ensuring a one-to-one optimal matching.

    Parameters
    ----------
    tracks : list
        Active DeepSORT track objects, each providing `.to_ltrb()` and `.track_id`.
    yolo_objects : list[dict]
        Current YOLO detections, each containing a 'bbox' field.
    iou_thresh : float, default=0.1
        Minimum IoU threshold required for a valid match between a track and a detection.

    Returns
    -------
    list[dict]
        Updated YOLO detections, where matched detections include a `track_id` field.
    """
    if not tracks or not yolo_objects:
        return yolo_objects

    nT, nD = len(tracks), len(yolo_objects)
    iou_matrix = np.zeros((nT, nD), dtype=np.float32)

    # Build IoU matrix between each track and detection
    for i, track in enumerate(tracks):
        tx1, ty1, tx2, ty2 = map(int, track.to_ltrb())
        for j, det in enumerate(yolo_objects):
            iou_matrix[i, j] = compute_iou([tx1, ty1, tx2, ty2], det["bbox"])

    # Solve optimal assignment (maximize IoU → minimize 1 - IoU)
    row_ind, col_ind = linear_sum_assignment(1 - iou_matrix)

    # Apply valid matches only
    for r, c in zip(row_ind, col_ind):
        if iou_matrix[r, c] > iou_thresh:
            track_id = tracks[r].track_id
            yolo_objects[c]["track_id"] = int(track_id)

    return yolo_objects



