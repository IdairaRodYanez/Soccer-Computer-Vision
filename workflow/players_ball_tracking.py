"""
Workflow to players, referee and ball Detection + Tracking + Team Clustering 

1. Detect players and ball with YOLO.
2. Track with DeepSORT.
3. Cluster players into 2 teams and referees using KMeans on torso HSV hue.
5. Maintain team and color consistency across frames.
6. Output annotated video + JSONL.
"""

import argparse
import json
import logging
import os
from typing import Any, Optional, Tuple, IO

import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min
from ultralytics import YOLO

from modules.tracker import DeepSortTracker

# ----------------------- LOGGER CONFIG -----------------------
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ----------------------- DEFAULT PARAMS ----------------------------
CONF_THRESH = 0.2
IOU_THRESH = 0.4
IMG_SIZE = 960
DEVICE = "cuda" if cv2.cuda.getCudaEnabledDeviceCount() > 0 else "cpu"
N_INIT_K_MEANS = 30
N_FRAMES_CENTROID = 135 # ~ 3 seconds if FPS = 45


def initialize_video_io(video_path: str):
    """Validate video path and initialize outputs.
    
    Parameters
    ----------
    video_path : str
        Path of the video that will be analyzed in str format
    """
    # Validate video path
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Input video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Failed to open video: {video_path}")
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Create outputs files and folder
    base_name = os.path.splitext(os.path.basename(video_path))[0]
    os.makedirs("outputs", exist_ok=True)
    output_jsonl_file = f"outputs/{base_name}_detections.jsonl"
    output_video_file = f"outputs/{base_name}_annotated.mp4"
    
    # Initalize outputs writting
    out_jsonl_file_writer = open(output_jsonl_file, "w", encoding="utf-8")
    out_video_writer = cv2.VideoWriter(output_video_file, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    logger.info(f"Processing video: {video_path}")
    logger.info(f"Results -> {output_video_file}, {output_jsonl_file}")

    return cap, out_video_writer, out_jsonl_file_writer, output_video_file, output_jsonl_file


def extract_color_features(frame: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray | None:
    """
    Extract color-based feature vectors from bounding boxes, 
    representing the distribution of hue and saturation while masking out 
    the green background (grass) to avoid contamination from the pitch.

    Parameters
    ----------
    frame : np.ndarray
        The full input image (BGR format, as read by OpenCV).
    bbox : tuple[int, int, int, int]
        Bounding box of the player in (x, y, width, height) format.

    Returns
    -------
    np.ndarray | None
        An array containing [dominant_hue, mean_saturation, mean_value].
        Returns None if no valid pixels remain after filtering.
    """

    x, y, w, h = map(int, bbox)
    crop = frame[int(y):int(y + h), int(x):int(x + w)]

    # Skip empty crops (e.g., bounding boxes outside the frame)
    if crop.size == 0:
        return None

    # Convert the cropped region from BGR to HSV color space
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    # Create a mask to remove the green background (grass)
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])
    mask_green = cv2.inRange(hsv, lower_green, upper_green)
    mask = cv2.bitwise_not(mask_green)

    # Compute histograms for the Hue and Saturation channels
    hist_h = cv2.calcHist([hsv], [0], mask, [16], [0, 180])
    hist_s = cv2.calcHist([hsv], [1], mask, [16], [0, 256])

    # Normalize and concatenate both histograms into a single feature vector
    hist_h = cv2.normalize(hist_h, hist_h).flatten()
    hist_s = cv2.normalize(hist_s, hist_s).flatten()

    feature_vec = np.concatenate([hist_h, hist_s])
    return feature_vec


def assign_team_color(team: int) -> int:
    """
    Keep team color consistency across frames.
    Once a player ID has been linked to a team, reuse that color assignment.

    Parameters
    ----------
    team : int
        Index of the cluster in which the player was classified
    """
    if team == 0:
        color = (255, 0, 0)  # Team A -> Red
    elif team == 1:
        color = (0, 0, 255)  # Team B -> Blue
        
    return color


def fix_team_labels(
    current_assignments: dict[str, int | str],
    previous_assignments: Optional[dict[str, int | str]],
) -> tuple[dict[str, int | str], bool]:
    """
    Detects and corrects potential team label inversion (0 ↔ 1)
    between consecutive frames, based on players that appear in both.

    Parameters
    ----------
    current_assignments : dict[str, int | str]
        Mapping of player IDs to team labels for the current frame.
        Example: {"player_1": 0, "player_2": 1, "player_3": "ref"}
    previous_assignments : Optional[dict[str, int | str]]
        Mapping of player IDs to team labels for the previous frame.
        Example: {"player_1": 1, "player_2": 0}

    Returns
    -------
    tuple[dict[str, int | str], bool]
        - fixed_assignments : dict[str, int | str]
            Current assignments possibly corrected for label inversion.
        - swapped : bool
            True if team labels (0 ↔ 1) were swapped to match previous frame consistency.
    """
    # No previous frame to compare — nothing to fix
    if not previous_assignments:
        return current_assignments, False

    # IDs that exist in both current and previous frame
    common_ids = set(current_assignments.keys()) & set(previous_assignments.keys())
    if not common_ids:
        return current_assignments, False

    # Count how many players kept the same label vs. changed
    same = sum(current_assignments[i] == previous_assignments[i] for i in common_ids)
    diff = len(common_ids) - same

    # If most common players have flipped labels → invert team IDs (0 ↔ 1)
    if diff > same:
        fixed_assignments = {
            pid: (1 - team if isinstance(team, int) else team)
            for pid, team in current_assignments.items()
        }
        swapped = True
    else:
        fixed_assignments = current_assignments
        swapped = False

    return fixed_assignments, swapped


def cluster_teams(
    frame: np.ndarray,
    frame_idx: int,
    frame_data: dict,
    prev_centroids: Optional[np.ndarray] = None,
    prev_team_assignments: Optional[dict] = None,
    n_clusters: int = 2,
) -> Tuple[Optional[np.ndarray], list, dict]:
    """
    Cluster players into teams 0 and 1 using K-Means based on color features,
    and identify referees as chromatic outliers. The method maintains team
    consistency across frames by comparing current assignments to previous
    frame assignments and correcting team ID swaps.

    Parameters
    ----------
    frame : np.ndarray
        Current video frame (in BGR format).
    frame_idx : int
        Index of the current frame in the video sequence.
    frame_data : dict
        Dictionary containing YOLO/DeepSORT detections for the current frame.
        Expected format:
        {
            "frame": <int>,
            "objects": [
                {"id": "player_1", "class": 0, "bbox": [x, y, w, h], ...},
                {"id": "ball_1", "class": 32, "bbox": [x, y, w, h], ...},
                ...
            ]
        }
    prev_centroids : Optional[np.ndarray], default=None
        Centroids of the team color clusters from the previous frame.
        Used for temporal consistency and to reduce flickering.
    prev_team_assignments : Optional[dict], default=None
        Dictionary mapping player IDs to team labels from the previous frame.
        Example: {"player_1": 0, "player_2": 1}
    n_clusters : int, default=2
        Number of teams to cluster (typically 2).

    Returns
    -------
    Tuple[Optional[np.ndarray], list, dict]
        - Updated centroids for team color clusters.
        - List of valid player detections (those with color features extracted).
        - Dictionary of current team assignments by player ID.
    """

    # Filter only player detections
    player_boxes = [obj for obj in frame_data["objects"] if obj["class"] == 0]
    if len(player_boxes) < n_clusters:
        return prev_centroids, [], prev_team_assignments

    # Extract color features from each player (ignore green grass) 
    colors, valid_players = [], []
    for player in player_boxes:
        color_feat = extract_color_features(frame, player["bbox"])
        if color_feat is not None:
            colors.append(color_feat)
            valid_players.append(player)

    if len(colors) < n_clusters:
        return prev_centroids, valid_players, prev_team_assignments

    colors = np.array(colors)

    # Run or update K-Means clustering 
    # Recalculate centroids every N_FRAMES_CENTROID frames or if none exist
    if prev_centroids is None or frame_idx % N_FRAMES_CENTROID == 0:
        kmeans = KMeans(n_clusters=n_clusters, n_init=N_INIT_K_MEANS, random_state=42)
        team_labels = kmeans.fit_predict(colors)
        prev_centroids = kmeans.cluster_centers_
    else:
        # Assign players to nearest previous centroids (for temporal stability)
        dist = np.linalg.norm(colors[:, None, :] - prev_centroids[None, :, :], axis=2)
        team_labels = np.argmin(dist, axis=1)

    # Referee detection (chromatic outlier) 
    _, distances = pairwise_distances_argmin_min(colors, prev_centroids)
    mean_dist, std_dist = np.mean(distances), np.std(distances)

    current_team_assignments = {}
    for i, player in enumerate(valid_players):
        player_id = player.get("id", None)
        # Identify referee as outlier (color far from both centroids)
        if distances[i] > mean_dist + 1.4 * std_dist:
            team = "ref"
        else:
            team = int(team_labels[i])
        if player_id:
            current_team_assignments[player_id] = team

    # Correct possible label inversion (0 ↔ 1) 
    current_team_assignments, swapped = fix_team_labels(
        current_team_assignments, prev_team_assignments
    )

    # Assign colors and store results in player data 
    for i, player in enumerate(valid_players):
        player_id = player.get("id", None)

        if player_id:
            team = current_team_assignments.get(player_id, int(team_labels[i]))
        else:
            team = int(team_labels[i])

        if team == "ref":
            color = (0, 0, 0)  # Referee = Black
        else:
            color = assign_team_color(team)

        player["team"] = team
        player["color"] = color

    # Add class 'sports ball' omited before
    valid_players.extend([obj for obj in frame_data["objects"] if obj["class"] == 32])
    return prev_centroids, valid_players, current_team_assignments


def process_detections(
    model_prediction: Any,
    frame_idx: int,
    out_video_writer: Any,
    out_jsonl_file_writer: IO[str],
    tracker: Any,
    team_clustering: bool = False,
    prev_centroids: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """
    Process a single video frame: handle detections, tracking and
    team clustering is specified. It also records this info as a row 
    in a jsonl file and as an image in new video annotated.

    This function is the core per-frame step of the pipeline. It performs:
      1. YOLO predictions reading. They contain the instances detection: persons + ball.
      2. DeepSORT tracking to maintain player IDs.
      3. Optional team clustering (using KMeans on player colors).
      4. Rendering of bounding boxes and labels on the frame.
      5. Writing annotated frame to video and structured data to JSONL.

    Parameters
    ----------
    model_prediction : Any
        YOLO model output for the current frame (Ultralytics `Results` object).
    frame_idx : int
        Index of the current frame (used for centroid refresh, etc.).
    out_video_writer : Any
        OpenCV `cv2.VideoWriter` instance to write annotated frames.
    out_jsonl_file_writer : IO[str]
        Open text file handle for writing frame metadata in JSONL format.
    tracker : Any
        DeepSORT tracker instance (required if `tracking=True`).
    team_clustering : bool, default=False
        Whether to perform KMeans-based team color clustering.
    prev_centroids : Optional[np.ndarray], default=None
        Centroids from previous clustering step; used to stabilize team labels.

    Returns
    -------
    Optional[np.ndarray]
        Updated team color centroids for use in the next frame.
    """

    orig_frame = model_prediction.orig_img
    frame_data = {"frame": frame_idx, "objects": []}

    # Persons and Ball Tracking 
    tracked_objects = tracker.update(model_prediction, orig_frame)
    for obj in tracked_objects:
        x1, y1, x2, y2 = obj["bbox"]
        cls = obj["class"]
        track_id = obj.get("track_id", None)

        frame_data["objects"].append({
            "id": f"player_{track_id}" if cls == 0 else f"ball_{track_id}",
            "class": int(cls),
            "bbox": [x1, y1, x2 - x1, y2 - y1],
            "team": None
        })

    # Team Clustering 
    if team_clustering:
        prev_centroids, valid_players, prev_team_assignments = cluster_teams(
            orig_frame,
            frame_idx,
            frame_data,
            prev_centroids,
            getattr(process_detections, "prev_team_assignments", None),
        )

        # Save current team assignments as static attribute (for next frame)
        process_detections.prev_team_assignments = prev_team_assignments

        # Update player data after clustering
        frame_data["objects"] = valid_players

    # Draw Bounding Boxes, Labels, and Colors 
    players_list = []
    refs_list = []
    ball_loc = None
    for obj in frame_data["objects"]:
        x, y, w, h = map(int, obj["bbox"])
        cls, team, obj_id = obj["class"], obj.get("team", None), obj.get("id", "?")
        color = obj.get("color", (255, 255, 255)) # White

        if cls == 32:
            color, label = (0, 255, 255), f"Ball | {obj_id}"  # Yellow
            ball_loc = (x, y, w, h)
        else:
            if team == "ref":
                color, team_label = (0, 0, 0), "Referee"  # Black
                refs_list.append({
                    "id": obj_id,
                    "bbox": [x, y, w, h]
                })
            elif isinstance(team, int):
                team_label = f"Team {team}"
                players_list.append({
                    "id": obj_id,
                    "team": team,
                    "bbox": [x, y, w, h]
                })
            else:
                team_label = "Person"
                players_list.append({
                    "id": obj_id,
                    "team": team,
                    "bbox": [x, y, w, h]
                })
            label = f"{team_label} | {obj_id}"

        cv2.rectangle(orig_frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(orig_frame, label, (x, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    # Save Outputs
    structured_frame = {
        "frame": frame_idx,
        "ball_loc": ball_loc,
        "players": players_list,
        "refs": refs_list
    }
    out_video_writer.write(orig_frame)
    out_jsonl_file_writer.write(json.dumps(structured_frame) + "\n")

    return prev_centroids


def main():
    """Main entry point"""
    """
    Main entry point for the video processing pipeline.

    Loads a YOLO model (with optional DeepSORT tracker), processes each frame of a given video,
    applies optional team clustering for consistent player labeling, and saves annotated results
    to both video and JSONL formats.

    Workflow
    --------
    1. Parse input arguments.
    2. Initialize YOLO model and optional tracker.
    3. Open video stream and prepare output writers.
    4. Process each frame sequentially using `process_detections`.
    5. Write annotated video and JSONL data to disk.
    6. Handle errors and gracefully release resources.

    Returns
    -------
    None
        Writes outputs to files; logs processing information to console.

    Raises
    ------
    Exception
        Any unexpected runtime error during model inference or file I/O.
    """
    args = parse_arguments()
    video_path = args.video_path
    yolo_version = args.yolo_version
    team_clustering = args.team_clustering

    try:
        # --- Initialize Model and Tracker ---
        model = YOLO(yolo_version)
        tracker = DeepSortTracker()

        # --- Prepare Video and Output Writers ---
        prev_centroids = None  # Used to avoid recalculating KMeans centroids per each frame
        cap, out_video_writer, out_jsonl_file_writer, output_video_file, output_jsonl_file = initialize_video_io(video_path)

        frame_idx = 0

        # --- Frame-by-Frame Processing Loop ---
        for model_prediction in model.predict(
            source=video_path,
            stream=True,
            conf=CONF_THRESH,
            iou=IOU_THRESH,
            imgsz=IMG_SIZE,
            device=DEVICE,
        ):
            # --- Detect, track, cluster and record results ---
            frame_idx += 1
            prev_centroids = process_detections(
                model_prediction,
                frame_idx,
                out_video_writer,
                out_jsonl_file_writer,
                tracker,
                team_clustering,
                prev_centroids,
            )

        # --- Clean Up and Finalize ---
        out_jsonl_file_writer.close()
        out_video_writer.release()
        cap.release()

        logger.info("✅ Processing completed successfully.")
        logger.info(f"Annotated video -> {output_video_file}")
        logger.info(f"JSONL data -> {output_jsonl_file}")

    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        raise

# ----------------------- PARSE ARGS -----------------------
def parse_arguments() -> argparse.Namespace:
    """
    Parse command-line arguments for the YOLO + DeepSORT + Team Clustering pipeline.

    Returns:
        argparse.Namespace: Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="YOLO + DeepSORT + Team Clustering pipeline."
    )

    parser.add_argument(
        "--video_path",
        type=str,
        default="inputs/clip_3.mp4",
        help="Path to the input video file."
    )

    parser.add_argument(
        "--yolo_version",
        type=str,
        default="yolo11n.pt",
        help="YOLO model version or checkpoint path (e.g., 'yolo11n.pt')."
    )

    parser.add_argument(
        "--team_clustering",
        type=lambda x: str(x).lower() in ["true", "1", "yes"],
        default=True,
        help="Enable or disable color-based team clustering. (true/false)"
    )

    return parser.parse_args()


# ----------------------- ENTRY POINT -----------------------
if __name__ == "__main__":
    main()
