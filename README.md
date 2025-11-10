# Soccer Players, Referees and Ball Tracking and Team Clustering

## Project Overview

This **Computer Vision (CV)** project provides a pipeline for analyzing soccer video footage. The system uses **OpenCV**, **DeepSORT**, **sklearn**, and **YOLO models** to process videos and extract structured data through several core stages: **object detection** (identifying all the people and the ball on the field), **Multi-Object Tracking (MOT)** to maintain entity identity across frames, and **color-based clustering** for team classification and referee identification. It also allows you to fine-tune any YOLO model, test and save it.

The system performs:
* **Model Fine-Tuning:** Training any **YOLO** model with your custom soccer dataset, allowing for **hyperparameter tuning**, model evaluation and secure saving for later use.
* **Object Detection:** Precisely identifying and localizing all **the people**, and the **soccer ball** on the field.
* **Multi-Object Tracking (MOT):** Assigning a unique ID to each entity and maintaining its identity across video frames.
* **Clustering:** Categorizing detected people into specific teams or the referee.

---

## Installation and Setup

It is **highly recommended** to set up a virtual environment to manage project dependencies and prevent conflicts with system packages.

### Prerequisites
* [Python](https://www.python.org/downloads/) (3.11.0 recommended)

### Step-by-Step Installation

1.  **Create a Virtual Environment**
    Navigate to the project's root directory and create a virtual environment named `.venv`:
    ```bash
    python -m venv .venv
    ```

2.  **Activate the Environment**
    * **macOS/Linux:**
        ```bash
        source .venv/bin/activate
        ```
    * **Windows (Command Prompt):**
        ```bash
        .venv\Scripts\activate.bat
        ```
    * **Windows (PowerShell):**
        ```bash
        .venv\Scripts\Activate.ps1
        ```

3.  **Install Dependencies**
    Install the project and its required libraries as an **editable package** using `pip install -e .`. This ensures all local changes are immediately reflected without re-installation.
    ```bash
    pip install -e .
    ```

---

## Project Structure and Data

### Input Videos
All video files intended for analysis should be placed inside the **`inputs/`** directory.

### Output Files
All generated files will be saved in the **`outputs/`** directory. This includes:
* The final YOLO model after fine-tuning.
* The tracking and clustering analysis files.
* The annotated video output.

### Dataset
All folders, images, and files necessary for training and validation of the YOLO model must be contained within a **`dataset/`** directory (or a directory specified by the `--dataset` flag).

The structure for a typical **YOLO dataset** is organized as follows:

| Directory/File | Description |
| :--- | :--- |
| **`data.yaml`** | The YAML configuration file that defines the location of the `train` and `val` directories, and the list of class names (e.g., `player`, `referee`, `ball`). |
| **`train/images/`** | Training subset images. |
| **`train/labels/`** | Annotations (`.txt`) for the training images. |
| **`val/images/`** | Validation subset images. |
| **`val/labels/`** | Annotations (`.txt`) for the validation images. | 

---

## Usage

The project features two primary scripts: `fine_tune_yolo.py` and `players_ball_tracking.py`.

### 1. Model Training, Tuning, and Saving (`fine_tune_yolo.py`)

This script executes a complete **Machine Learning workflow**: it **trains** a base YOLO model from scratch, optionally **tunes** its hyperparameters, **evaluates** performance, and saves the **best-performing model** for later use.

#### Execution Syntax

The script requires you to specify the **YOLO version** and the path to your **dataset configuration file** (`data.yaml`).

```bash
python fine_tune_yolo.py --yolo_version yolo11n.pt --dataset path/to/your/data.yaml
```
---

### 2. Player and Ball Tracking Analysis (`players_ball_tracking.py`)

This is the main analysis script. It executes the full **Detection, Tracking (DeepSORT), and Clustering** pipeline on a video file. It processes the video frame-by-frame, applying the chosen YOLO model to detect, track and identify the ball, players, teams and referee.

#### Execution Syntax

The script requires the path to the **input video** and the **YOLO model checkpoint**.

```bash
python players_ball_tracking.py --video_path inputs/my_game.mp4 --yolo_version outputs/best_yolo.pt --team_clustering True
```