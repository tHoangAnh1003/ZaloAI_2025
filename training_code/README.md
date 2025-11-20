# YOLO-v11 Object Detection Solution

This project implements a custom object detection solution based on the **YOLO-v11** architecture, specifically fine-tuned for detecting a single class of target objects within drone video data.

The entire solution, from data preprocessing and training to inference, is contained within the submitted Docker package.

---

## I. Concept and Methodology

The solution uses the **YOLO-v11 Nano (`yolo11n.pt`)** model, chosen for its efficiency and strong performance on mobile/edge devices.

* **Custom Dataset Generation:** The solution relies on a Python script executed within the notebook to process the raw video data, extract relevant frames, and generate bounding box annotations in the standard YOLO format (normalized coordinates).
* **Data Split:** The data is split on the frame level with a **70% training** ratio and the remaining 30% for validation, ensuring a robust evaluation.
* **Target Class:** The model is trained exclusively to detect a single class: **'target\_object'**.

---

## II. Training Procedure

The training phase is configured to fine-tune the YOLO-v11 model to the specific dataset, incorporating data augmentation to maximize robustness.

### 1. Model and Configuration

| Parameter | Value | Note |
| :--- | :--- | :--- |
| **Model** | `yolo11n.pt` | Pre-trained weights loaded from the Ultralytics repository. |
| **Data Config** | `dataset_modified.yaml` | Dynamically generated YAML file pointing to the required training and validation image directories (e.g., in `/kaggle/input/`). |
| **Epochs** | 25 | The total number of training iterations. |
| **Image Size** | 640 | Standard input resolution (`imgsz`). |
| **Batch Size** | 64 | Number of samples processed per iteration (`batch`). |

### 2. Augmentation Strategy

To simulate real-world variations and improve the model's ability to generalize, the following heavy data augmentations are enabled during the training process:

* **MixUp:** `mixup=0.1`
* **Rotation:** `degrees=15.0`
* **Shear:** `shear=5.0`

---

## III. Inference Procedure

The final stage runs the trained model against the test videos and formats the output into the required JSON structure.

### 1. Execution Flow

1.  The trained model weights (**`last.pt`** from the `drone_training` run) are loaded.
2.  The script iterates through all test video folders located in **`TEST_DATA_DIR`**.
3.  The `model.predict()` function is utilized with **`stream=True`** to efficiently process videos frame-by-frame, minimizing memory usage.
4.  A **`CONFIDENCE_THRESHOLD = 0.25`** is applied to filter out low-confidence detections.

### 2. Output Formatting

* Bounding box coordinates (`xyxy`) are extracted, **rounded, and converted to integers** as required by the submission format.
* The output adheres to the competition's strict JSON format: the final results are saved to **`predictions.json`** containing the `video_id`, `detections`, and nested `bboxes` list for all detected objects across all frames.