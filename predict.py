import os
import json
from ultralytics import YOLO
from tqdm import tqdm
import argparse

CONFIDENCE_THRESHOLD = 0.25

def run_inference(input_dir, output_file):

    MODEL_PATH = "saved_models/model.safetensors"

    print("Loading model:", MODEL_PATH)
    model = YOLO(MODEL_PATH)
    print("Model loaded.")

    all_predictions = []

    video_folders = sorted([f for f in os.listdir(input_dir)
                            if os.path.isdir(os.path.join(input_dir, f))])

    print(f"Found {len(video_folders)} videos")

    for video_folder_name in tqdm(video_folders, desc="Processing videos"):
        video_path = os.path.join(input_dir, video_folder_name, "drone_video.mp4")

        if not os.path.exists(video_path):
            print(f"Warning: missing drone_video.mp4 in {video_folder_name}")
            continue

        video_bboxes = []

        results_generator = model.predict(
            video_path,
            stream=True,
            conf=CONFIDENCE_THRESHOLD,
            verbose=False
        )

        for frame_idx, results in enumerate(results_generator):
            xyxy_boxes = results.boxes.xyxy.cpu().numpy()

            for box in xyxy_boxes:
                x1, y1, x2, y2 = box
                video_bboxes.append({
                    "frame": frame_idx,
                    "x1": int(round(x1)),
                    "y1": int(round(y1)),
                    "x2": int(round(x2)),
                    "y2": int(round(y2)),
                })

        detections = [{"bboxes": video_bboxes}] if video_bboxes else []
        all_predictions.append({
            "video_id": video_folder_name,
            "detections": detections
        })

    with open(output_file, "w") as f:
        json.dump(all_predictions, f, indent=4)

    print(f"Saved predictions to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    run_inference(args.input, args.output)
