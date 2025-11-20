#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import yaml
from ultralytics import YOLO

# --- Configuration ---
TRAIN_IMAGES_DIR = '/kaggle/input/yolo-dataset/drone_data_v2/images/train'
VAL_IMAGES_DIR = '/kaggle/input/yolo-dataset/drone_data_v2/images/val'
CLASS_NAME = 'target_object'
OUTPUT_DIR = 'saved_models'
MODEL_NAME = 'models.safetensors'

yaml_content = {
    'train': TRAIN_IMAGES_DIR,
    'val': VAL_IMAGES_DIR,
    'nc': 1,
    'names': [CLASS_NAME]
}

yaml_path = os.path.join(OUTPUT_DIR, 'dataset.yaml')
os.makedirs(OUTPUT_DIR, exist_ok=True)
with open(yaml_path, 'w') as f:
    yaml.dump(yaml_content, f, default_flow_style=False, sort_keys=False)

print(f"Successfully created dataset YAML at: {yaml_path}")


model = YOLO('yolo11n.pt')
print("Loaded YOLO model for training")

results = model.train(
    data=yaml_path,
    epochs=25,
    imgsz=640,
    batch=64,
    lr0=0.001,
    mixup=0.1,
    degrees=15.0,
    shear=5.0,
    name='drone_training',
    exist_ok=True
)


trained_model_path = 'runs/detect/drone_training/weights/last.pt'

if os.path.exists(trained_model_path):
    final_model_path = os.path.join(OUTPUT_DIR, MODEL_NAME)
    model.export(format='safetensors', file=final_model_path)
    print(f"Trained model exported to: {final_model_path}")
else:
    print("Error: Trained model file not found. Please check training output.")
