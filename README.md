# BottleCheck

Desktop inspection of bottled water from images, video or a webcam. The app displays per-frame counts and per-bottle decisions. A bottle that stays in view can appear in multiple frames.

## Run on Windows

Source distribution for Python 3.13 with Tkinter and CPU inference. Before launching, provide the following trusted local artifacts under the repository root. Training data, model weights, calibration files and reports are excluded from Git.

- runs/detector/yolov8n_baseline_v2/weights/best.pt
- runs/classifiers/custom_cnn_v3b_seed42/best.pt
- runs/classifiers/mobilenet_baseline_v2/best.pt
- runs/fill_calibration_v5/config.json

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/bottle_inspection_app_3_modes_v3.py --check
.\.venv\Scripts\python.exe scripts/bottle_inspection_app_3_modes_v3.py
```

Choose a webcam, image or video. Select packaging, fill level or combined inspection, then apply the configuration. The interface is in Vietnamese. The check command loads all three models and runs inference on synthetic input without opening the camera.

## How it works

- YOLOv8n localizes each bottle. The app filters detections by confidence and geometry.
- A custom residual CNN or MobileNet scores missing caps, missing labels and bottle damage independently.
- OpenCV extracts edge features. A calibrated row classifier estimates the waterline for Dasani and Vivant bottles. Ambiguous waterlines return UNKNOWN.
- The Tkinter interface overlays decisions and can save an annotated frame.

Built with [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), PyTorch, OpenCV and scikit-learn. See the [Ultralytics licensing terms](https://www.ultralytics.com/license) for YOLO.

