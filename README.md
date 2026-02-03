# YOLO Person Tracking (Deep SORT)

This project runs YOLOv8 person detection on a video and tracks people across frames using Deep SORT. It writes an annotated video to `output.mp4` and also displays a live preview window.

## What It Does
- Detects people in each frame using YOLOv8 (`yolov8n.pt`)
- Tracks each person with a unique ID using Deep SORT
- Draws bounding boxes + track IDs on the video
- Saves the result to `output.mp4`

## Project Files
- `app.py`: main script
- `requirements.txt`: Python dependencies
- `yolov8n.pt`: YOLOv8 nano model weights
- `foots.mp4`: input video (default in `app.py`)
- `output.mp4`: processed output video

## Setup
1. Create and activate a virtual environment (optional but recommended).
2. Install dependencies:

```bash
py -m pip install -r requirements.txt
```

Note: `ultralytics` requires PyTorch. If PyTorch is not installed, follow the guidance in `requirements.txt` to install the correct CPU/CUDA build for your machine.

## Run
```bash
py app.py
```

Controls:
- Press `q` to stop early

## Customize
To use a different input video, update this line in `app.py`:
```python
video_path = 'foots.mp4'
```

You can also swap in another YOLOv8 model by changing:
```python
model = YOLO('yolov8n.pt')
```

## Output
The processed video is saved to:
```
output.mp4
```

## Troubleshooting
- If the window does not appear, ensure your Python environment has GUI support for OpenCV.
- If you get CUDA-related errors, install the correct PyTorch build for your GPU (see notes in `requirements.txt`).
