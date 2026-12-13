# Webcam object counter

My first computer vision prototype: a live webcam feed where a pretrained
YOLOv8 detector draws a box around each object it recognises and shows a
running count per class (person, cup, phone...).

## Run it (macOS)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install ultralytics opencv-python
python object_counter.py
```

Allow camera access for Terminal if macOS asks. Press `q` to quit.

## How it works

1. Load `yolov8n.pt`, a small detector pretrained on 80 everyday classes (COCO).
2. Read frames from the webcam with OpenCV.
3. Run detection on each frame, keeping guesses with confidence ≥ 0.5.
4. Count detections per class name and draw the boxes and counts on screen.

## Next

- Count one class only (`classes=[0]` = people).
- Count objects crossing a line using `model.track(...)` IDs.

## First run (Dec 12, 2026)

It saw me, the dining table and a bottle. It did not recognise my phone
charger, because "charger" is not one of the 80 COCO classes. That is the
next problem: training it on my own objects.
