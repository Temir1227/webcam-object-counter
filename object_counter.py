"""Live webcam object counter: YOLOv8 + OpenCV.
Press q in the video window to quit.
"""
from collections import Counter

import cv2
from ultralytics import YOLO

# 1) Load a pretrained detector. "n" = nano: smallest and fastest.
#    First run downloads the weights (~6 MB) automatically.
model = YOLO("yolov8n.pt")

# 2) Open the default webcam (0). On a Mac with an iPhone nearby, try 1 if 0 is wrong.
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Could not open webcam. Check camera permission for Terminal.")

while True:
    ok, frame = cap.read()          # 3) Grab one frame (a numpy array of pixels)
    if not ok:
        break

    # 4) Run detection. conf=0.5 drops guesses the model is less than 50% sure of.
    result = model(frame, conf=0.5, verbose=False)[0]

    # 5) Count detections per class name ("person", "cup", ...).
    class_ids = result.boxes.cls.tolist()
    counts = Counter(result.names[int(c)] for c in class_ids)

    # 6) Draw boxes + labels, then write the counts in the top-left corner.
    annotated = result.plot()
    y = 30
    for name, n in counts.most_common():
        cv2.putText(annotated, f"{name}: {n}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        y += 32
    cv2.putText(annotated, f"total: {sum(counts.values())}", (10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)

    cv2.imshow("Object counter (q to quit)", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
