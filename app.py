import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
model = YOLO('yolov8n.pt')
video_path = 'foots.mp4'
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()
tracker = DeepSort(max_age=30)
cap = cv2.VideoCapture(video_path)
out = cv2.VideoWriter('output.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 30, (int(cap.get(3)), int(cap.get(4))))
while True:
    ret, frame = cap.read()
    if not ret:
        print("Done processing video")
        break
    results = model(frame)[0]
    detections = []
    for r in results.boxes:
        x1,y1,x2,y2 = map(int, r.xyxy[0])
        conf = float(r.conf[0])
        cls = int(r.cls[0])
        if cls == 0:
            detections.append(([x1, y1, x2 - x1, y2 - y1], conf, 'person'))
    tracks = tracker.update_tracks(detections, frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue
        track_id = track.track_id
        l,t,r,b = track.to_ltrb()
        cv2.rectangle(frame, (int(l), int(t)), (int(r), int(b)), (0, 255, 0), 2)
        cv2.putText(frame, f'ID: {track_id}', (int(l), int(t) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    out.write(frame)
    
    cv2.imshow('YOLO Model', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Stopped by NR")
        break