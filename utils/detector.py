from ultralytics import YOLO
import cv2
import winsound
import os

model = YOLO("model/fire_smoke.pt")

fire_frames = 0
alarm_playing = False

ALARM_PATH = os.path.join("assets", "alarm.wav")

def detect_fire_smoke(frame):
    global fire_frames, alarm_playing

    h, w, _ = frame.shape
    results = model(frame, conf=0.40, verbose=False)

    fire_detected = False

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            bw = x2 - x1
            bh = y2 - y1
            area = bw * bh

            # ❌ remove noise
            if area < 3000:
                continue

            # ❌ remove face/body false fire
            if bw > w * 0.6 or bh > h * 0.6:
                continue

            fire_detected = True

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(
                frame,
                "🔥 FIRE DETECTED",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2
            )

    # 🔁 frame confirmation
    if fire_detected:
        fire_frames += 1
    else:
        fire_frames = 0
        if alarm_playing:
            winsound.PlaySound(None, winsound.SND_PURGE)
            alarm_playing = False

    # 🔔 START ALARM
    if fire_frames >= 5 and not alarm_playing:
        winsound.PlaySound(ALARM_PATH, winsound.SND_LOOP | winsound.SND_ASYNC)
        alarm_playing = True

    return frame
