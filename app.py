from flask import Flask, render_template, Response, jsonify
import cv2
import threading
from utils.detector import detect_fire_smoke

app = Flask(__name__)

# ================= GLOBALS =================
camera = None
camera_on = False
lock = threading.Lock()


# ================= ROUTES =================
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/live")
def live():
    return render_template("live.html")


@app.route("/about")
def about():
    return render_template("about.html")


# ================= VIDEO STREAM =================
def gen_frames():
    global camera, camera_on

    while True:
        with lock:
            # 🔴 EXIT generator when camera stops
            if not camera_on or camera is None:
                break

            success, frame = camera.read()
            if not success:
                continue

        frame = detect_fire_smoke(frame)

        ret, buffer = cv2.imencode(".jpg", frame)
        frame = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
        )


@app.route("/video_feed")
def video_feed():
    if not camera_on:
        return "", 204  # No Content

    return Response(
        gen_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# ================= CAMERA CONTROLS =================
@app.route("/start_camera", methods=["POST"])
def start_camera():
    global camera, camera_on

    with lock:
        if not camera_on:
            camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            camera_on = True

    return jsonify({"status": "started"})


@app.route("/stop_camera", methods=["POST"])
def stop_camera():
    global camera, camera_on

    with lock:
        camera_on = False

        if camera is not None:
            camera.release()
            camera = None

    return jsonify({"status": "stopped"})


# ================= MAIN =================
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True, threaded=False)
