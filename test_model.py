from ultralytics import YOLO
import cv2

model = YOLO("model/fire_smoke.pt")

img = cv2.imread("test.jpg")  # put any fire image here
results = model(img, conf=0.05)

results[0].show()
