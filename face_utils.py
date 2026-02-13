import cv2
import numpy as np

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def analyze_face(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    if len(faces) == 0:
        return "No Face", "Unknown"

    brightness = np.mean(gray)

    if brightness > 145:
        return "Happy", "Low"
    elif brightness > 105:
        return "Neutral", "Medium"
    else:
        return "Sad", "High"