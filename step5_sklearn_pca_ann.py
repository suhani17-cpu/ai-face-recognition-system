import numpy as np
import joblib
import cv2

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
pca = joblib.load("pca.pkl")

IMG_SIZE = 64

img = cv2.imread("test.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
face = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))

face = face.flatten().reshape(1, -1)

face_pca = pca.transform(face)
face_scaled = scaler.transform(face_pca)

pred = model.predict(face_scaled)

print("Prediction:", pred)