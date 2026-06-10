import torch
import cv2
import numpy as np
import os

print("🚀 Starting Face Recognition...")

# =========================
# MODEL (SAME AS TRAINING)
# =========================
class CNN_Model(torch.nn.Module):
    def __init__(self, num_classes):
        super(CNN_Model, self).__init__()

        self.conv = torch.nn.Sequential(
            torch.nn.Conv2d(1,32,3,padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),

            torch.nn.Conv2d(32,64,3,padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),

            torch.nn.Conv2d(64,128,3,padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2)
        )

        self.fc = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(128*8*8,256),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.5),
            torch.nn.Linear(256,num_classes)
        )

    def forward(self,x):
        return self.fc(self.conv(x))


# =========================
# LABEL MAP
# =========================
dataset_path = r"C:\Users\Asus\Downloads\dataset\dataset\faces"

label_map = {}
for i, name in enumerate(os.listdir(dataset_path)):
    label_map[i] = name

num_classes = len(label_map)

print("Classes:", label_map)

# =========================
# LOAD MODEL
# =========================
model = CNN_Model(num_classes)
model.load_state_dict(torch.load("face_model.pth"))
model.eval()

print("✅ Model Loaded")

# =========================
# FACE DETECTOR
# =========================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# =========================
# CAMERA
# =========================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("❌ Camera not working")
    exit()

print("🎥 Camera ON — Press Q to exit")

# =========================
# LOOP
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]

        # 🔥 PREPROCESS (same as training)
        face = cv2.resize(face, (64,64))
        face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        face = face / 255.0
        face = torch.tensor(face).unsqueeze(0).unsqueeze(0).float()

        # prediction
        with torch.no_grad():
            output = model(face)
            _, pred = torch.max(output, 1)

        name = label_map[pred.item()]

        # draw box + name
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.putText(frame, name, (x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()