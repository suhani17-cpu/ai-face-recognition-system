import cv2
import os
import numpy as np

DATASET_PATH = r"C:\Users\Asus\Downloads\dataset\dataset\faces"   # folder: dataset/person1, person2...

IMG_SIZE = 64

faces = []
labels = []
label_map = {}
label_id = 0

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

for person in os.listdir(DATASET_PATH):
    person_path = os.path.join(DATASET_PATH, person)

    if not os.path.isdir(person_path):
        continue

    label_map[label_id] = person

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)

        img = cv2.imread(img_path)
        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        detected = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in detected:
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))

            faces.append(face.flatten())
            labels.append(label_id)

    label_id += 1

faces = np.array(faces)
labels = np.array(labels)

np.save("faces.npy", faces)
np.save("labels.npy", labels)

print("✅ Data loaded:", faces.shape)
img = img / 255.0