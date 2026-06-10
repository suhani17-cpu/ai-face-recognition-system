import os
import cv2
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

# 📌 DATASET PATH
dataset_path = "C:/Users/Asus/Downloads/dataset/dataset/faces"

images = []
labels = []
label_map = {}

label_id = 0

# 📌 LOAD DATA
for person in os.listdir(dataset_path):
    person_path = os.path.join(dataset_path, person)

    if not os.path.isdir(person_path):
        continue

    label_map[label_id] = person

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        img = cv2.resize(img, (64,64))
        images.append(img.flatten())
        labels.append(label_id)

    label_id += 1

X = np.array(images)
y = np.array(labels)

print("Total images:", len(X))

# 📌 SCALE DATA (IMPORTANT 🔥)
scaler = StandardScaler()
X = scaler.fit_transform(X)

# 📌 PCA (reduce noise + improve accuracy)
pca = PCA(n_components=100)
X_pca = pca.fit_transform(X)

# 📌 SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y, test_size=0.2, random_state=42
)

# 📌 ANN MODEL (TUNED 🔥)
model = MLPClassifier(
    hidden_layer_sizes=(256, 128),   # deeper network
    activation='relu',
    solver='adam',
    max_iter=500,
    learning_rate_init=0.001
)

# 📌 TRAIN
model.fit(X_train, y_train)

# 📌 ACCURACY
acc = model.score(X_test, y_test)
print("🔥 STEP 4 ANN Accuracy:", acc * 100)