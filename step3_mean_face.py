import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

# Load
X = np.load("pca_features.npy")
y = np.load("labels.npy")

# ✅ FIXED SPLIT (IMPORTANT)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,   # 👈 ye fix rakho
    stratify=y         # 👈 VERY IMPORTANT
)

# ✅ SIMPLE MODEL (same as stable)
model = SVC(
    kernel='rbf',
    C=30,        # 👈 increase from 10
    gamma=0.01   # 👈 fixed value (NOT 'scale')
)

model.fit(X_train, y_train)

acc = model.score(X_test, y_test)
print(f"🔥 Accuracy: {acc * 100:.2f}%")