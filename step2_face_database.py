import numpy as np

X = np.load("faces.npy")
y = np.load("labels.npy")

print("Data shape:", X.shape)
print("Labels shape:", y.shape)