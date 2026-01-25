import numpy as np
import os

base_path = "/Users/amar/Codes/NeuroTrack/[Public] Dataset + Challenge Statement/Dataset/Training"
x_file = os.path.join(base_path, "X_train_1.npy")
y_file = os.path.join(base_path, "y_train_1.npy")

print(f"Loading {x_file}...")
X = np.load(x_file)
print(f"X shape: {X.shape}")
print(f"X dtype: {X.dtype}")
print(f"X min: {X.min()}, X max: {X.max()}, X mean: {X.mean()}")

print(f"Loading {y_file}...")
y = np.load(y_file, allow_pickle=True)
print(f"y shape: {y.shape}")
print(f"y dtype: {y.dtype}")
print(f"y unique values: {np.unique(y)}")
print(f"first 5 labels: {y[:5]}")
