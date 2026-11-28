"""Export 64 real calibration images for the edge run (no medmnist needed on the device)."""
import numpy as np
from medmnist import BloodMNIST

tr = BloodMNIST(split="train", size=28, download=False)
va = BloodMNIST(split="val", size=28, download=False)
xtr = tr.imgs.astype(np.float32) / 255.0
mu = xtr.mean(axis=(0, 1, 2), keepdims=True)
sd = xtr.std(axis=(0, 1, 2), keepdims=True) + 1e-6
xv = ((va.imgs.astype(np.float32) / 255.0 - mu) / sd).astype(np.float32)
x = np.transpose(xv[:64], (0, 3, 1, 2)).astype(np.float32)
np.savez_compressed("calib64.npz", x=x, mu=mu.squeeze(), sd=sd.squeeze())
print("calib64.npz", x.shape, x.dtype)
