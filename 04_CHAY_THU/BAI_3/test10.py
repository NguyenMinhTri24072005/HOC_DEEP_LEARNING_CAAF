import matplotlib.pyplot as plt
import numpy as np

img = np.arange(16).reshape(4, 4)
plt.imshow(img, cmap='gray')
plt.colorbar()
plt.title("Mangr 4x4")
plt.show()

m = np.zeros((4, 4)); m[1:3, 1:3] = 1

plt.imshow(img, cmap='gray')
plt.contour(m, levels=[0.5], colors="red")
plt.show()

epochs = np.arange(1, 6)
train = [0.9, 0.6, 0.45, 0.38, 0.35]
val = [0.95, 0.7, 0.55, 0.52, 0.53]
plt.plot(epochs, train, label= "train")
plt.plot(epochs, val, label= "val")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.show()