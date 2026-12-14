import numpy as np
v = np.arange(24).reshape(2, 3, 4)
print(f"this is full:\n{v}\n")
print(f"this is the second 2D array:\n{v[1]}\n")
print(f"this is the element at position (1, 2, 3):\n{v[1, 2, 3]}\n")
print(f"this is the first column of the first 2D array:\n{v[:, 0, 0]}\n")
print(f"this is a slice of the first 2D array:\n{v[0, 1:3, 1:3]}\n")
print(f"this is the last row of the first 2D array:\n{v[0, -1]}\n")


print('this is exercise 3')
print(v[1, :, 2])
print(v[0, 1:3, 2:4])