import numpy as np

a = np.array([[1, 2, 3], [4, 5 ,6]])

print(a + 100)
print(a*np.array([1, 0, -1]))
print(a - a.mean(axis=0))


try:
    a + np.array([1, 2])
except ValueError as e:
    print("lỗi: ", e)
print(a+np.array([[10], [20]]))


x = np.ones((2, 3, 2, 2))
s = np.array([[1, 2, 3], [0, 0, 1]])
print(s.shape)
y = x * s[:, :, None, None]
print(y)