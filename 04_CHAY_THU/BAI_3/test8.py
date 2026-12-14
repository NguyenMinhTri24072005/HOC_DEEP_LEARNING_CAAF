import numpy as np

u = np.array([1, 2, 3])
v = np.array([4, 5, 6])

print(u@v, np.dot(u, v), (u*v).sum())


A = np.array([[1, 2, 3], [4, 5, 6]])
B = np.array([[1, 0], [0, 1], [2, 1]])

print(A@B)
print((B@A).shape)

try:
    A*B
except ValueError as e:
    print("lỗi: ", e)
    
W = np.array([[0.5, -1.0, 2.0], [1.0, 0.0, 1.0]])   # lớp Linear(3, 2)
b = np.array([0.1, -0.2])
X = np.array([[2.0, 1.0, 1.0],              # batch 2 mẫu, mỗi hàng 1 mẫu
              [0.0, 0.0, 1.0]])

print(X@W.T + b)

print(np.array([[1, 2], [3, 4]]) @ np.array([[0, 1], [1, 0]]))