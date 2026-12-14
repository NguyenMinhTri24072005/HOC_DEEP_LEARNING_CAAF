import numpy as np

a = np.array([[1, 2, 3], 
                [4, 5, 6]])
print(f"shape: {a.shape}, ndim: {a.ndim}, size: {a.size}, dtype: {a.dtype}")

z = np.zeros((2, 3), dtype=np.float32)
print(z)
print(z.dtype, z.nbytes)

r = np.arange(6).reshape(2,3)
print(r)

m = np.array([0, 1, 1]).astype(np.uint8)
print(m, m.dtype, m.nbytes)
print(np.array([1.7, -0.2]).astype(np.int32))


print('this is exercise 2')
x = np.full((3, 4), -1000.0).astype(np.float32)
print(x.shape, x.dtype, x.nbytes)