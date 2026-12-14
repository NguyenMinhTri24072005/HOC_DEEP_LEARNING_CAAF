import numpy as np

a = np.array([[1, 2, 3], 
                [4, 5, 6]])

print(a.sum())
print(a.sum(axis=0))
print(a.sum(axis=1))
print(a.max(axis=1), a.argmax(axis=1))

m = np.zeros((3, 4, 4), dtype=np.uint8)

print(m)
m[1, 1:3, 1:3] = 1
print()
print(m)
m[2, 1, 1] = 1
print(m.sum(axis=(1,2)))
zs, ys, xs = np.nonzero(m)
print(zs, ys, xs)


print(f"this is exercise 5 {a.mean(axis=0)}")