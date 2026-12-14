import numpy as np

a = np.arange(6)
v = a[1:4]
v[0] = 100
print(a)

a = np.arange(6)
c = a[1:4].copy()
c[0] = 100
print(a, c)

a = np.arange(6)
s = a[a>2]
s[:]=0

print(a, s)

print(np.shares_memory(a, a[1:4]), np.shares_memory(a, a+1))

a = np.arange(6)
p = a[:2]
p *= 10
print(a)