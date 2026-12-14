import numpy as np
x = np.array([-900, 30, 50, -850, 45])
g = np.array([0, 1, 1, 0, 0])

pred = x > -400
print(pred)
print(x[pred])
print(pred.sum())
print(x[g == 1].mean())
inter = (pred & (g == 1)).sum()
print(inter, (~pred).sum())
print(2*inter/(pred.sum() + g.sum()))

print(f" this is exercise 4: {((x > -100) & (x < 100)).sum()}")
