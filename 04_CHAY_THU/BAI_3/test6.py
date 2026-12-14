import numpy as np

r = np.arange(6)
print(r.reshape(2,3))
print(r.reshape(3, -1).shape)

a = np.array([[1,2,3], [4, 5, 6]])
print(a.reshape(3,2))
print(a)
print(a.T)

x = np.array([1,2,3])
print(x.shape, x[np.newaxis].shape, x[:, np.newaxis].shape)

p = np.zeros((2, 2))
print(p, p.shape)
print(np.stack([p,p,p]), np.stack([p, p, p]).shape)
print(np.concatenate([p, p, p]),np.concatenate([p, p, p]).shape)

ps = [np.full((2,2), i) for i in range(4)]
batch = np.stack(ps)[:, np.newaxis]
print(batch)
print(f"This is exercise 6: {batch.shape}")