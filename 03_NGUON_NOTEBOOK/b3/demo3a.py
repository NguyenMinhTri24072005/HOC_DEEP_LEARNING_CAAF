import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import time
import numpy as np
from fakect import make_fake_ct

vol, mask = make_fake_ct()
print("shape", vol.shape, vol.dtype, mask.dtype, vol.ndim, vol.size, vol.nbytes)
print("mask voxels", mask.sum())
print("slices with nodule", np.nonzero(mask.sum(axis=(1, 2)))[0])
print("area per slice", mask.sum(axis=(1, 2)).tolist())
zs, ys, xs = np.nonzero(mask)
print("bbox", zs.min(), zs.max(), ys.min(), ys.max(), xs.min(), xs.max())
c = (zs.mean(), ys.mean(), xs.mean()); print("centroid", c)
cz, cy, cx = (int(round(v)) for v in c)
print("int centroid", cz, cy, cx)
patch = vol[cz, cy - 32:cy + 32, cx - 32:cx + 32]
pm = mask[cz, cy - 32:cy + 32, cx - 32:cx + 32]
print("patch", patch.shape, pm.sum())
img = (np.clip(patch, -1000, 400) + 1000) / 1400
print("img range", img.min(), img.max(), img.dtype)
print("mean HU in nodule", vol[mask == 1].mean(), "outside", vol[mask == 0].mean())
print("pixels > -400 in patch", (patch > -400).sum(), "of which nodule", ((patch > -400) & (pm == 1)).sum())
# batch
patches = [vol[z, cy - 32:cy + 32, cx - 32:cx + 32] for z in range(cz - 3, cz + 4)]
batch = np.stack(patches)[:, np.newaxis]
print("batch", batch.shape)
print("concat", np.concatenate([batch, batch]).shape)
# broadcasting
a = np.array([[1, 2, 3], [4, 5, 6]]); w = np.array([10, 20, 30]); print(a * w)
col = np.array([[1], [2]]); print(a + col)
# matrix
A = np.array([[1, 2, 3], [4, 5, 6]]); B = np.array([[1, 0], [0, 1], [2, 1]])
print(A @ B, (A @ B).shape, A.T.shape)
u = np.array([1, 2, 3]); v = np.array([4, 5, 6]); print(u @ v)
W = np.array([[0.5, -1.0, 2.0], [1.0, 0.0, 1.0]]); xx = np.array([2.0, 1.0, 1.0]); bb = np.array([0.1, -0.2]); print(W @ xx + bb)
# view/copy
p2 = vol[cz, :4, :4]; old = vol[cz, 0, 0]; p2[0, 0] = 999; print("view changed vol", vol[cz, 0, 0]); vol[cz, 0, 0] = old
p3 = vol[cz, :4, :4].copy(); p3[0, 0] = 999; print("copy kept", vol[cz, 0, 0] == old)
# speed
big = np.random.default_rng(1).normal(-500, 300, size=(512, 512)).astype(np.float32)
t = time.perf_counter(); out = np.empty_like(big)
for i in range(512):
    for j in range(512):
        v_ = min(max(big[i, j], -1000.0), 400.0); out[i, j] = (v_ + 1000) / 1400
t1 = time.perf_counter() - t
t = time.perf_counter(); out2 = (np.clip(big, -1000, 400) + 1000) / 1400; t2 = time.perf_counter() - t
print(f"loop {t1:.3f}s vec {t2*1000:.2f}ms ratio {t1/t2:.0f}", np.allclose(out, out2))
