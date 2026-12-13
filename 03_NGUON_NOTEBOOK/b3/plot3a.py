import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fakect import make_fake_ct

vol, mask = make_fake_ct()
cz, cy, cx = 10, 60, 70
patch = vol[cz, cy - 32:cy + 32, cx - 32:cx + 32]
pm = mask[cz, cy - 32:cy + 32, cx - 32:cx + 32]
img = (np.clip(patch, -1000, 400) + 1000) / 1400

fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
axes[0].imshow(vol[cz], cmap="gray", vmin=-1000, vmax=400)
axes[0].add_patch(plt.Rectangle((cx - 32, cy - 32), 64, 64, fill=False, edgecolor="yellow"))
axes[0].set_title("Lát z = 10 (128 × 128)")
axes[1].imshow(img, cmap="gray", vmin=0, vmax=1)
axes[1].set_title("Patch 64 × 64 đã chuẩn hóa")
axes[2].imshow(img, cmap="gray", vmin=0, vmax=1)
axes[2].contour(pm, levels=[0.5], colors="red", linewidths=1)
axes[2].set_title("Patch + viền mặt nạ")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.savefig("fig3a.png", dpi=80)

losses = [0.9 * 0.95 ** e + 0.05 for e in range(100)]
plt.figure(figsize=(5, 3))
plt.plot(range(1, 101), losses, label="train loss")
plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(); plt.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("loss.png", dpi=80)
print("ok")
