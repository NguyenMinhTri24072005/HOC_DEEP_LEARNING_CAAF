import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, torch, torch.nn.functional as F
from torch import nn
from fakect import make_fake_ct
torch.manual_seed(0)
a = np.array([[1., 2.], [3., 4.]], dtype=np.float32)
t = torch.from_numpy(a); a[0, 0] = 100; print("shared", t[0, 0].item())
t2 = torch.tensor(a); a[0, 0] = 1; print("copy", t2[0, 0].item(), torch.tensor([1, 2]).dtype, torch.tensor([1., 2.]).dtype)
x = torch.randn(4, 32, 16, 16)
print(x.mean(dim=(2, 3)).shape, nn.AdaptiveAvgPool2d(1)(x).shape, nn.AdaptiveAvgPool2d(1)(x).flatten(1).shape)
img = torch.zeros(64, 64); print(img.unsqueeze(0).shape, img.unsqueeze(0).unsqueeze(0).shape, img[None, None].shape, torch.zeros(1, 1, 64, 64).squeeze().shape)
hwc = torch.zeros(8, 64, 64, 3); print(hwc.permute(0, 3, 1, 2).shape)
# dice per sample
gt = torch.zeros(2, 1, 4, 4); gt[:, :, 1:3, 1:3] = 1
pr = gt.clone(); pr[0, 0, 2, 2] = 0
inter = (pr * gt).sum(dim=(1, 2, 3)); d = 2 * inter / (pr.sum(dim=(1, 2, 3)) + gt.sum(dim=(1, 2, 3)))
print("dice per sample", d)
# soft dice with probabilities
prob = torch.full((1, 1, 4, 4), 0.1); prob[0, 0, 1:3, 1:3] = 0.9
g1 = gt[:1]
eps = 1e-6
ds = (2 * (prob * g1).sum(dim=(1, 2, 3)) + eps) / (prob.sum(dim=(1, 2, 3)) + g1.sum(dim=(1, 2, 3)) + eps)
print("soft dice", ds, "loss", 1 - ds.mean())
# attention
q = torch.tensor([[[1., 0.], [0., 1.], [1., 1.]]]); k = q.clone(); v = torch.tensor([[[1., 0.], [0., 2.], [3., 3.]]])
A = torch.softmax(q @ k.transpose(1, 2) / 2 ** 0.5, dim=-1); print("A", A, A.sum(-1)); print("out", A @ v)
print("PAM bytes", 4096 * 4096 * 4, 4096 * 4096 * 4 / 2**20, 16 * 4096 * 4096 * 4 / 2**30)
# shape trace
xx = torch.zeros(1, 32, 64, 64)
for cin, cout in [(32, 64), (64, 128), (128, 256)]:
    xx = nn.Conv2d(cin, cout, 3, stride=2, padding=1)(xx); print(tuple(xx.shape))
up = nn.ConvTranspose2d(256, 256, 2, stride=2)(xx); print("up", tuple(up.shape)); print("cat", tuple(torch.cat([up, torch.zeros(1, 128, 16, 16)], dim=1).shape))
w = torch.tensor(2.0, requires_grad=True); y = w * 3; print(y.requires_grad)
with torch.no_grad():
    y2 = w * 3
print(y2.requires_grad)
