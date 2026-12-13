import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, torch, torch.nn.functional as F
from fakect import make_fake_ct
vol, mask = make_fake_ct()
cy, cx = 60, 70
X = np.stack([(np.clip(vol[z, cy-32:cy+32, cx-32:cx+32], -1000, 400) + 1000) / 1400 for z in range(7, 14)])[:, None].astype(np.float32)
Y = np.stack([mask[z, cy-32:cy+32, cx-32:cx+32] for z in range(7, 14)])[:, None].astype(np.float32)
x, y = torch.from_numpy(X), torch.from_numpy(Y)
def dice(p, g): return round((2 * (p * g).sum() / (p.sum() + g.sum() + 1e-6)).item(), 3)
def train(xs, ys, steps=500, lr=0.5):
    w = torch.zeros(1, requires_grad=True); b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=lr); hist = []
    for step in range(steps):
        p = torch.sigmoid(w * xs + b); loss = F.binary_cross_entropy(p, ys)
        opt.zero_grad(); loss.backward(); opt.step(); hist.append(loss.item())
    return w, b, hist
for name, tr in [("all 7", [0,1,2,3,4,5,6]), ("no vessel", [0,1,5,6])]:
    w, b, h = train(x[tr], y[tr])
    with torch.no_grad():
        p_all = torch.sigmoid(w * x + b)
    print(name, "loss", [round(h[i], 4) for i in (0, 50, 100, 250, 499)], "w", round(w.item(),2), "b", round(b.item(),2),
          "thrHU", round(-b.item()/w.item()*1400-1000), "dice train", dice((torch.sigmoid(w*x[tr]+b) > .5).float(), y[tr]),
          "dice z10", dice((p_all[3:4] > .5).float(), y[3:4]), "npred z10", int((p_all[3] > .5).sum()), "p bright", round(p_all[3][y[3]==1].mean().item(),3))
