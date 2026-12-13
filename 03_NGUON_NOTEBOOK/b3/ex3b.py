"""Bài tập Bài 3B: tensor PyTorch + bài xem trước huấn luyện mô hình 2 tham số."""
import sys
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from build_common import verify_and_write  # noqa: E402

EX = []


def add(id, part, level, md, starter, solution, check):
    EX.append(dict(id=id, part=part, level=level, md=md.strip(), starter=starter.strip(),
                   solution=solution.strip(), check=check.strip()))


SETUP = '''
# ---- Thư viện và dữ liệu giả lập dùng cho cả notebook ----
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
import matplotlib.pyplot as plt

torch.manual_seed(0)

def make_fake_ct(shape=(20, 128, 128), center=(10, 60, 70), radius=6.0, seed=0):
    """Khối CT giả lập giống Bài 3A: nền phổi, một nốt hình cầu, một mạch máu nằm ngang ở y = 30."""
    rng = np.random.default_rng(seed)
    z, y, x = np.indices(shape)
    vol = -850.0 + rng.normal(0.0, 30.0, size=shape)
    dist = np.sqrt(((z - center[0]) * 2.0) ** 2 + (y - center[1]) ** 2 + (x - center[2]) ** 2)
    mask = (dist <= radius).astype(np.uint8)
    vol[mask == 1] = 40.0 + rng.normal(0.0, 15.0, size=int(mask.sum()))
    vessel = ((y - 30) ** 2 + ((z - center[0]) * 2.0) ** 2) <= 9
    vol[vessel] = 60.0 + rng.normal(0.0, 15.0, size=int(vessel.sum()))
    return vol.astype(np.float32), mask

vol, mask = make_fake_ct()
# 7 patch 64 x 64 của 7 lát có nốt (z = 7..13), tâm (60, 70), đã chuẩn hóa -- kết quả của bài 10.1 ở Bài 3A
X_np = np.stack([(np.clip(vol[z, 28:92, 38:102], -1000, 400) + 1000) / 1400 for z in range(7, 14)])[:, None].astype(np.float32)
Y_np = np.stack([mask[z, 28:92, 38:102] for z in range(7, 14)])[:, None].astype(np.uint8)
print("X_np:", X_np.shape, X_np.dtype, "| Y_np:", Y_np.shape, Y_np.dtype)
'''

TITLE = (
    "# Bài 3B — Thực hành tensor PyTorch\n\n"
    "Notebook dùng lại khối CT giả lập của Bài 3A. Ô 0 tạo sẵn `X_np` (7 patch ảnh đã chuẩn hóa, shape "
    "`(7, 1, 64, 64)`) và `Y_np` (7 mặt nạ tương ứng). Lát giữa (chỉ số 3, tức z = 10) có cả nốt lẫn mạch máu.\n\n"
    "Cách làm giống các bài trước. Phần cuối là **bài xem trước**: lần đầu bạn tự huấn luyện một mô hình.\n\n"
    "Trên Colab không cần GPU cho notebook này (Runtime → Change runtime type → CPU là đủ)."
)

# ---------- 1. Tensor và ndarray ----------
add("1.1", "1. Tensor và ndarray", "L",
    """Tạo `t1 = torch.tensor([[1., 2.], [3., 4.]])`, `t0 = torch.zeros(2, 3)`, `ti = torch.tensor([1, 2, 3])`.
Ghi vào `dtypes` list kiểu của 3 tensor theo thứ tự (dùng `.dtype`). Lấy giá trị ô `[1, 0]` của `t1` thành số Python bằng `.item()`, lưu vào `val`.""",
    """t1 = None      # TODO
t0 = None      # TODO
ti = None      # TODO
dtypes = None  # TODO: [t1.dtype, t0.dtype, ti.dtype]
val = None     # TODO""",
    """t1 = torch.tensor([[1., 2.], [3., 4.]])
t0 = torch.zeros(2, 3)
ti = torch.tensor([1, 2, 3])
dtypes = [t1.dtype, t0.dtype, ti.dtype]
val = t1[1, 0].item()""",
    """run_check("1.1a dtypes", lambda: dtypes == [torch.float32, torch.float32, torch.int64], "số có dấu chấm là float32, số nguyên là int64")
run_check("1.1b val là số Python 3.0", lambda: type(val) is float and val == 3.0, ".item() đổi tensor 1 phần tử thành số")""")

add("1.2", "1. Tensor và ndarray", "V",
    """Đổi `X_np` thành tensor `x` bằng `torch.from_numpy`, `Y_np` thành tensor `y` kiểu `float32` (dùng `.float()`).
Rồi thử: gán `a = np.zeros(3, dtype=np.float32)`, `ta = torch.from_numpy(a)`, sửa `a[0] = 5` và ghi `shared = ta[0].item()`.""",
    """x = None  # TODO
y = None  # TODO
a = np.zeros(3, dtype=np.float32)
ta = None      # TODO
# TODO: a[0] = 5
shared = None  # TODO""",
    """x = torch.from_numpy(X_np)
y = torch.from_numpy(Y_np).float()
a = np.zeros(3, dtype=np.float32)
ta = torch.from_numpy(a)
a[0] = 5
shared = ta[0].item()""",
    """run_check("1.2a x", lambda: tuple(x.shape) == (7, 1, 64, 64) and x.dtype == torch.float32)
run_check("1.2b y float32", lambda: y.dtype == torch.float32 and y.sum().item() == 455, ".float()")
run_check("1.2c from_numpy dùng chung bộ nhớ", lambda: shared == 5.0, "from_numpy không chép: sửa mảng là sửa luôn tensor")""")

# ---------- 2. Shape ----------
add("2.1", "2. Đổi shape", "L",
    """`img = torch.zeros(64, 64)`. Tạo `s3` shape `(1, 64, 64)` bằng `unsqueeze(0)`, `s4` shape `(1, 1, 64, 64)` bằng `img[None, None]`,
và `back` = `s4.squeeze()`.""",
    """img = torch.zeros(64, 64)
s3 = None    # TODO
s4 = None    # TODO
back = None  # TODO""",
    """img = torch.zeros(64, 64)
s3 = img.unsqueeze(0)
s4 = img[None, None]
back = s4.squeeze()""",
    """run_check("2.1a s3", lambda: tuple(s3.shape) == (1, 64, 64))
run_check("2.1b s4", lambda: tuple(s4.shape) == (1, 1, 64, 64), "None ở vị trí nào thì thêm trục ở đó")
run_check("2.1c back", lambda: tuple(back.shape) == (64, 64), "squeeze() bỏ mọi trục độ dài 1")""")

add("2.2", "2. Đổi shape", "V",
    """Thư viện ảnh thường dùng `(B, H, W, C)`, còn PyTorch dùng `(B, C, H, W)`. Với `hwc = torch.zeros(8, 64, 64, 3)`, tạo `chw` bằng `permute`.
Với `feat = torch.randn(4, 32, 1, 1)`, tạo `flat` shape `(4, 32)` bằng `flatten(1)`.""",
    """hwc = torch.zeros(8, 64, 64, 3)
chw = None   # TODO
feat = torch.randn(4, 32, 1, 1)
flat = None  # TODO""",
    """hwc = torch.zeros(8, 64, 64, 3)
chw = hwc.permute(0, 3, 1, 2)
feat = torch.randn(4, 32, 1, 1)
flat = feat.flatten(1)""",
    """run_check("2.2a chw", lambda: tuple(chw.shape) == (8, 3, 64, 64), "permute(0, 3, 1, 2): liệt kê vị trí cũ theo thứ tự mới")
run_check("2.2b flat", lambda: tuple(flat.shape) == (4, 32) and torch.equal(flat, feat.view(4, 32)), "flatten(1) giữ trục 0, gộp phần còn lại")""")

add("2.3", "2. Đổi shape", "D",
    """Viết lại phép tính của `SEBlock` bằng tensor (chưa cần lớp Linear): `x = torch.randn(4, 32, 16, 16)`.
(1) `pooled` = trung bình theo H, W, shape `(4, 32)`; (2) `s = torch.sigmoid(pooled)`; (3) `out = x * s.view(...)` để mỗi kênh nhân với trọng số của nó.""",
    """x_se = torch.randn(4, 32, 16, 16)
pooled = None  # TODO: x_se.mean(dim=...)
s = None       # TODO
out = None     # TODO""",
    """x_se = torch.randn(4, 32, 16, 16)
pooled = x_se.mean(dim=(2, 3))
s = torch.sigmoid(pooled)
out = x_se * s.view(4, 32, 1, 1)""",
    """run_check("2.3a pooled", lambda: tuple(pooled.shape) == (4, 32) and torch.allclose(pooled, nn.AdaptiveAvgPool2d(1)(x_se).flatten(1), atol=1e-6), "mean(dim=(2, 3))")
run_check("2.3b out", lambda: tuple(out.shape) == (4, 32, 16, 16) and torch.allclose(out[2, 5], x_se[2, 5] * s[2, 5]), "s.view(4, 32, 1, 1) như trong SEBlock")""")

# ---------- 3. Theo chiều ----------
add("3.1", "3. Phép toán theo chiều: Dice", "V",
    """Viết `dice_per_sample(pred, target)` cho tensor shape `(B, 1, H, W)` giá trị 0/1, trả về tensor `(B,)` là Dice của **từng mẫu**.
Dùng `.sum(dim=(1, 2, 3))`. Quy ước: mẫu mà cả hai rỗng thì Dice = 1.""",
    """def dice_per_sample(pred, target):
    raise NotImplementedError("TODO")""",
    """def dice_per_sample(pred, target):
    inter = (pred * target).sum(dim=(1, 2, 3))
    total = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    d = 2 * inter / total.clamp(min=1e-12)
    return torch.where(total == 0, torch.ones_like(d), d)""",
    """_g = torch.zeros(3, 1, 4, 4); _g[:2, :, 1:3, 1:3] = 1
_p = _g.clone(); _p[0, 0, 2, 2] = 0
run_check("3.1a shape (B,)", lambda: tuple(dice_per_sample(_p, _g).shape) == (3,))
run_check("3.1b giá trị", lambda: torch.allclose(dice_per_sample(_p, _g), torch.tensor([6 / 7, 1.0, 1.0]), atol=1e-6), "mẫu 0 giống ví dụ Bài 1; mẫu 2 rỗng cả hai")""")

add("3.2", "3. Phép toán theo chiều: Dice", "D",
    """Dự án dùng **soft Dice loss** trên xác suất (chưa đặt ngưỡng): Dice từng mẫu = `(2·Σ p·g + eps) / (Σ p + Σ g + eps)`,
loss = `1 − trung bình Dice của batch`, `eps = 1e-6`. Viết `soft_dice_loss(prob, target, eps=1e-6)` trả về một số (tensor 0 chiều).""",
    """def soft_dice_loss(prob, target, eps=1e-6):
    raise NotImplementedError("TODO")""",
    """def soft_dice_loss(prob, target, eps=1e-6):
    inter = (prob * target).sum(dim=(1, 2, 3))
    denom = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = (2 * inter + eps) / (denom + eps)
    return 1 - dice.mean()""",
    """_gt = torch.zeros(1, 1, 4, 4); _gt[0, 0, 1:3, 1:3] = 1
_pb = torch.full((1, 1, 4, 4), 0.1); _pb[0, 0, 1:3, 1:3] = 0.9
run_check("3.2a ví dụ: loss ≈ 0.1818", lambda: abs(soft_dice_loss(_pb, _gt).item() - (1 - 7.2 / 8.8)) < 1e-5, "Σp = 4.8, Σp·g = 3.6, Σg = 4")
run_check("3.2b là số 0 chiều", lambda: soft_dice_loss(_pb, _gt).dim() == 0)
run_check("3.2c đoán đúng hoàn toàn -> 0", lambda: soft_dice_loss(_gt, _gt).item() < 1e-6)""")

# ---------- 4. Ma trận theo batch ----------
add("4.1", "4. Nhân ma trận theo batch và softmax", "V",
    """Viết `attention(q, k, v)` với `q`, `k`, `v` shape `(B, N, d)`: `A = softmax(q @ kᵀ / √d, dim=-1)` (kᵀ = `k.transpose(1, 2)`),
trả về `(A @ v, A)`. Mỗi hàng của `A` phải cộng lại bằng 1.""",
    """def attention(q, k, v):
    raise NotImplementedError("TODO")""",
    """def attention(q, k, v):
    d = q.shape[-1]
    A = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(d), dim=-1)
    return A @ v, A""",
    """_q = torch.tensor([[[1., 0.], [0., 1.], [1., 1.]]]); _v = torch.tensor([[[1., 0.], [0., 2.], [3., 3.]]])
_o, _A = safe(lambda: attention(_q, _q.clone(), _v)) or (None, None)
run_check("4.1a shape A (1, 3, 3)", lambda: tuple(_A.shape) == (1, 3, 3), "(B, N, d) @ (B, d, N) -> (B, N, N)")
run_check("4.1b hàng cộng bằng 1", lambda: torch.allclose(_A.sum(-1), torch.ones(1, 3)), "softmax(..., dim=-1)")
run_check("4.1c giá trị", lambda: torch.allclose(_o, torch.tensor([[[1.6044, 1.5989], [1.4011, 2.0056], [1.7587, 2.0070]]]), atol=1e-3), "nhớ chia cho căn bậc hai của d")""")

add("4.2", "4. Nhân ma trận theo batch và softmax", "D",
    """PAM ở tầng 1 tạo ma trận chú ý `N × N` với `N = 64 · 64`, kiểu `float32` (4 byte).
Tính `mib_one` = dung lượng cho **một** ảnh (MiB, 1 MiB = 2²⁰ byte) và `gib_batch` = cho batch 16 (GiB, 1 GiB = 2³⁰ byte).
Rồi tính `ratio` = số phần tử ma trận chú ý ở tầng 1 chia cho tầng 3 (16 × 16).""",
    """mib_one = None    # TODO
gib_batch = None  # TODO
ratio = None      # TODO""",
    """N = 64 * 64
mib_one = N * N * 4 / 2 ** 20
gib_batch = 16 * N * N * 4 / 2 ** 30
ratio = (N * N) / ((16 * 16) ** 2)""",
    """run_check("4.2a 64 MiB mỗi ảnh", lambda: abs(mib_one - 64) < 1e-9, "4096 * 4096 * 4 byte")
run_check("4.2b 1 GiB cho batch 16", lambda: abs(gib_batch - 1) < 1e-9)
run_check("4.2c tầng 1 gấp 256 lần tầng 3", lambda: abs(ratio - 256) < 1e-9, "độ phân giải giảm 4 lần mỗi chiều -> N giảm 16 lần -> N² giảm 256 lần")""")

# ---------- 5. Theo dõi shape qua mạng ----------
add("5.1", "5. Theo dõi shape qua mạng", "D",
    """Encoder của dự án: stem ra `(32, 64, 64)`, sau đó mỗi RCM **gấp đôi số kênh và giảm một nửa H, W**, lặp 3 lần.
Viết `enc_shapes(c=32, h=64, levels=4)` trả về list shape `(C, H, W)` của 4 tầng. Ô chấm sẽ dựng thật một dãy `nn.Conv2d(stride=2)` để so.""",
    """def enc_shapes(c=32, h=64, levels=4):
    raise NotImplementedError("TODO")""",
    """def enc_shapes(c=32, h=64, levels=4):
    out = []
    for i in range(levels):
        out.append((c * 2 ** i, h // 2 ** i, h // 2 ** i))
    return out""",
    """def _real_shapes():
    t = torch.zeros(1, 32, 64, 64); res = [tuple(t.shape[1:])]
    for cin in (32, 64, 128):
        t = nn.Conv2d(cin, cin * 2, 3, stride=2, padding=1)(t); res.append(tuple(t.shape[1:]))
    return res
run_check("5.1a khớp mạng thật", lambda: enc_shapes() == _real_shapes() == [(32, 64, 64), (64, 32, 32), (128, 16, 16), (256, 8, 8)])
run_check("5.1b tổng quát", lambda: enc_shapes(16, 128, 3) == [(16, 128, 128), (32, 64, 64), (64, 32, 32)])""")

add("5.2", "5. Theo dõi shape qua mạng", "V",
    """Ở decoder: `b` shape `(1, 256, 8, 8)` qua `nn.ConvTranspose2d(256, 256, 2, stride=2)` thành `up`, rồi nối (`torch.cat`) với skip `x3` shape `(1, 128, 16, 16)` theo trục kênh.
Ghi `up_shape` và `cat_shape` (tuple), và tạo `cat` thật để kiểm tra.""",
    """b = torch.zeros(1, 256, 8, 8)
x3 = torch.zeros(1, 128, 16, 16)
up = None         # TODO
cat = None        # TODO: torch.cat([...], dim=?)
up_shape = None   # TODO: đoán trước
cat_shape = None  # TODO: đoán trước""",
    """b = torch.zeros(1, 256, 8, 8)
x3 = torch.zeros(1, 128, 16, 16)
up = nn.ConvTranspose2d(256, 256, 2, stride=2)(b)
cat = torch.cat([up, x3], dim=1)
up_shape = (1, 256, 16, 16)
cat_shape = (1, 384, 16, 16)""",
    """run_check("5.2a up", lambda: tuple(up.shape) == tuple(up_shape) == (1, 256, 16, 16))
run_check("5.2b cat", lambda: tuple(cat.shape) == tuple(cat_shape) == (1, 384, 16, 16), "dim=1 là trục kênh: 256 + 128")""")

# ---------- 6. requires_grad ----------
add("6.1", "6. Xem trước requires_grad và no_grad", "L",
    """`w = torch.tensor(2.0, requires_grad=True)`. Tính `y1 = w * 3` bình thường và `y2 = w * 3` trong khối `with torch.no_grad():`.
Ghi `flags = [y1.requires_grad, y2.requires_grad]`.""",
    """w = torch.tensor(2.0, requires_grad=True)
y1 = None     # TODO
y2 = None     # TODO: trong with torch.no_grad():
flags = None  # TODO""",
    """w = torch.tensor(2.0, requires_grad=True)
y1 = w * 3
with torch.no_grad():
    y2 = w * 3
flags = [y1.requires_grad, y2.requires_grad]""",
    """run_check("6.1 flags == [True, False]", lambda: flags == [True, False], "trong no_grad, PyTorch không ghi lại phép tính để lấy đạo hàm")""")

# ---------- 7. Bài xem trước ----------
add("7.1", "7. Bài xem trước: huấn luyện mô hình 2 tham số", "D",
    """Mô hình nhỏ nhất có thể: xác suất pixel là nốt `p = sigmoid(w · x + b)`, chỉ nhìn **độ sáng của chính pixel đó**.
Hoàn thành 2 dòng TODO trong hàm `train_pixel_model`: dòng forward và dòng loss `F.binary_cross_entropy(p, ys)`.
Ba dòng `zero_grad`, `backward`, `step` tạm coi là hộp đen: chúng chỉnh `w`, `b` để loss giảm (Bài 6–7 sẽ mở hộp đen này).
Ô chấm chạy hai thí nghiệm: A huấn luyện trên cả 7 lát; B chỉ trên 4 lát không có mạch máu (chỉ số 0, 1, 5, 6), rồi thử trên lát giữa.""",
    """def train_pixel_model(xs, ys, steps=500, lr=0.5):
    w = torch.zeros(1, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=lr)
    history = []
    for step in range(steps):
        p = None     # TODO: forward
        loss = None  # TODO: binary cross-entropy
        opt.zero_grad()
        loss.backward()
        opt.step()
        history.append(loss.item())
    return w, b, history""",
    """def train_pixel_model(xs, ys, steps=500, lr=0.5):
    w = torch.zeros(1, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=lr)
    history = []
    for step in range(steps):
        p = torch.sigmoid(w * xs + b)
        loss = F.binary_cross_entropy(p, ys)
        opt.zero_grad()
        loss.backward()
        opt.step()
        history.append(loss.item())
    return w, b, history""",
    """_x, _y = torch.from_numpy(X_np), torch.from_numpy(Y_np).float()
def _dice(p, g):
    return (2 * (p * g).sum() / (p.sum() + g.sum() + 1e-6)).item()
_A = safe(lambda: train_pixel_model(_x, _y))
_B = safe(lambda: train_pixel_model(_x[[0, 1, 5, 6]], _y[[0, 1, 5, 6]]))
if _A and _B:
    with torch.no_grad():
        _pA = (torch.sigmoid(_A[0] * _x + _A[1]) > 0.5).float()
        _pB_tr = (torch.sigmoid(_B[0] * _x[[0, 1, 5, 6]] + _B[1]) > 0.5).float()
        _pB_mid = (torch.sigmoid(_B[0] * _x[3:4] + _B[1]) > 0.5).float()
    print(f"A: loss {_A[2][0]:.3f} -> {_A[2][-1]:.3f} | Dice cả 7 lát = {_dice(_pA, _y):.3f} | số pixel dự đoán = {int(_pA.sum())}")
    print(f"B: loss {_B[2][0]:.3f} -> {_B[2][-1]:.4f} | Dice 4 lát train = {_dice(_pB_tr, _y[[0, 1, 5, 6]]):.3f} | Dice lát giữa = {_dice(_pB_mid, _y[3:4]):.3f}")
    fig, ax = plt.subplots(1, 3, figsize=(10, 3))
    ax[0].plot(_A[2], label="A: cả 7 lát"); ax[0].plot(_B[2], label="B: 4 lát không mạch máu"); ax[0].set_xlabel("bước"); ax[0].set_ylabel("loss"); ax[0].legend()
    ax[1].imshow(X_np[3, 0], cmap="gray"); ax[1].contour(Y_np[3, 0], levels=[0.5], colors="red"); ax[1].set_title("Lát giữa + nốt thật")
    ax[2].imshow(_pB_mid[0, 0], cmap="gray"); ax[2].set_title("Mô hình B dự đoán")
    plt.tight_layout(); plt.show()
run_check("7.1a A: loss giảm mạnh", lambda: _A[2][-1] < 0.1 * _A[2][0])
run_check("7.1b A: nhưng Dice = 0", lambda: _dice(_pA, _y) == 0.0, "đây là kết quả đúng, đọc câu hỏi 7.2")
run_check("7.1c B: học thuộc 4 lát train", lambda: _dice(_pB_tr, _y[[0, 1, 5, 6]]) > 0.95)
run_check("7.1d B: lát giữa chỉ ≈ 0.37", lambda: 0.3 < _dice(_pB_mid, _y[3:4]) < 0.45)""")

add("7.2", "7. Bài xem trước: huấn luyện mô hình 2 tham số", "D",
    """Trả lời bằng lời (ghi vào chuỗi). Gợi ý: đếm số pixel sáng (`X_np > 0.5`) thuộc nốt và không thuộc nốt.
(a) `why_A`: vì sao loss của A giảm mạnh mà Dice vẫn bằng 0?
(b) `why_B`: vì sao B đạt Dice ≈ 1 trên 4 lát train mà lát giữa chỉ ≈ 0,37?
(c) `need`: mô hình cần nhìn thêm gì để phân biệt nốt với mạch máu?""",
    """n_bright_pos = None  # TODO: số pixel sáng thuộc nốt
n_bright_neg = None  # TODO: số pixel sáng không thuộc nốt
why_A = ""  # TODO
why_B = ""  # TODO
need = ""   # TODO""",
    """n_bright_pos = int(((X_np > 0.5) & (Y_np == 1)).sum())
n_bright_neg = int(((X_np > 0.5) & (Y_np == 0)).sum())
why_A = "Trong vùng sáng có 1024 pixel mạch máu và chỉ 455 pixel nốt, nên với mô hình chỉ nhìn độ sáng, đoán 'không phải nốt' cho mọi pixel là cách giảm loss tốt nhất; loss thấp vì 98% pixel đúng là nền."
why_B = "4 lát train không có mạch máu nên 'sáng = nốt' luôn đúng; lát giữa có mạch máu cũng sáng nên mô hình tô luôn cả mạch máu."
need = "Hình dạng và ngữ cảnh xung quanh: nốt tròn, mạch máu dài; cần nhìn cả vùng lân cận, tức là mạng tích chập."
""",
    """run_check("7.2a n_bright_pos == 455", lambda: n_bright_pos == 455)
run_check("7.2b n_bright_neg == 1024", lambda: n_bright_neg == 1024, "pixel sáng mà Y_np == 0")
run_check("7.2c đã trả lời", lambda: all(len(s.strip()) > 20 for s in (why_A, why_B, need)))""")

if __name__ == "__main__":
    verify_and_write(EX, TITLE, SETUP, os.path.join(os.path.dirname(os.path.abspath(__file__)), "Bai3B_ThucHanh_Tensor.ipynb"))
