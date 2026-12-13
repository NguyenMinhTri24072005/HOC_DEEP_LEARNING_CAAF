"""Bài tập Bài 3A: NumPy, ma trận, matplotlib — trên khối CT giả lập."""
import sys
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from build_common import verify_and_write  # noqa: E402

EX = []


def add(id, part, level, md, starter, solution, check):
    EX.append(dict(id=id, part=part, level=level, md=md.strip(), starter=starter.strip(),
                   solution=solution.strip(), check=check.strip()))


SETUP = '''
# ---- Thư viện và dữ liệu giả lập dùng cho cả notebook ----
import numpy as np
import matplotlib.pyplot as plt

def make_fake_ct(shape=(20, 128, 128), center=(10, 60, 70), radius=6.0, seed=0):
    """Khối CT giả lập (Z, Y, X) đơn vị HU: nền phổi, một nốt hình cầu, một mạch máu nằm ngang.
    Trục Z thưa gấp đôi Y, X (1 lát = 2 pixel). Trả về (vol float32, mask uint8 của nốt)."""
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
print("vol:", vol.shape, vol.dtype, "| mask:", mask.shape, mask.dtype)
'''

TITLE = (
    "# Bài 3A — Thực hành NumPy, ma trận và matplotlib\n\n"
    "Toàn bộ bài làm trên một **khối CT giả lập** `vol` (20 lát × 128 × 128, đơn vị HU) có một nốt hình cầu "
    "tâm `(z, y, x) = (10, 60, 70)` và một mạch máu nằm ngang ở `y = 30`. `mask` là mặt nạ của nốt. "
    "Cả hai được tạo ở Ô 0.\n\n"
    "Cách làm giống Bài 2B: chạy Ô 0, mỗi bài sửa ô code rồi chạy ô **Chấm** ngay dưới. "
    "Mức: **Làm quen** → **Vận dụng** → **Gắn với dự án**. Làm theo thứ tự vì có bài dùng kết quả bài trước.\n\n"
    "Mẹo debug: khi không chắc, `print(x.shape, x.dtype)` trước khi làm gì khác."
)

# ---------- 1. Tạo mảng ----------
add("1.1", "1. Tạo mảng, dtype, shape", "L",
    """Tạo: `z` là mảng 0 kích thước 4 × 5 kiểu `float32`; `r` là các số 0…9 xếp thành 2 hàng × 5 cột;
`f` là mảng 3 × 3 toàn giá trị −1000.""",
    """z = None  # TODO: np.zeros(...)
r = None  # TODO: np.arange(...).reshape(...)
f = None  # TODO: np.full(...)""",
    """z = np.zeros((4, 5), dtype=np.float32)
r = np.arange(10).reshape(2, 5)
f = np.full((3, 3), -1000.0)""",
    """run_check("1.1a z", lambda: z.shape == (4, 5) and z.dtype == np.float32 and z.sum() == 0, "np.zeros((4, 5), dtype=np.float32)")
run_check("1.1b r", lambda: r.shape == (2, 5) and r[1, 0] == 5, "np.arange(10).reshape(2, 5)")
run_check("1.1c f", lambda: f.shape == (3, 3) and (f == -1000).all())""")

add("1.2", "1. Tạo mảng, dtype, shape", "V",
    """Không chạy code, tự tính `n_vox` = số voxel của `vol` và `n_bytes` = số byte nó chiếm (`float32` = 4 byte).
Rồi tính `n_bytes_u8` = số byte nếu lưu `mask` (`uint8` = 1 byte). Kiểm lại bằng `vol.size`, `vol.nbytes`.""",
    """n_vox = None      # TODO: tính tay 20 * 128 * 128
n_bytes = None    # TODO
n_bytes_u8 = None # TODO""",
    """n_vox = 20 * 128 * 128
n_bytes = n_vox * 4
n_bytes_u8 = n_vox * 1""",
    """run_check("1.2a n_vox", lambda: n_vox == vol.size == 327680)
run_check("1.2b n_bytes", lambda: n_bytes == vol.nbytes == 1310720, "4 byte mỗi số float32")
run_check("1.2c n_bytes_u8", lambda: n_bytes_u8 == mask.nbytes, "mặt nạ dùng uint8 nên nhẹ gấp 4 lần")""")

# ---------- 2. Chỉ số và cắt lát ----------
add("2.1", "2. Chỉ số và cắt lát", "L",
    """Lấy: `sl` = lát z = 10 (mảng 2D); `v` = giá trị HU tại `(z, y, x) = (10, 60, 70)`;
`prof` = dãy HU dọc trục Z tại `(y, x) = (60, 70)` (mọi lát).""",
    """sl = None    # TODO
v = None     # TODO
prof = None  # TODO""",
    """sl = vol[10]
v = vol[10, 60, 70]
prof = vol[:, 60, 70]""",
    """run_check("2.1a sl", lambda: sl.shape == (128, 128), "vol[10]")
run_check("2.1b v nằm trong nốt (HU > -200)", lambda: float(v) > -200, "thứ tự là [z, y, x]")
run_check("2.1c prof", lambda: prof.shape == (20,) and (prof[7:14] > -200).sum() == 7, "vol[:, 60, 70]: dấu : là lấy hết trục Z")""")

add("2.2", "2. Chỉ số và cắt lát", "V",
    """Cắt patch 64 × 64 ở lát z = 10, tâm `(cy, cx) = (60, 70)`: hàng từ `cy − 32` đến trước `cy + 32`, cột tương tự.
Lưu ảnh vào `patch`, mặt nạ tương ứng vào `pmask`.""",
    """cz, cy, cx = 10, 60, 70
patch = None  # TODO
pmask = None  # TODO""",
    """cz, cy, cx = 10, 60, 70
patch = vol[cz, cy - 32:cy + 32, cx - 32:cx + 32]
pmask = mask[cz, cy - 32:cy + 32, cx - 32:cx + 32]""",
    """run_check("2.2a shape 64 × 64", lambda: patch.shape == (64, 64) and pmask.shape == (64, 64))
run_check("2.2b đủ 113 pixel nốt", lambda: int(pmask.sum()) == 113, "hàng là y, cột là x")
run_check("2.2c nốt nằm giữa patch", lambda: pmask[32, 32] == 1)""")

add("2.3", "2. Chỉ số và cắt lát", "D",
    """Viết `crop_pad(img2d, cy, cx, size=64, pad=-1000.0)` giống `crop_patch` của dự án: trả về mảng `size × size`;
phần nằm ngoài ảnh được đệm bằng `pad`. Gợi ý: tạo `out = np.full((size, size), pad, dtype=img2d.dtype)`,
tính vùng giao giữa ô cắt và ảnh, rồi chép vùng giao vào đúng chỗ trong `out`.""",
    """def crop_pad(img2d, cy, cx, size=64, pad=-1000.0):
    raise NotImplementedError("TODO")""",
    """def crop_pad(img2d, cy, cx, size=64, pad=-1000.0):
    H, W = img2d.shape
    y0, x0 = cy - size // 2, cx - size // 2
    y1, x1 = y0 + size, x0 + size
    out = np.full((size, size), pad, dtype=img2d.dtype)
    sy0, sx0 = max(y0, 0), max(x0, 0)
    sy1, sx1 = min(y1, H), min(x1, W)
    if sy0 < sy1 and sx0 < sx1:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img2d[sy0:sy1, sx0:sx1]
    return out""",
    """run_check("2.3a giữa ảnh = cắt lát thường", lambda: np.array_equal(crop_pad(vol[10], 60, 70), vol[10, 28:92, 38:102]))
run_check("2.3b sát góc trên trái", lambda: (lambda o: o.shape == (64, 64) and o[0, 0] == -1000 and o[26, 26] == -1000 and o[27, 27] == vol[10, 0, 0] and o[32, 32] == vol[10, 5, 5])(crop_pad(vol[10], 5, 5)), "phần ngoài ảnh phải là pad, tâm vẫn ở [32, 32]")
run_check("2.3c sát góc dưới phải", lambda: (lambda o: o[63, 63] == -1000 and o[32, 32] == vol[10, 125, 125])(crop_pad(vol[10], 125, 125)))
run_check("2.3d không sửa ảnh gốc", lambda: (lambda a: (crop_pad(a, 0, 0), a.sum())[1] == 0)(np.zeros((8, 8), np.float32)))""")

# ---------- 3. Phép toán và mặt nạ ----------
add("3.1", "3. Phép toán từng phần tử và mặt nạ", "L",
    """Viết `window_hu(x, lo=-1000.0, hi=400.0)` cho **cả mảng**, không dùng vòng lặp (dùng `np.clip`). Áp dụng lên `patch`, lưu vào `img`.""",
    """def window_hu(x, lo=-1000.0, hi=400.0):
    raise NotImplementedError("TODO")

img = None  # TODO""",
    """def window_hu(x, lo=-1000.0, hi=400.0):
    return (np.clip(x, lo, hi) - lo) / (hi - lo)

img = window_hu(patch)""",
    """run_check("3.1a giá trị chuẩn", lambda: np.allclose(window_hu(np.array([-3000.0, -1000, -300, 400, 900])), [0, 0, 0.5, 1, 1]))
run_check("3.1b img trong [0, 1]", lambda: img.shape == (64, 64) and img.min() >= 0 and img.max() <= 1)""")

add("3.2", "3. Phép toán từng phần tử và mặt nạ", "V",
    """Dùng mặt nạ để chọn phần tử: tính `hu_in` = HU trung bình **trong** nốt và `hu_out` = HU trung bình **ngoài** nốt, trên cả khối `vol`.""",
    """hu_in = None   # TODO: vol[mask == 1].mean()
hu_out = None  # TODO""",
    """hu_in = float(vol[mask == 1].mean())
hu_out = float(vol[mask == 0].mean())""",
    """run_check("3.2a hu_in ≈ 40", lambda: 30 < hu_in < 50, "vol[mask == 1] lấy ra các voxel thuộc nốt")
run_check("3.2b hu_out ≈ -844", lambda: -860 < hu_out < -830, "ngoài nốt còn có cả mạch máu nên không đúng bằng -850")""")

add("3.3", "3. Phép toán từng phần tử và mặt nạ", "D",
    """Thử phân đoạn **chỉ bằng ngưỡng HU**: `pred = patch > -400`. Đếm `n_pred` (số pixel dự đoán là nốt),
`n_fp` (dự đoán là nốt nhưng thực ra không phải), và tính `dice_thr` giữa `pred` và `pmask`.
Ghi chú vào `why` một câu: vì sao Dice thấp?""",
    """pred = None      # TODO
n_pred = None    # TODO
n_fp = None      # TODO: (pred & (pmask == 0)).sum()
dice_thr = None  # TODO
why = ""         # TODO: một câu""",
    """pred = patch > -400
n_pred = int(pred.sum())
n_fp = int((pred & (pmask == 0)).sum())
inter = int((pred & (pmask == 1)).sum())
dice_thr = 2 * inter / (n_pred + int(pmask.sum()))
why = "Mạch máu cũng sáng như nốt nên ngưỡng HU tô luôn cả mạch máu."
""",
    """run_check("3.3a n_pred == 497", lambda: n_pred == 497)
run_check("3.3b n_fp == 384", lambda: n_fp == 384, "dương tính giả = pred đúng VÀ mask bằng 0")
run_check("3.3c dice_thr ≈ 0.371", lambda: abs(dice_thr - 226 / 610) < 1e-6, "2 * giao / (n_pred + n_gt)")
run_check("3.3d có ghi lý do", lambda: len(why.strip()) > 10)""")

# ---------- 4. Theo trục ----------
add("4.1", "4. Tổng hợp theo trục", "L",
    """Với `a = np.array([[1, 2, 3], [4, 5, 6]])`, tính `s0 = a.sum(axis=0)`, `s1 = a.sum(axis=1)`, `m = a.max()`.
Đoán kết quả trước khi chạy: `axis=0` là gộp theo chiều nào?""",
    """a = np.array([[1, 2, 3], [4, 5, 6]])
s0 = None  # TODO
s1 = None  # TODO
m = None   # TODO""",
    """a = np.array([[1, 2, 3], [4, 5, 6]])
s0 = a.sum(axis=0)
s1 = a.sum(axis=1)
m = a.max()""",
    """run_check("4.1a s0 == [5, 7, 9]", lambda: list(s0) == [5, 7, 9], "axis=0 gộp các hàng lại, còn lại theo cột")
run_check("4.1b s1 == [6, 15]", lambda: list(s1) == [6, 15])
run_check("4.1c m == 6", lambda: m == 6)""")

add("4.2", "4. Tổng hợp theo trục", "V",
    """Tính `area` = diện tích nốt (số pixel) trên từng lát của `mask` (mảng 20 phần tử), `n_slices` = số lát có nốt,
và `z_max` = lát có diện tích lớn nhất (dùng `np.argmax`).""",
    """area = None      # TODO: mask.sum(axis=(1, 2))
n_slices = None  # TODO
z_max = None     # TODO""",
    """area = mask.sum(axis=(1, 2))
n_slices = int((area > 0).sum())
z_max = int(np.argmax(area))""",
    """run_check("4.2a area", lambda: area.shape == (20,) and int(area[10]) == 113)
run_check("4.2b n_slices == 7", lambda: n_slices == 7, "đếm số phần tử area > 0")
run_check("4.2c z_max == 10", lambda: z_max == 10)""")

add("4.3", "4. Tổng hợp theo trục", "D",
    """Viết `bbox_centroid(mask3d)` trả về `(bbox, centroid)`: `bbox = (z0, z1, y0, y1, x0, x1)` (min, max theo từng trục) và
`centroid = (cz, cy, cx)` là trung bình tọa độ các voxel bằng 1, làm tròn về số nguyên. Dùng `np.nonzero`.""",
    """def bbox_centroid(mask3d):
    raise NotImplementedError("TODO")""",
    """def bbox_centroid(mask3d):
    zs, ys, xs = np.nonzero(mask3d)
    bbox = (int(zs.min()), int(zs.max()), int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max()))
    centroid = (int(round(zs.mean())), int(round(ys.mean())), int(round(xs.mean())))
    return bbox, centroid""",
    """run_check("4.3a bbox", lambda: bbox_centroid(mask)[0] == (7, 13, 54, 66, 64, 76))
run_check("4.3b centroid", lambda: bbox_centroid(mask)[1] == (10, 60, 70), "np.nonzero trả về 3 mảng tọa độ z, y, x")
run_check("4.3c nốt khác", lambda: bbox_centroid(make_fake_ct(center=(5, 40, 90), radius=4.0)[1])[1] == (5, 40, 90))""")

# ---------- 5. Đổi hình ----------
add("5.1", "5. Đổi hình và gom batch", "V",
    """Lấy 7 patch 64 × 64 quanh `(cy, cx) = (60, 70)` ở các lát z = 7 … 13, gom thành `batch` có shape
`(7, 1, 64, 64)` theo quy ước (B, C, H, W). Dùng `np.stack` rồi `np.newaxis` (hoặc `[:, None]`).""",
    """batch = None  # TODO""",
    """batch = np.stack([vol[z, 28:92, 38:102] for z in range(7, 14)])[:, np.newaxis]""",
    """run_check("5.1a shape", lambda: batch.shape == (7, 1, 64, 64), "np.stack tạo trục B, np.newaxis tạo trục C")
run_check("5.1b mẫu giữa là lát 10", lambda: np.array_equal(batch[3, 0], vol[10, 28:92, 38:102]))""")

add("5.2", "5. Đổi hình và gom batch", "V",
    """Với `a = np.arange(6).reshape(2, 3)`, tạo `r = a.reshape(3, 2)` và `t = a.T`. Cả hai đều có shape (3, 2), nhưng có giống nhau không?
Gán `same = True/False` và kiểm lại bằng cách in ra.""",
    """a = np.arange(6).reshape(2, 3)
r = None     # TODO
t = None     # TODO
same = None  # TODO: tự đoán trước, rồi kiểm""",
    """a = np.arange(6).reshape(2, 3)
r = a.reshape(3, 2)
t = a.T
same = bool(np.array_equal(r, t))""",
    """run_check("5.2a r", lambda: r.tolist() == [[0, 1], [2, 3], [4, 5]])
run_check("5.2b t", lambda: t.tolist() == [[0, 3], [1, 4], [2, 5]])
run_check("5.2c same is False", lambda: same is False, "reshape giữ thứ tự đọc, transpose đổi hàng thành cột")""")

# ---------- 6. Broadcasting ----------
add("6.1", "6. Broadcasting", "V",
    """Không chạy code, điền shape kết quả của từng phép (hoặc `None` nếu báo lỗi):
`(16, 1, 64, 64) * (1, 32, 1, 1)`, `(16, 32, 64, 64) * (16, 32, 1, 1)`, `(3, 4) + (4,)`, `(3, 4) + (3,)`.
Rồi kiểm bằng `np.broadcast_shapes` hoặc thử với mảng 0.""",
    """ans = ["?", "?", "?", "?"]  # TODO: thay mỗi "?" bằng tuple shape hoặc None""",
    """ans = [(16, 32, 64, 64), (16, 32, 64, 64), (3, 4), None]""",
    """run_check("6.1a", lambda: tuple(ans[0]) == (16, 32, 64, 64), "chiều bằng 1 được kéo giãn")
run_check("6.1b (giống SEBlock)", lambda: tuple(ans[1]) == (16, 32, 64, 64))
run_check("6.1c", lambda: tuple(ans[2]) == (3, 4), "so từ phải sang: 4 khớp 4")
run_check("6.1d", lambda: ans[3] is None, "so từ phải sang: 4 với 3 không khớp, không có chiều nào bằng 1")""")

add("6.2", "6. Broadcasting", "D",
    """Mô phỏng phép nhân của `SEBlock`: `x` có shape `(2, 3, 4, 4)` toàn số 1, `s` là trọng số kênh shape `(2, 3)`.
Đổi `s` thành shape phù hợp rồi tính `y = x * s_b` để mỗi kênh của mỗi mẫu được nhân với trọng số của nó.""",
    """x = np.ones((2, 3, 4, 4))
s = np.array([[0.1, 0.5, 1.0], [2.0, 3.0, 4.0]])
s_b = None  # TODO: reshape s
y = None    # TODO""",
    """x = np.ones((2, 3, 4, 4))
s = np.array([[0.1, 0.5, 1.0], [2.0, 3.0, 4.0]])
s_b = s.reshape(2, 3, 1, 1)
y = x * s_b""",
    """run_check("6.2a shape", lambda: y.shape == (2, 3, 4, 4))
run_check("6.2b đúng kênh", lambda: y[1, 2, 3, 3] == 4.0 and y[0, 0, 0, 0] == 0.1, "s.reshape(2, 3, 1, 1), giống s.view(b, c, 1, 1) trong SEBlock")""")

# ---------- 7. Ma trận ----------
add("7.1", "7. Vector và ma trận", "L",
    """**Tính tay trước, chạy sau.** `u = [1, 2, 3]`, `v = [4, 5, 6]`. Tính `dot` = tích vô hướng u · v.
Với `A = [[1, 2, 3], [4, 5, 6]]` và `B = [[1, 0], [0, 1], [2, 1]]`, điền `AB` = A @ B dưới dạng list 2 × 2.""",
    """dot = None  # TODO: tính tay
AB = None   # TODO: [[?, ?], [?, ?]] tính tay""",
    """dot = 1 * 4 + 2 * 5 + 3 * 6
AB = [[7, 5], [16, 11]]""",
    """run_check("7.1a dot == 32", lambda: dot == 32, "nhân từng cặp rồi cộng")
run_check("7.1b AB", lambda: np.array_equal(np.array(AB), np.array([[1, 2, 3], [4, 5, 6]]) @ np.array([[1, 0], [0, 1], [2, 1]])), "ô (i, j) = hàng i của A · cột j của B")""")

add("7.2", "7. Vector và ma trận", "V",
    """Quy tắc shape: (m × n) @ (n × p) → (m × p). Điền shape kết quả hoặc `None` nếu không nhân được:
`(2, 3) @ (3, 4)`, `(3, 4) @ (2, 3)`, `(4096, 4) @ (4, 4096)`, `(64, 32) @ (32,)`.""",
    """shapes = ["?", "?", "?", "?"]  # TODO: tuple shape hoặc None""",
    """shapes = [(2, 4), None, (4096, 4096), (64,)]""",
    """run_check("7.2a", lambda: tuple(shapes[0]) == (2, 4))
run_check("7.2b", lambda: shapes[1] is None, "4 (cột của trái) phải bằng 2 (hàng của phải)")
run_check("7.2c (ma trận chú ý của PAM)", lambda: tuple(shapes[2]) == (4096, 4096))
run_check("7.2d ma trận @ vector", lambda: tuple(shapes[3]) == (64,))""")

add("7.3", "7. Vector và ma trận", "D",
    """Một lớp `nn.Linear(3, 2)` tính `y = W @ x + b` với `W` shape (2, 3), `b` shape (2,).
Cho `W = [[0.5, -1, 2], [1, 0, 1]]`, `b = [0.1, -0.2]`, `x = [2, 1, 1]`:
(a) tính tay `y` (list 2 số); (b) `n_params` = số tham số của lớp;
(c) với batch `X` shape (4, 3) (mỗi hàng một mẫu), viết `Y = ...` dùng `W.T` để ra shape (4, 2).""",
    """W = np.array([[0.5, -1.0, 2.0], [1.0, 0.0, 1.0]])
b = np.array([0.1, -0.2])
x = np.array([2.0, 1.0, 1.0])
y_hand = None    # TODO: tính tay
n_params = None  # TODO
X = np.arange(12, dtype=float).reshape(4, 3)
Y = None         # TODO""",
    """W = np.array([[0.5, -1.0, 2.0], [1.0, 0.0, 1.0]])
b = np.array([0.1, -0.2])
x = np.array([2.0, 1.0, 1.0])
y_hand = [2.1, 2.8]
n_params = 2 * 3 + 2
X = np.arange(12, dtype=float).reshape(4, 3)
Y = X @ W.T + b""",
    """run_check("7.3a y tính tay", lambda: np.allclose(y_hand, W @ x + b), "hàng 1: 0.5*2 - 1*1 + 2*1 + 0.1")
run_check("7.3b n_params == 8", lambda: n_params == 8, "W có 2*3 số, b có 2 số")
run_check("7.3c Y shape (4, 2)", lambda: Y.shape == (4, 2) and np.allclose(Y[1], W @ X[1] + b), "X @ W.T + b, đúng như nn.Linear làm với batch")""")

# ---------- 8. View và copy ----------
add("8.1", "8. View và copy", "V",
    """Hàm dưới đây có lỗi: nó **sửa luôn khối gốc** truyền vào. Sửa lại để `vol` không bị đổi.""",
    """def clamp_patch(v3d, z):
    p = v3d[z, 28:92, 38:102]      # đây là view, không phải bản sao
    p[p < -1000] = -1000
    p[p > 400] = 400
    return p

# TODO: sửa hàm ở trên""",
    """def clamp_patch(v3d, z):
    p = v3d[z, 28:92, 38:102].copy()
    p[p < -1000] = -1000
    p[p > 400] = 400
    return p""",
    """_t = np.full((2, 128, 128), 2000.0, dtype=np.float32)
_o = safe(lambda: clamp_patch(_t, 0))
run_check("8.1a kết quả đúng", lambda: _o is not None and _o.max() == 400)
run_check("8.1b không sửa khối gốc", lambda: _t[0, 30, 40] == 2000.0, "thêm .copy() khi cắt")""")

# ---------- 9. matplotlib ----------
add("9.1", "9. Vẽ bằng matplotlib", "L",
    """Tạo `fig, axes = plt.subplots(1, 2)`. Ô trái vẽ `img` (patch đã chuẩn hóa) bằng `imshow` với `cmap="gray"`;
ô phải vẽ `img` rồi chồng viền mặt nạ `pmask` bằng `contour(pmask, levels=[0.5], colors="red")`. Đặt tiêu đề cho hai ô.""",
    """fig, axes = None, None  # TODO
# TODO: vẽ
plt.show()""",
    """fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
axes[0].imshow(img, cmap="gray", vmin=0, vmax=1)
axes[0].set_title("Patch")
axes[1].imshow(img, cmap="gray", vmin=0, vmax=1)
axes[1].contour(pmask, levels=[0.5], colors="red")
axes[1].set_title("Patch + mặt nạ")
plt.show()""",
    """run_check("9.1a có 2 ô", lambda: len(fig.axes) == 2)
run_check("9.1b mỗi ô có ảnh", lambda: all(len(ax.images) == 1 for ax in fig.axes))
run_check("9.1c ô phải có viền", lambda: len(fig.axes[1].collections) > 0 or len(fig.axes[1].lines) > 0, "axes[1].contour(...)")
run_check("9.1d có tiêu đề", lambda: all(ax.get_title() for ax in fig.axes))""")

add("9.2", "9. Vẽ bằng matplotlib", "V",
    """Vẽ đường loss giả lập `losses = [0.9 * 0.95 ** e + 0.05 for e in range(100)]` theo epoch 1…100, có nhãn trục và chú thích.
Lưu đối tượng hình vào `fig2`.""",
    """losses = [0.9 * 0.95 ** e + 0.05 for e in range(100)]
fig2 = None  # TODO: fig2 = plt.figure(); plt.plot(...)
plt.show()""",
    """losses = [0.9 * 0.95 ** e + 0.05 for e in range(100)]
fig2 = plt.figure(figsize=(5, 3))
plt.plot(range(1, 101), losses, label="train loss")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.legend()
plt.show()""",
    """run_check("9.2a có 1 đường 100 điểm", lambda: len(fig2.axes[0].lines) == 1 and len(fig2.axes[0].lines[0].get_xdata()) == 100)
run_check("9.2b có nhãn trục", lambda: fig2.axes[0].get_xlabel() == "epoch" and fig2.axes[0].get_ylabel() != "")""")

# ---------- 10. Tổng hợp ----------
add("10.1", "10. Bài tổng hợp", "D",
    """Viết `make_patches(vol, mask, size=64)` làm trọn chuỗi xử lý của dự án:
tìm trọng tâm 3D của nốt (dùng `bbox_centroid`), với **mỗi lát có nốt** cắt patch quanh `(cy, cx)` cố định bằng `crop_pad`,
chuẩn hóa ảnh bằng `window_hu`, rồi trả về `(images, masks)` shape `(N, 1, size, size)`, ảnh `float32`, mặt nạ `uint8`.""",
    """def make_patches(vol, mask, size=64):
    raise NotImplementedError("TODO")""",
    """def make_patches(vol, mask, size=64):
    _, (cz, cy, cx) = bbox_centroid(mask)
    zs = np.nonzero(mask.sum(axis=(1, 2)))[0]
    imgs = [window_hu(crop_pad(vol[z], cy, cx, size)) for z in zs]
    msks = [crop_pad(mask[z].astype(np.float32), cy, cx, size, pad=0) for z in zs]
    images = np.stack(imgs)[:, None].astype(np.float32)
    masks = np.stack(msks)[:, None].astype(np.uint8)
    return images, masks""",
    """_im, _mk = safe(lambda: make_patches(vol, mask)) or (None, None)
run_check("10.1a shape", lambda: _im.shape == (7, 1, 64, 64) and _mk.shape == (7, 1, 64, 64))
run_check("10.1b dtype", lambda: _im.dtype == np.float32 and _mk.dtype == np.uint8)
run_check("10.1c ảnh trong [0, 1]", lambda: _im.min() >= 0 and _im.max() <= 1)
run_check("10.1d diện tích từng lát", lambda: _mk.sum(axis=(1, 2, 3)).tolist() == [1, 69, 101, 113, 101, 69, 1])
run_check("10.1e nốt sát mép vẫn chạy", lambda: make_patches(*make_fake_ct(center=(10, 8, 8), radius=4.0))[0].shape[1:] == (1, 64, 64), "cần crop_pad có đệm")""")

if __name__ == "__main__":
    verify_and_write(EX, TITLE, SETUP, os.path.join(os.path.dirname(os.path.abspath(__file__)), "Bai3A_ThucHanh_NumPy.ipynb"))
