[Mục lục](00_MucLuc.md) · [← Bài 2](Bai02_Python_OOP.md)

> Gồm: Bài 3A

## Bài 3A. NumPy, ma trận và matplotlib

Mọi dữ liệu ảnh trong dự án đều là mảng NumPy trước khi thành tensor PyTorch. Bài này dạy bạn thao tác mảng ảnh CT, bù phần toán ma trận, và vẽ ảnh để kiểm tra. Mọi ví dụ dùng một khối CT giả lập (mục 0), mọi con số in ra đều là kết quả chạy thật.

### Mục tiêu

- Tạo, cắt lát, biến đổi mảng 2D/3D mà không dùng vòng lặp qua từng pixel.
- Tự viết lại chuỗi xử lý của dự án: trọng tâm 3D → cắt patch → chuẩn hóa → gom batch.
- Nhân ma trận bằng tay và hiểu vì sao một lớp mạng chính là một phép nhân ma trận.
- Vẽ ảnh, mặt nạ và đường loss để tự kiểm tra kết quả.

### 0. Khối CT giả lập dùng trong bài

Hàm `make_fake_ct()` (có sẵn trong notebook) tạo khối `vol` 20 lát × 128 × 128, đơn vị HU:

- Nền phổi quanh −850 HU có nhiễu.
- Một nốt hình cầu quanh +40 HU, tâm `(z, y, x) = (10, 60, 70)`, kéo dài 7 lát (z = 7 đến 13).
- Một mạch máu nằm ngang ở `y = 30`, cũng sáng như nốt (+60 HU).
- `mask` là mặt nạ của nốt (455 voxel), không bao gồm mạch máu.

Mạch máu được cố ý đặt vào: nó cho thấy vì sao chỉ dùng ngưỡng HU là không đủ (mục 4).

### 1. Vì sao cần NumPy

Chuẩn hóa một lát 512 × 512 bằng hai vòng `for` lồng nhau mất khoảng 0,08 giây. Cùng việc đó viết bằng NumPy chỉ mất khoảng 0,6 mili giây, nhanh hơn chừng 125 lần (đo trên máy dựng bài; máy bạn sẽ khác nhưng tỉ lệ vẫn cỡ hàng trăm lần).

```python
# chậm: Python xử lý từng số một
for i in range(512):
    for j in range(512):
        out[i, j] = (min(max(img[i, j], -1000), 400) + 1000) / 1400

# nhanh: NumPy xử lý cả mảng bằng code C bên dưới
out = (np.clip(img, -1000, 400) + 1000) / 1400
```

Cách viết thứ hai gọi là vector hóa. Quy tắc ngón tay cái: nếu bạn đang viết `for` đi qua từng pixel, gần như chắc chắn có cách viết bằng NumPy.

### 2. Mảng `ndarray`: tạo, `dtype`, `shape`

| Cách tạo | Ví dụ | Kết quả |
| --- | --- | --- |
| Từ list | `np.array([[1, 2], [3, 4]])` | Mảng 2 × 2 |
| Toàn số 0 | `np.zeros((4, 5), dtype=np.float32)` | 4 × 5, kiểu float32 |
| Toàn một giá trị | `np.full((64, 64), -1000.0)` | Patch toàn không khí |
| Dãy số | `np.arange(10).reshape(2, 5)` | 0…9 xếp 2 hàng |

Mỗi mảng có bốn thông tin hay dùng. Với `vol`:

| Thuộc tính | Giá trị | Ý nghĩa |
| --- | --- | --- |
| `vol.shape` | (20, 128, 128) | Kích thước từng trục (Z, Y, X) |
| `vol.ndim` | 3 | Số trục |
| `vol.size` | 327680 | Tổng số phần tử |
| `vol.dtype` | float32 | Mỗi số 4 byte, nên `vol.nbytes` = 1.310.720 byte |

Dự án dùng ba kiểu: `float32` cho ảnh và xác suất, `uint8` cho mặt nạ (0 hoặc 1, chỉ 1 byte), `bool` cho kết quả so sánh. Đổi kiểu bằng `.astype(np.uint8)`.

### 3. Chỉ số và cắt lát

Khối CT có thứ tự trục `[z, y, x]`: lát, hàng, cột. Nhầm thứ tự y và x là lỗi hay gặp nhất khi làm ảnh y khoa.

| Biểu thức | Shape | Nghĩa |
| --- | --- | --- |
| `vol[10]` | (128, 128) | Nguyên lát z = 10 |
| `vol[10, 60, 70]` | một số | HU của một voxel (nằm trong nốt) |
| `vol[:, 60, 70]` | (20,) | HU dọc trục Z tại một điểm; dấu `:` là lấy hết |
| `vol[10, 28:92, 38:102]` | (64, 64) | Patch 64 × 64 quanh (60, 70) |

Cắt patch quanh tâm (cy, cx): hàng từ cy − 32 đến trước cy + 32, cột từ cx − 32 đến trước cx + 32. Nếu tâm gần mép ảnh, chỉ số sẽ âm hoặc vượt quá 128 và cắt lát ra mảng nhỏ hơn 64 × 64. Vì vậy `crop_patch` của dự án tạo sẵn một ô toàn −1000 rồi chỉ chép phần giao vào (bài tập 2.3).

### 4. Phép toán từng phần tử và mặt nạ `bool`

Phép toán giữa mảng và số (hoặc hai mảng cùng shape) áp dụng cho từng phần tử. Phép so sánh cho ra mảng `bool`, và mảng `bool` dùng để chọn phần tử:

```python
vol[mask == 1].mean()   # HU trung bình trong nốt:  ≈ 40.0
vol[mask == 0].mean()   # ngoài nốt:               ≈ -843.9
```

Thử phân đoạn chỉ bằng ngưỡng trên patch 64 × 64 ở lát 10:

```python
pred = patch > -400              # mảng bool 64 × 64
pred.sum()                       # 497 pixel dự đoán là nốt
(pred & (pmask == 1)).sum()      # 113 pixel trùng nốt thật
```

Dice = 2 × 113 / (497 + 113) ≈ 0,371. Ngưỡng bắt trúng toàn bộ nốt, nhưng tô luôn 384 pixel của mạch máu. Ngưỡng chỉ nhìn độ sáng từng pixel, còn phân biệt nốt tròn với mạch máu dài cần nhìn hình dạng và ngữ cảnh. Đó là việc của mạng tích chập (Phần 2).

Các toán tử logic trên mảng `bool` là `&` (và), `|` (hoặc), `~` (phủ định). Không dùng `and`, `or` của Python cho mảng.

### 5. Tổng hợp theo trục (`axis`)

`sum`, `mean`, `max` có tham số `axis` cho biết gom theo trục nào. Trục được gom sẽ biến mất.

```python
a = np.array([[1, 2, 3],
              [4, 5, 6]])
a.sum(axis=0)   # [5, 7, 9]: gom các hàng lại, còn lại theo cột
a.sum(axis=1)   # [6, 15]:   gom các cột lại, còn lại theo hàng
```

Áp dụng cho mặt nạ 3D:

```python
area = mask.sum(axis=(1, 2))     # gom Y và X, còn lại 20 số theo Z
# [0, 0, 0, 0, 0, 0, 0, 1, 69, 101, 113, 101, 69, 1, 0, 0, 0, 0, 0, 0]
zs, ys, xs = np.nonzero(mask)    # tọa độ mọi voxel bằng 1
(zs.mean(), ys.mean(), xs.mean())  # trọng tâm 3D: (10.0, 60.0, 70.0)
```

Diện tích từng lát cho thấy nốt to nhất ở lát giữa và nhỏ dần về hai đầu. Lát z = 7 và z = 13 chỉ có 1 pixel. Đây là lý do lát rìa nốt rất khó phân đoạn đúng, và cũng là lý do dự án dùng tâm 3D cố định thay vì tâm riêng từng lát.

### 6. Đổi hình và gom batch

| Hàm | Ví dụ | Ý nghĩa |
| --- | --- | --- |
| `reshape` | `np.arange(6).reshape(2, 3)` | Xếp lại theo thứ tự đọc, không đổi dữ liệu |
| `.T` | `a.T` | Đổi hàng thành cột |
| `np.newaxis` | `x[:, np.newaxis]` | Thêm một trục có độ dài 1 |
| `np.stack` | `np.stack([p1, p2])` | Ghép nhiều mảng cùng shape, tạo trục mới ở đầu |
| `np.concatenate` | `np.concatenate([b1, b2])` | Nối theo trục có sẵn |

Gom 7 patch của 7 lát thành một batch theo quy ước (B, C, H, W):

```python
patches = [vol[z, 28:92, 38:102] for z in range(7, 14)]   # 7 mảng (64, 64)
batch = np.stack(patches)          # (7, 64, 64): thêm trục B
batch = batch[:, np.newaxis]       # (7, 1, 64, 64): thêm trục C = 1 kênh
```

`reshape(3, 2)` và `.T` của một mảng 2 × 3 đều ra shape (3, 2), nhưng số nằm ở chỗ khác nhau. Dùng nhầm là lỗi im lặng: code vẫn chạy, kết quả sai (bài tập 5.2).

### 7. Broadcasting

Khi hai mảng khác shape, NumPy so shape từ phải sang trái. Hai chiều ghép được nếu bằng nhau hoặc một trong hai bằng 1; chiều bằng 1 được kéo giãn.

```python
a = np.array([[1, 2, 3], [4, 5, 6]])      # (2, 3)
a * np.array([10, 20, 30])                 # (3,)   → [[10, 40, 90], [40, 100, 180]]
a + np.array([[1], [2]])                    # (2, 1) → [[2, 3, 4], [6, 7, 8]]
```

| Trái | Phải | Kết quả |
| --- | --- | --- |
| (16, 32, 64, 64) | (16, 32, 1, 1) | (16, 32, 64, 64), đúng phép nhân của SEBlock |
| (3, 4) | (4,) | (3, 4) |
| (3, 4) | (3,) | Lỗi: 4 và 3 không khớp |

Trong `SEBlock`, `s` có shape (b, c) là trọng số từng kênh. `s.view(b, c, 1, 1)` biến nó thành (b, c, 1, 1) để broadcasting nhân mỗi kênh với đúng một số trên mọi pixel.

### 8. Vector và ma trận

Đây là phần toán quan trọng nhất của deep learning. Mọi lớp mạng đều quy về phép nhân ma trận.

Vector là một dãy số. Tích vô hướng của hai vector cùng độ dài: nhân từng cặp rồi cộng lại.

$$
u \cdot v = [1, 2, 3] \cdot [4, 5, 6] = 1 \times 4 + 2 \times 5 + 3 \times 6 = 32
$$

Ma trận là bảng số m hàng × n cột. Nhân ma trận A (m × n) với B (n × p) ra C (m × p). Ô C&#91;i, j&#93; là tích vô hướng của hàng i của A với cột j của B. Số cột của A phải bằng số hàng của B.

Ví dụ tính tay, A = &#91;&#91;1, 2, 3&#93;, &#91;4, 5, 6&#93;&#93; (2 × 3), B = &#91;&#91;1, 0&#93;, &#91;0, 1&#93;, &#91;2, 1&#93;&#93; (3 × 2):

| Ô | Hàng của A · cột của B | Kết quả |
| --- | --- | --- |
| C&#91;0, 0&#93; | &#91;1, 2, 3&#93; · &#91;1, 0, 2&#93; = 1 + 0 + 6 | 7 |
| C&#91;0, 1&#93; | &#91;1, 2, 3&#93; · &#91;0, 1, 1&#93; = 0 + 2 + 3 | 5 |
| C&#91;1, 0&#93; | &#91;4, 5, 6&#93; · &#91;1, 0, 2&#93; = 4 + 0 + 12 | 16 |
| C&#91;1, 1&#93; | &#91;4, 5, 6&#93; · &#91;0, 1, 1&#93; = 0 + 5 + 6 | 11 |

Trong NumPy, nhân ma trận viết bằng `@`: `A @ B` cho &#91;&#91;7, 5&#93;, &#91;16, 11&#93;&#93;. Còn `A * B` là nhân từng phần tử, một phép khác hẳn. Chuyển vị `A.T` đổi hàng thành cột, (2 × 3) thành (3 × 2).

Vì sao lớp mạng là phép nhân ma trận: lớp `nn.Linear(3, 2)` giữ ma trận trọng số W (2 × 3) và vector bias b (2 số), và tính y = W @ x + b:

```python
W = np.array([[0.5, -1.0, 2.0],
              [1.0,  0.0, 1.0]])
b = np.array([0.1, -0.2])
x = np.array([2.0, 1.0, 1.0])
W @ x + b    # [2.1, 2.8]
```

Hàng 1: 0,5 × 2 − 1 × 1 + 2 × 1 + 0,1 = 2,1. Hàng 2: 1 × 2 + 0 × 1 + 1 × 1 − 0,2 = 2,8. Lớp này có 2 × 3 + 2 = 8 tham số. Đó chính là cách tính ra 292 tham số của `MiniSE(32)` ở Bài 2A. Với một batch X (B × 3), mỗi hàng một mẫu, PyTorch tính `X @ W.T + b` ra (B × 2).

Xem trước attention: PAM ở tầng 1 nhân Q có shape (4096 × 4) với Kᵀ có shape (4 × 4096), ra ma trận (4096 × 4096), tức hơn 16,7 triệu số cho mỗi ảnh. Đó là lý do mô hình có PAM chạy chậm hơn hẳn.

### 9. View và copy

Cắt lát trong NumPy trả về view: một cửa sổ nhìn vào cùng vùng nhớ, không phải bản sao. Sửa view là sửa luôn mảng gốc.

```python
p = vol[10, :4, :4]          # view
p[0, 0] = 999
vol[10, 0, 0]                # 999.0: mảng gốc đã bị đổi!

p = vol[10, :4, :4].copy()   # bản sao độc lập, sửa thoải mái
```

Khi hàm của bạn sửa giá trị trong một mảng cắt ra từ dữ liệu gốc, hãy `.copy()` trước. Ngược lại, các phép như `np.clip(x, ...)` hay `x + 1` luôn tạo mảng mới, không đụng vào `x`.

### 10. Vẽ bằng matplotlib

Vẽ ra là cách kiểm tra nhanh nhất: patch có cắt lệch không, mặt nạ có bị lật không, loss có giảm không.

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
axes[0].imshow(vol[10], cmap="gray", vmin=-1000, vmax=400)
axes[0].add_patch(plt.Rectangle((70 - 32, 60 - 32), 64, 64, fill=False, edgecolor="yellow"))
axes[0].set_title("Lát z = 10")
axes[1].imshow(img, cmap="gray", vmin=0, vmax=1)
axes[1].set_title("Patch đã chuẩn hóa")
axes[2].imshow(img, cmap="gray", vmin=0, vmax=1)
axes[2].contour(pmask, levels=[0.5], colors="red")
axes[2].set_title("Patch + viền mặt nạ")
for ax in axes:
    ax.axis("off")
plt.show()
```

- `imshow` vẽ mảng 2D thành ảnh; `cmap="gray"` cho ảnh xám; `vmin`, `vmax` cố định thang màu để các ảnh so được với nhau.
- `Rectangle((x, y), ...)` nhận tọa độ theo thứ tự (x, y), ngược với chỉ số mảng `[y, x]`.
- `contour(..., levels=[0.5])` vẽ đường biên nơi mặt nạ chuyển từ 0 sang 1.
- Đường loss: `plt.plot(epochs, losses)`, kèm `plt.xlabel`, `plt.ylabel`, `plt.legend`.

Trong hình kết quả, khung vàng trên lát gốc chứa cả nốt ở giữa và một đoạn mạch máu ở mép trên. Viền đỏ chỉ ôm nốt.

### Trong dự án

| Thao tác | Ở đâu |
| --- | --- |
| `np.clip` + chia để chuẩn hóa | `window_hu` trong `src/data/ct_utils.py` |
| Cắt patch có đệm −1000 | `crop_patch` trong `ct_utils.py` |
| Trọng tâm 3D, lát có nốt | Các script `src/data/preprocess_*.py` |
| Chỉ số đánh giá từ mặt nạ bool | `src/metrics.py` |
| Broadcasting nhân theo kênh | `SEBlock.forward` trong `src/models/blocks.py` |
| Nhân ma trận lớn | `PAM`, `CAM` trong `src/models/attention.py` |

### Mở rộng

NumPy là nền chung của hầu hết thư viện khoa học Python: SciPy, scikit-image, pandas đều nhận và trả mảng NumPy. Tensor PyTorch ở Bài 3B có cú pháp gần như giống hệt, nên phần lớn những gì học ở đây dùng lại được ngay.

### Bài tập (notebook Bai3A\_ThucHanh\_NumPy.ipynb)

22 bài, 66 phép chấm. Đạt từ 60/66 trở lên là đủ vững để sang Bài 3B. Mức: L = làm quen, V = vận dụng, D = gắn với dự án.

- Phần 1, tạo mảng: 1.1 (L) tạo mảng bằng zeros, arange + reshape, full; 1.2 (V) tính tay số voxel và số byte.
- Phần 2, chỉ số: 2.1 (L) lấy một lát, một voxel, một dãy dọc trục Z; 2.2 (V) cắt patch và mặt nạ; 2.3 (D) crop\_pad có đệm khi sát mép, như crop\_patch.
- Phần 3, phép toán và mặt nạ: 3.1 (L) window\_hu cho cả mảng; 3.2 (V) HU trung bình trong và ngoài nốt; 3.3 (D) phân đoạn bằng ngưỡng, đếm dương tính giả, tính Dice.
- Phần 4, theo trục: 4.1 (L) sum theo axis 0 và 1; 4.2 (V) diện tích từng lát, số lát có nốt; 4.3 (D) bbox\_centroid từ mặt nạ 3D.
- Phần 5, đổi hình: 5.1 (V) gom batch (7, 1, 64, 64); 5.2 (V) phân biệt reshape và transpose.
- Phần 6, broadcasting: 6.1 (V) đoán shape kết quả; 6.2 (D) mô phỏng phép nhân kênh của SEBlock.
- Phần 7, ma trận: 7.1 (L) tính tay tích vô hướng và A @ B; 7.2 (V) quy tắc shape; 7.3 (D) lớp Linear: tính tay, đếm tham số, chạy trên batch.
- Phần 8, view và copy: 8.1 (V) sửa hàm lỡ tay sửa mảng gốc.
- Phần 9, matplotlib: 9.1 (L) vẽ patch và viền mặt nạ; 9.2 (V) vẽ đường loss.
- Phần 10, tổng hợp: 10.1 (D) make\_patches, trọn chuỗi trọng tâm → cắt → chuẩn hóa → gom batch.

<details><summary>Đáp án các bài gắn với dự án (mức D)</summary>


```python
# 2.3
def crop_pad(img2d, cy, cx, size=64, pad=-1000.0):
    H, W = img2d.shape
    y0, x0 = cy - size // 2, cx - size // 2
    y1, x1 = y0 + size, x0 + size
    out = np.full((size, size), pad, dtype=img2d.dtype)
    sy0, sx0 = max(y0, 0), max(x0, 0)
    sy1, sx1 = min(y1, H), min(x1, W)
    if sy0 < sy1 and sx0 < sx1:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img2d[sy0:sy1, sx0:sx1]
    return out

# 3.3 -> n_pred 497, n_fp 384, Dice ≈ 0.371
pred = patch > -400
n_pred = int(pred.sum())
n_fp = int((pred & (pmask == 0)).sum())
inter = int((pred & (pmask == 1)).sum())
dice_thr = 2 * inter / (n_pred + int(pmask.sum()))

# 4.3
def bbox_centroid(mask3d):
    zs, ys, xs = np.nonzero(mask3d)
    bbox = (int(zs.min()), int(zs.max()), int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max()))
    centroid = (int(round(zs.mean())), int(round(ys.mean())), int(round(xs.mean())))
    return bbox, centroid

# 6.2
s_b = s.reshape(2, 3, 1, 1)
y = x * s_b

# 7.3
y_hand = [2.1, 2.8]
n_params = 2 * 3 + 2
Y = X @ W.T + b

# 10.1
def make_patches(vol, mask, size=64):
    _, (cz, cy, cx) = bbox_centroid(mask)
    zs = np.nonzero(mask.sum(axis=(1, 2)))[0]
    imgs = [window_hu(crop_pad(vol[z], cy, cx, size)) for z in zs]
    msks = [crop_pad(mask[z].astype(np.float32), cy, cx, size, pad=0) for z in zs]
    images = np.stack(imgs)[:, None].astype(np.float32)
    masks = np.stack(msks)[:, None].astype(np.uint8)
    return images, masks
```

</details>

<details><summary>Đáp án các bài còn lại</summary>


```python
# 1.1
z = np.zeros((4, 5), dtype=np.float32)
r = np.arange(10).reshape(2, 5)
f = np.full((3, 3), -1000.0)

# 1.2 -> 327680 voxel, 1310720 byte (float32), 327680 byte (uint8)
n_vox = 20 * 128 * 128
n_bytes = n_vox * 4
n_bytes_u8 = n_vox

# 2.1
sl, v, prof = vol[10], vol[10, 60, 70], vol[:, 60, 70]

# 2.2
patch = vol[10, 28:92, 38:102]
pmask = mask[10, 28:92, 38:102]

# 3.1
def window_hu(x, lo=-1000.0, hi=400.0):
    return (np.clip(x, lo, hi) - lo) / (hi - lo)

# 3.2
hu_in, hu_out = vol[mask == 1].mean(), vol[mask == 0].mean()

# 4.1 -> [5, 7, 9], [6, 15], 6
# 4.2
area = mask.sum(axis=(1, 2))
n_slices = int((area > 0).sum())   # 7
z_max = int(np.argmax(area))       # 10

# 5.1
batch = np.stack([vol[z, 28:92, 38:102] for z in range(7, 14)])[:, np.newaxis]

# 5.2 -> same = False
# 6.1 -> [(16, 32, 64, 64), (16, 32, 64, 64), (3, 4), None]
# 7.1 -> dot = 32, AB = [[7, 5], [16, 11]]
# 7.2 -> [(2, 4), None, (4096, 4096), (64,)]

# 8.1: thêm .copy()
p = v3d[z, 28:92, 38:102].copy()

# 9.1, 9.2: xem mục 10 của bài
```

</details>

---

[Mục lục](00_MucLuc.md) · [← Bài 2](Bai02_Python_OOP.md)
