[Mục lục](00_MucLuc.md) · [← Bài 2](Bai02_Python_OOP.md)

> Gồm: Bài 3A · Bài 3B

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

#### Tự tay chạy thử

Từ mục này trở đi, cuối mỗi mục có phần này. Gõ lại từng dòng (đừng dán) vào `04_CHAY_THU/NhapChayThu.ipynb`, chạy, rồi so với kết quả bên dưới. Gõ lại chậm hơn dán, nhưng tay sẽ nhớ cú pháp.

```python
import numpy as np

hu = [-1000, -500, 40, 400]          # list Python
print([h + 1000 for h in hu])        # list: phải viết vòng lặp
a = np.array(hu)                     # mảng NumPy
print(a + 1000)                      # mảng: cộng cả mảng một lần
print((a + 1000) / 1400)
print([1, 2] * 2)                    # list * 2 là lặp lại list
print(np.array([1, 2]) * 2)          # mảng * 2 là nhân từng số
```

Kết quả:

```
[0, 500, 1040, 1400]
[   0  500 1040 1400]
[0.         0.35714286 0.74285714 1.        ]
[1, 2, 1, 2]
[2 4]
```

Điểm cần thấy: list muốn cộng thêm một số thì phải đi vòng lặp, còn mảng thì cộng thẳng. Cùng là dấu `*`, nhưng list và mảng làm hai việc khác hẳn nhau. Mảng in ra không có dấu phẩy, đó là cách nhận ra nhanh đâu là mảng.

**Tự viết:** chuẩn hóa `x = np.array([-1200, -1000, 300, 600])` về khoảng 0 đến 1 với cửa sổ −1000 đến 400, trong một dòng, không dùng `for`. Kết quả đúng: `[0.         0.         0.92857143 1.        ]`

<details><summary>Lời giải</summary>

```python
print((np.clip(x, -1000, 400) + 1000) / 1400)
```

</details>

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

#### Tự tay chạy thử

```python
a = np.array([[1, 2, 3],
              [4, 5, 6]])
print(a.shape, a.ndim, a.size, a.dtype)

z = np.zeros((2, 3), dtype=np.float32)
print(z)
print(z.dtype, z.nbytes)             # 6 số x 4 byte

r = np.arange(6).reshape(2, 3)
print(r)

m = np.array([0, 1, 1]).astype(np.uint8)
print(m, m.dtype, m.nbytes)          # 3 số x 1 byte
print(np.array([1.7, -0.2]).astype(np.int32))   # astype sang số nguyên: bỏ phần thập phân
```

Kết quả:

```
(2, 3) 2 6 int64
[[0. 0. 0.]
 [0. 0. 0.]]
float32 24
[[0 1 2]
 [3 4 5]]
[0 1 1] uint8 3
[1 0]
```

Điểm cần thấy: `nbytes` = số phần tử × số byte của một phần tử, nên đổi `float32` (4 byte) sang `uint8` (1 byte) giảm bộ nhớ 4 lần. `astype` sang số nguyên cắt bỏ phần thập phân chứ không làm tròn: 1.7 thành 1. Nếu máy bạn in `int32` thay cho `int64` ở dòng đầu thì cũng đúng, do bản NumPy cũ trên Windows.

**Tự viết:** tạo một patch 3 × 4 toàn giá trị −1000, kiểu `float32`, rồi in shape, dtype và số byte. Kết quả đúng: `(3, 4) float32 48`

<details><summary>Lời giải</summary>

```python
p = np.full((3, 4), -1000.0, dtype=np.float32)
print(p.shape, p.dtype, p.nbytes)
```

</details>

### 3. Chỉ số và cắt lát

Khối CT có thứ tự trục `[z, y, x]`: lát, hàng, cột. Nhầm thứ tự y và x là lỗi hay gặp nhất khi làm ảnh y khoa.

| Biểu thức | Shape | Nghĩa |
| --- | --- | --- |
| `vol[10]` | (128, 128) | Nguyên lát z = 10 |
| `vol[10, 60, 70]` | một số | HU của một voxel (nằm trong nốt) |
| `vol[:, 60, 70]` | (20,) | HU dọc trục Z tại một điểm; dấu `:` là lấy hết |
| `vol[10, 28:92, 38:102]` | (64, 64) | Patch 64 × 64 quanh (60, 70) |

Cắt patch quanh tâm (cy, cx): hàng từ cy − 32 đến trước cy + 32, cột từ cx − 32 đến trước cx + 32. Nếu tâm gần mép ảnh, chỉ số sẽ âm hoặc vượt quá 128 và cắt lát ra mảng nhỏ hơn 64 × 64. Vì vậy `crop_patch` của dự án tạo sẵn một ô toàn −1000 rồi chỉ chép phần giao vào (bài tập 2.3).

#### Tự tay chạy thử

Dùng một mảng nhỏ 2 lát × 3 hàng × 4 cột thay cho `vol`, để nhìn được mọi con số:

```python
v = np.arange(24).reshape(2, 3, 4)  # 2 "lát", mỗi lát 3 hàng x 4 cột
print(v)
print(v[1])                  # nguyên lát 1
print(v[1, 2, 3])            # một phần tử: lát 1, hàng 2, cột 3
print(v[:, 0, 0])            # dọc trục lát tại (0, 0)
print(v[0, 1:3, 1:3])        # cắt ô 2 x 2: hàng 1-2, cột 1-2 (số sau dấu : không lấy)
print(v[0, -1])              # chỉ số âm: hàng cuối của lát 0
```

Kết quả:

```
[[[ 0  1  2  3]
  [ 4  5  6  7]
  [ 8  9 10 11]]

 [[12 13 14 15]
  [16 17 18 19]
  [20 21 22 23]]]
[[12 13 14 15]
 [16 17 18 19]
 [20 21 22 23]]
23
[ 0 12]
[[ 5  6]
 [ 9 10]]
[ 8  9 10 11]
```

Điểm cần thấy: `1:3` lấy chỉ số 1 và 2, không lấy 3. Đó là lý do `28:92` cho đúng 64 hàng. Mỗi chỉ số là một số đơn thì trục đó biến mất: `v[1]` còn 2 trục, `v[1, 2, 3]` chỉ còn một số.

**Tự viết:** từ `v` ở trên, lấy (a) cột 2 của lát 1, và (b) góc dưới bên phải 2 × 2 của lát 0. Kết quả đúng: (a) `[14 18 22]`, (b) `[[ 6  7]` / `[10 11]]`.

<details><summary>Lời giải</summary>

```python
print(v[1, :, 2])
print(v[0, 1:, 2:])      # 1: là từ hàng 1 đến hết, 2: là từ cột 2 đến hết
```

</details>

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

#### Tự tay chạy thử

Năm pixel, hai trong số đó là nốt:

```python
x = np.array([-900, 30, 50, -850, 45])   # HU của 5 pixel
g = np.array([0, 1, 1, 0, 0])            # nhãn thật: pixel 1 và 2 là nốt

pred = x > -400              # so sánh: ra mảng bool
print(pred)
print(x[pred])               # chỉ lấy phần tử có True
print(pred.sum())            # True đếm là 1
print(x[g == 1].mean())      # HU trung bình trong nốt
inter = (pred & (g == 1)).sum()
print(inter, (~pred).sum())  # & là "và", ~ là phủ định
print(2 * inter / (pred.sum() + g.sum()))   # Dice
```

Kết quả:

```
[False  True  True False  True]
[30 50 45]
3
40.0
2 2
0.8
```

Điểm cần thấy: pixel cuối (45 HU) sáng như nốt nhưng nhãn là 0, giống mạch máu trong khối CT. Ngưỡng bắt nhầm nó, nên Dice chỉ còn 2 × 2 / (3 + 2) = 0,8.

**Tự viết:** đếm số pixel trong `x` có HU lớn hơn −100 và nhỏ hơn 100. Kết quả đúng: `3`

<details><summary>Lời giải</summary>

```python
print(((x > -100) & (x < 100)).sum())
# Phải có ngoặc quanh từng phép so sánh: & được tính trước >, thiếu ngoặc sẽ báo lỗi.
```

</details>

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

#### Tự tay chạy thử

```python
a = np.array([[1, 2, 3],
              [4, 5, 6]])
print(a.sum())               # không có axis: cộng tất cả
print(a.sum(axis=0))         # gom trục 0 (các hàng) -> còn 3 số theo cột
print(a.sum(axis=1))         # gom trục 1 (các cột) -> còn 2 số theo hàng
print(a.max(axis=1), a.argmax(axis=1))   # giá trị lớn nhất và vị trí của nó

m = np.zeros((3, 4, 4), dtype=np.uint8)  # mặt nạ 3 lát, mỗi lát 4 x 4
m[1, 1:3, 1:3] = 1
m[2, 1, 1] = 1
print(m.sum(axis=(1, 2)))    # diện tích từng lát
zs, ys, xs = np.nonzero(m)   # tọa độ các ô bằng 1
print(zs, ys, xs)
```

Kết quả:

```
21
[5 7 9]
[ 6 15]
[3 6] [2 2]
[0 4 1]
[1 1 1 1 2] [1 1 2 2 1] [1 2 1 2 1]
```

Điểm cần thấy: shape của `a` là (2, 3); gom trục 0 thì còn (3,), gom trục 1 thì còn (2,). Kết quả của `np.nonzero` đọc theo cột dọc: ô thứ nhất là (z, y, x) = (1, 1, 1), ô cuối là (2, 1, 1).

**Tự viết:** tính trung bình theo từng cột của `a`. Kết quả đúng: `[2.5 3.5 4.5]`

<details><summary>Lời giải</summary>

```python
print(a.mean(axis=0))
```

</details>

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

#### Tự tay chạy thử

```python
r = np.arange(6)
print(r.reshape(2, 3))
print(r.reshape(3, -1).shape)        # -1: để NumPy tự tính chiều còn lại

a = np.array([[1, 2, 3], [4, 5, 6]])
print(a.reshape(3, 2))               # đọc lần lượt rồi xếp lại
print(a.T)                           # đổi hàng thành cột: cùng shape (3, 2), khác thứ tự!

x = np.array([1, 2, 3])
print(x.shape, x[np.newaxis].shape, x[:, np.newaxis].shape)

p = np.zeros((2, 2))
print(np.stack([p, p, p]).shape)        # tạo trục mới ở đầu
print(np.concatenate([p, p, p]).shape)  # nối theo trục có sẵn
```

Kết quả:

```
[[0 1 2]
 [3 4 5]]
(3, 2)
[[1 2]
 [3 4]
 [5 6]]
[[1 4]
 [2 5]
 [3 6]]
(3,) (1, 3) (3, 1)
(3, 2, 2)
(6, 2)
```

Điểm cần thấy: `reshape(3, 2)` và `.T` cùng ra shape (3, 2) nhưng hàng đầu một bên là `[1 2]`, một bên là `[1 4]`. `np.newaxis` đặt ở đâu thì trục mới (độ dài 1) xuất hiện ở đó.

**Tự viết:** cho 4 patch 2 × 2 `ps = [np.full((2, 2), i) for i in range(4)]`, gom thành batch theo quy ước (B, C, H, W). Kết quả đúng: `(4, 1, 2, 2)`

<details><summary>Lời giải</summary>

```python
batch = np.stack(ps)[:, np.newaxis]
print(batch.shape)
```

</details>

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

#### Tự tay chạy thử

```python
a = np.array([[1, 2, 3],
              [4, 5, 6]])            # (2, 3)
print(a + 100)                       # số được kéo giãn ra mọi ô
print(a * np.array([1, 0, -1]))      # (3,) kéo giãn theo hàng
print(a - a.mean(axis=0))            # trừ trung bình từng cột

try:
    a + np.array([1, 2])             # (2, 3) với (2,): 3 và 2 không khớp
except ValueError as e:
    print("Lỗi:", e)
print(a + np.array([[10], [20]]))    # (2, 1): kéo giãn theo cột
```

Kết quả:

```
[[101 102 103]
 [104 105 106]]
[[ 1  0 -3]
 [ 4  0 -6]]
[[-1.5 -1.5 -1.5]
 [ 1.5  1.5  1.5]]
Lỗi: operands could not be broadcast together with shapes (2,3) (2,) 
[[11 12 13]
 [24 25 26]]
```

Điểm cần thấy: muốn cộng mỗi hàng một số khác nhau thì phải dùng shape (2, 1), không phải (2,). Khi gặp đúng câu lỗi `could not be broadcast` này, hãy in shape hai vế ra rồi so từ phải sang trái.

**Tự viết:** cho `x = np.ones((2, 3, 2, 2))` theo quy ước (B, C, H, W) và trọng số kênh `s = np.array([[1, 2, 3], [0, 0, 1]])` có shape (B, C). Nhân mỗi kênh với trọng số của nó như `SEBlock`, rồi in tổng mỗi kênh. Kết quả đúng: `[[ 4.  8. 12.]` / `[ 0.  0.  4.]]` (mỗi kênh có 4 pixel, mỗi pixel bằng trọng số).

<details><summary>Lời giải</summary>

```python
y = x * s[:, :, None, None]     # (2, 3) -> (2, 3, 1, 1), kéo giãn ra (2, 3, 2, 2)
print(y.sum(axis=(2, 3)))
```

</details>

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

#### Tự tay chạy thử

```python
u = np.array([1, 2, 3])
v = np.array([4, 5, 6])
print(u @ v, np.dot(u, v), (u * v).sum())   # ba cách tính tích vô hướng

A = np.array([[1, 2, 3], [4, 5, 6]])        # (2, 3)
B = np.array([[1, 0], [0, 1], [2, 1]])      # (3, 2)
print(A @ B)                                # (2, 3) @ (3, 2) -> (2, 2)
print((B @ A).shape)                        # (3, 2) @ (2, 3) -> (3, 3): đổi thứ tự là ra kết quả khác
try:
    A * B                                   # nhân từng phần tử cần cùng shape
except ValueError as e:
    print("Lỗi:", e)

W = np.array([[0.5, -1.0, 2.0], [1.0, 0.0, 1.0]])   # lớp Linear(3, 2)
b = np.array([0.1, -0.2])
X = np.array([[2.0, 1.0, 1.0],              # batch 2 mẫu, mỗi hàng 1 mẫu
              [0.0, 0.0, 1.0]])
print(X @ W.T + b)
```

Kết quả:

```
32 32 32
[[ 7  5]
 [16 11]]
(3, 3)
Lỗi: operands could not be broadcast together with shapes (2,3) (3,2) 
[[2.1 2.8]
 [2.1 0.8]]
```

Điểm cần thấy: hàng đầu của `X @ W.T + b` chính là ví dụ `W @ x + b` ở trên. Mẫu thứ hai (0, 0, 1) cho 2 + 0,1 = 2,1 và 1 − 0,2 = 0,8. Một phép `@` tính cùng lúc cho cả batch.

**Tự viết:** tính tay `[[1, 2], [3, 4]] @ [[0, 1], [1, 0]]` ra giấy trước, rồi kiểm tra bằng NumPy. Kết quả đúng: `[[2 1]` / `[4 3]]`

<details><summary>Lời giải</summary>

```python
print(np.array([[1, 2], [3, 4]]) @ np.array([[0, 1], [1, 0]]))
# Ô [0, 0] = 1 x 0 + 2 x 1 = 2. Nhân bên phải với ma trận này là đổi chỗ hai cột.
```

</details>

### 9. View và copy

Cắt lát trong NumPy trả về view: một cửa sổ nhìn vào cùng vùng nhớ, không phải bản sao. Sửa view là sửa luôn mảng gốc.

```python
p = vol[10, :4, :4]          # view
p[0, 0] = 999
vol[10, 0, 0]                # 999.0: mảng gốc đã bị đổi!

p = vol[10, :4, :4].copy()   # bản sao độc lập, sửa thoải mái
```

Khi hàm của bạn sửa giá trị trong một mảng cắt ra từ dữ liệu gốc, hãy `.copy()` trước. Ngược lại, các phép như `np.clip(x, ...)` hay `x + 1` luôn tạo mảng mới, không đụng vào `x`.

#### Tự tay chạy thử

```python
a = np.arange(6)
v = a[1:4]                   # cắt lát: view
v[0] = 99
print(a)                     # a bị đổi theo

a = np.arange(6)
c = a[1:4].copy()            # bản sao
c[0] = -1
print(a, c)                  # a giữ nguyên

a = np.arange(6)
s = a[a > 2]                 # chọn bằng mảng bool: luôn là bản sao
s[:] = 0
print(a, s)
print(np.shares_memory(a, a[1:4]), np.shares_memory(a, a + 1))
```

Kết quả:

```
[ 0 99  2  3  4  5]
[0 1 2 3 4 5] [-1  2  3]
[0 1 2 3 4 5] [0 0 0]
True False
```

Điểm cần thấy: cắt lát bằng dấu `:` cho view, còn chọn bằng mảng bool cho bản sao. `np.shares_memory` cho biết hai mảng có dùng chung vùng nhớ không, rất tiện khi nghi ngờ.

**Tự viết:** đoán trước kết quả rồi mới chạy:

```python
a = np.arange(6)
p = a[:2]
p *= 10
print(a)
```

Kết quả đúng: `[ 0 10  2  3  4  5]`

<details><summary>Giải thích</summary>

`p *= 10` nhân tại chỗ, ngay trên vùng nhớ mà `p` đang nhìn, nên `a` đổi theo. Nếu viết `p = p * 10` thì vế phải tạo mảng mới, tên `p` chuyển sang trỏ vào mảng mới đó, và `a` giữ nguyên.

</details>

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

#### Tự tay chạy thử

```python
import matplotlib.pyplot as plt

img = np.arange(16).reshape(4, 4)
plt.imshow(img, cmap="gray")         # số nhỏ -> tối, số lớn -> sáng
plt.colorbar()                       # thanh thang màu bên cạnh
plt.title("Mảng 4 x 4")
plt.show()

m = np.zeros((4, 4)); m[1:3, 1:3] = 1
plt.imshow(img, cmap="gray")
plt.contour(m, levels=[0.5], colors="red")   # viền của vùng bằng 1
plt.show()
```

Kết quả là hai hình:

![Mảng 4 x 4 vẽ thang xám kèm thanh màu, và cùng mảng có viền đỏ quanh ô 2 x 2 ở giữa](hinh/vd10_vidu.png)

Điểm cần thấy: ô `[0, 0]` (số 0) đen nhất và nằm ở góc trên bên trái, ô `[3, 3]` (số 15) trắng nhất ở góc dưới bên phải. Trục dọc đánh số từ trên xuống, đúng thứ tự hàng của mảng. Viền đỏ bao quanh ô 2 × 2 ở giữa, chỗ `m` bằng 1.

**Tự viết:** vẽ hai đường loss trên cùng một hình, có nhãn trục và chú thích. Dữ liệu: `epochs = range(1, 6)`, `train = [0.9, 0.6, 0.45, 0.38, 0.35]`, `val = [0.95, 0.7, 0.55, 0.52, 0.53]`. Kết quả đúng: hai đường cùng đi xuống; đường val chững lại ở epoch 4 rồi nhích lên ở epoch 5, dấu hiệu đầu tiên của overfitting (Bài 24).

<details><summary>Lời giải</summary>

```python
epochs = range(1, 6)
train = [0.9, 0.6, 0.45, 0.38, 0.35]
val = [0.95, 0.7, 0.55, 0.52, 0.53]
plt.plot(epochs, train, label="train")
plt.plot(epochs, val, label="val")
plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend()
plt.show()
```

</details>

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

## Bài 3B. Tensor PyTorch

Tensor là mảng của PyTorch: cú pháp gần như giống hệt NumPy, cộng thêm hai khả năng mà deep learning cần là chạy trên GPU và tự tính đạo hàm. Học xong bài này, bạn đọc được mọi dòng biến đổi shape trong `src/models/` và `src/losses/`. Cuối bài, lần đầu tiên bạn tự huấn luyện một mô hình.

### Mục tiêu

- Chuyển qua lại giữa NumPy và tensor, hiểu `dtype` và `device`.
- Đổi shape theo quy ước (B, C, H, W) và đọc được từng dòng `forward` của `SEBlock`.
- Tính Dice từng mẫu và soft Dice loss bằng tensor.
- Hiểu phép nhân ma trận theo batch trong attention, và vì sao PAM tốn bộ nhớ.
- Chạy một vòng huấn luyện đầu tiên và đọc đúng kết quả của nó.

### 1. Tensor và ndarray

```python
import torch
t1 = torch.tensor([[1., 2.], [3., 4.]])   # từ list: float32
ti = torch.tensor([1, 2, 3])               # số nguyên: int64
t0 = torch.zeros(2, 3)                     # giống np.zeros
t1[1, 0].item()                            # 3.0: đổi tensor 1 phần tử thành số Python
```

| Việc | NumPy → tensor | tensor → NumPy |
| --- | --- | --- |
| Dùng chung bộ nhớ, không chép | `torch.from_numpy(a)` | `t.numpy()` (chỉ khi t ở CPU) |
| Chép ra bản mới | `torch.tensor(a)` | `t.detach().cpu().numpy().copy()` |

`torch.from_numpy` không chép dữ liệu: sửa mảng NumPy là tensor đổi theo. Giống chuyện view và copy ở Bài 3A.

Tensor có thêm `device`: nơi nó nằm (CPU hay GPU). `x = x.to("cuda")` chuyển lên GPU. Hai tensor chỉ tính với nhau được khi cùng device; quên chuyển sẽ gặp lỗi `Expected all tensors to be on the same device`. Trong `train.py`, mỗi batch đều được `.to(device)` trước khi đưa vào mô hình.

### 2. Quy ước (B, C, H, W) và đổi shape

Mọi tensor ảnh trong dự án có 4 trục: số mẫu B, số kênh C, chiều cao H, chiều rộng W. Một batch đầu vào là (16, 1, 64, 64); sau stem là (16, 32, 64, 64).

| Hàm | Ví dụ | Shape |
| --- | --- | --- |
| `unsqueeze(i)` / `[None]` | `img.unsqueeze(0)`, `img[None, None]` | (64, 64) → (1, 64, 64) → (1, 1, 64, 64) |
| `squeeze()` | `t.squeeze()` | Bỏ mọi trục độ dài 1 |
| `view` / `reshape` | `s.view(b, c, 1, 1)` | Xếp lại, tổng số phần tử giữ nguyên |
| `permute` | `x.permute(0, 3, 1, 2)` | (B, H, W, C) → (B, C, H, W) |
| `flatten(1)` | `feat.flatten(1)` | (4, 32, 1, 1) → (4, 32) |

`view` chỉ chạy khi dữ liệu nằm liền mạch trong bộ nhớ. Sau `permute`, dữ liệu không còn liền mạch, nên `view` báo lỗi; khi đó dùng `reshape` (tự chép khi cần). `permute(0, 3, 1, 2)` đọc là: trục mới thứ 0 lấy từ trục cũ 0, trục mới thứ 1 lấy từ trục cũ 3, v.v.

Đọc từng dòng `SEBlock.forward` trong `src/models/blocks.py`, với x shape (B, C, H, W):

```python
b, c = x.shape[:2]                     # lấy B và C
s = self.fc(self.pool(x).flatten(1))   # pool: (B, C, 1, 1) -> flatten(1): (B, C) -> fc: (B, C)
return x * s.view(b, c, 1, 1)          # (B, C, H, W) * (B, C, 1, 1) -> (B, C, H, W)
```

- `self.pool` là `AdaptiveAvgPool2d(1)`: lấy trung bình mỗi kênh, H × W thành 1 × 1. Nó tương đương `x.mean(dim=(2, 3))` nhưng giữ lại hai trục 1.
- `self.fc` là hai lớp Linear có Sigmoid ở cuối, nên `s` là một trọng số trong (0, 1) cho từng kênh của từng mẫu.
- `view(b, c, 1, 1)` + broadcasting: mỗi kênh được nhân với đúng một số trên mọi pixel. Kênh quan trọng được giữ, kênh ít quan trọng bị làm mờ đi.

### 3. Phép toán theo chiều: Dice từng mẫu

Trong PyTorch, tham số `axis` của NumPy gọi là `dim`. Với tensor (B, 1, H, W), `sum(dim=(1, 2, 3))` cộng mọi pixel của từng mẫu và ra một vector (B,).

```python
inter = (pred * target).sum(dim=(1, 2, 3))                       # (B,)
dice = 2 * inter / (pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)))
```

Với batch 2 mẫu, mẫu 0 là ví dụ bỏ sót 1 pixel của Bài 1, mẫu 1 khớp hoàn toàn: kết quả là `tensor([0.8571, 1.0000])`.

Dự án tính Dice riêng từng mẫu rồi mới lấy trung bình. Nếu cộng gộp cả batch rồi mới tính, một patch có nốt to sẽ át hẳn các patch nốt nhỏ, và mô hình học kém trên nốt nhỏ.

**Soft Dice loss.** Khi huấn luyện, dự án không đặt ngưỡng 0,5 mà dùng thẳng xác suất p (lý do sẽ rõ ở Bài 6–7: phép đặt ngưỡng không có đạo hàm):

$$
\text{Dice}_{\text{soft}} = \frac{2\sum p\,g + \varepsilon}{\sum p + \sum g + \varepsilon}, \qquad \mathcal{L} = 1 - \text{mean}(\text{Dice}_{\text{soft}})
$$

Ví dụ tính tay: patch 4 × 4, nốt 4 ô giữa có p = 0,9, 12 ô còn lại có p = 0,1. Σp·g = 4 × 0,9 = 3,6; Σp = 3,6 + 1,2 = 4,8; Σg = 4. Soft Dice = 7,2 / 8,8 ≈ 0,818, loss ≈ 0,182. Nếu đặt ngưỡng 0,5 thì Dice = 1, nhưng soft Dice vẫn phạt mô hình vì chưa tự tin tuyệt đối.

### 4. Nhân ma trận theo batch và softmax

Toán tử `@` trên tensor 3 chiều nhân ma trận riêng cho từng mẫu: (B, N, d) @ (B, d, N) → (B, N, N). `softmax(dim=-1)` đưa mỗi hàng về các số dương cộng lại bằng 1, coi như "tỷ lệ chú ý".

```python
def attention(q, k, v):                    # q, k, v: (B, N, d)
    d = q.shape[-1]
    A = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(d), dim=-1)   # (B, N, N)
    return A @ v, A                         # (B, N, d)
```

Với 3 "token" `q = k = [[1, 0], [0, 1], [1, 1]]`, hàng đầu của A là [0,40; 0,20; 0,40]: token 1 chú ý nhiều vào chính nó và token 3 (cùng hướng), ít vào token 2 (vuông góc). Phần ý nghĩa sẽ học kỹ ở Bài 16; ở đây chỉ cần nắm shape.

**Vì sao PAM tốn bộ nhớ.** PAM coi mỗi pixel là một token. Tầng 1 có N = 64 × 64 = 4096 token, nên A có 4096 × 4096 ≈ 16,8 triệu số:

| Mức | Dung lượng (float32) |
| --- | --- |
| Một ảnh, tầng 1 | 64 MiB |
| Batch 16, tầng 1 | 1 GiB |
| Tầng 3 (16 × 16) so với tầng 1 | Ít hơn 256 lần |
| AAC (pool về 8 × 8 = 64 token) | Chỉ 64 × 64 số mỗi ảnh |

Đây là lý do các cấu hình có PAM chậm hơn baseline 4–5 lần, và vì sao AAC phải pool về 8 × 8 trước khi làm self-attention.

### 5. Theo dõi shape qua cả mạng

Kiểm lại sơ đồ chữ U bằng code. Các lớp `nn.Conv2d` và `nn.ConvTranspose2d` dưới đây tạm coi là hộp đen biến đổi shape (Bài 8 sẽ mở ra):

```python
x = torch.zeros(1, 32, 64, 64)                       # sau stem
for cin, cout in [(32, 64), (64, 128), (128, 256)]:
    x = nn.Conv2d(cin, cout, 3, stride=2, padding=1)(x)
    print(tuple(x.shape))     # (1, 64, 32, 32) -> (1, 128, 16, 16) -> (1, 256, 8, 8)
up = nn.ConvTranspose2d(256, 256, 2, stride=2)(x)     # (1, 256, 16, 16)
cat = torch.cat([up, torch.zeros(1, 128, 16, 16)], dim=1)   # (1, 384, 16, 16)
```

- Encoder: mỗi tầng gấp đôi kênh, giảm nửa H và W.
- Decoder: `ConvTranspose2d(stride=2)` nhân đôi H và W; `torch.cat(..., dim=1)` nối kênh của nhánh đi lên với skip connection, nên 256 + 128 = 384 kênh.

### 6. Xem trước `requires_grad` và `no_grad`

Tensor tạo với `requires_grad=True` (như mọi trọng số của mô hình) được PyTorch ghi lại mọi phép tính, để sau này tính đạo hàm. Trong khối `with torch.no_grad():` việc ghi lại bị tắt. Dự án dùng `no_grad` khi validate và evaluate, vì không cần đạo hàm, chạy nhanh hơn và tốn ít bộ nhớ hơn.

```python
w = torch.tensor(2.0, requires_grad=True)
(w * 3).requires_grad          # True
with torch.no_grad():
    (w * 3).requires_grad      # False
```

### 7. Bài xem trước: huấn luyện mô hình 2 tham số

Mô hình nhỏ nhất có thể: xác suất một pixel là nốt chỉ phụ thuộc độ sáng x của chính pixel đó:

$$
p = \sigma(w \cdot x + b) = \frac{1}{1 + e^{-(w x + b)}}
$$

Chỉ có hai tham số w và b. Dữ liệu là 7 patch của khối CT giả lập (z = 7 đến 13).

```python
w = torch.zeros(1, requires_grad=True)
b = torch.zeros(1, requires_grad=True)
opt = torch.optim.Adam([w, b], lr=0.5)
for step in range(500):
    p = torch.sigmoid(w * x + b)                 # forward: dự đoán
    loss = F.binary_cross_entropy(p, y)          # đo độ sai
    opt.zero_grad()                              # 3 dòng hộp đen:
    loss.backward()                              # tính hướng sửa w, b
    opt.step()                                   # sửa w, b một chút
```

Ba dòng cuối tạm coi là hộp đen: chúng chỉnh w, b theo hướng làm loss giảm. Bài 6 và 7 sẽ mở chúng ra.

Hai thí nghiệm, kết quả chạy thật:

| Thí nghiệm | Loss đầu → cuối | Dice trên dữ liệu train | Dice trên lát giữa (có mạch máu) |
| --- | --- | --- | --- |
| A: train trên cả 7 lát | 0,693 → 0,034 | 0 (không dự đoán pixel nào) | 0 |
| B: train trên 4 lát không có mạch máu | 0,693 → 0,0005 | 1,0 | 0,37 |

Ba bài học từ hai thí nghiệm này sẽ theo bạn suốt giáo trình:

1. **Loss giảm chưa chắc mô hình tốt.** Trong vùng sáng có 1024 pixel mạch máu và chỉ 455 pixel nốt. Mô hình chỉ nhìn độ sáng nên không phân biệt được hai loại; cách giảm loss tốt nhất của nó là đoán "không phải nốt" cho mọi pixel (xác suất cho pixel nốt chỉ khoảng 0,28). Vì 98% pixel là nền, loss vẫn rất thấp. Đây là hiện tượng mất cân bằng lớp, và là lý do dự án dùng Dice làm loss chính, không chỉ BCE.
2. **Giỏi trên dữ liệu train chưa chắc giỏi trên dữ liệu mới.** B học được quy tắc "sáng là nốt" vì 4 lát train không có mạch máu. Gặp lát có mạch máu, nó tô luôn mạch máu (497 pixel), y hệt phương pháp ngưỡng ở Bài 3A. Đây chính là bài toán kiểm định ngoại viện của dự án ở quy mô tí hon: dữ liệu mới khác dữ liệu train thì điểm sụt.
3. **Phải nhìn ngữ cảnh.** Nốt tròn, mạch máu dài; phân biệt chúng cần nhìn cả vùng xung quanh mỗi pixel. Đó là điều mạng tích chập làm được (Phần 2).

### Trong dự án

| Thao tác | Ở đâu |
| --- | --- |
| `torch.from_numpy`, `.to(device)` | `src/data/dataset.py`, vòng lặp trong `src/train.py` |
| `flatten(1)`, `view(b, c, 1, 1)` | `SEBlock` trong `src/models/blocks.py` |
| `sum(dim=(1, 2, 3))` | `dice_loss` trong `src/losses/dice.py` |
| `@`, `softmax` theo batch | `PAM`, `CAM` trong `src/models/attention.py`, `AAC` trong `src/models/aac.py` |
| `torch.cat(..., dim=1)` | Decoder trong `src/models/caaf_resunet.py` |
| `torch.no_grad()` | Validate trong `train.py`, `src/evaluate.py` |

### Mở rộng

Bài toán ở thí nghiệm A có tên riêng trong phân đoạn ảnh y khoa: nền chiếm hầu hết pixel, đối tượng cần tìm rất nhỏ. Các loss như Dice, Focal, Tversky đều ra đời để xử lý nó; dự án dùng Dice + BCE với hệ số 0,2.

### Bài tập (notebook Bai3B\_ThucHanh\_Tensor.ipynb)

14 bài, 35 phép chấm. Đạt từ 32/35 trở lên là đủ vững để sang Phần 1 (mạng nơ-ron). Mức: L = làm quen, V = vận dụng, D = gắn với dự án.

- Phần 1, tensor và ndarray: 1.1 (L) tạo tensor, xem dtype, dùng .item(); 1.2 (V) chuyển từ NumPy, thấy from\_numpy dùng chung bộ nhớ.
- Phần 2, đổi shape: 2.1 (L) unsqueeze, squeeze; 2.2 (V) permute, flatten; 2.3 (D) viết lại phép tính của SEBlock bằng tensor.
- Phần 3, theo chiều: 3.1 (V) Dice từng mẫu; 3.2 (D) soft Dice loss như dự án.
- Phần 4, attention: 4.1 (V) hàm attention với bmm và softmax; 4.2 (D) tính bộ nhớ ma trận chú ý của PAM.
- Phần 5, shape qua mạng: 5.1 (D) hàm enc\_shapes, so với mạng thật; 5.2 (V) upsample và nối skip.
- Phần 6: 6.1 (L) requires\_grad và no\_grad.
- Phần 7, bài xem trước: 7.1 (D) hoàn thành vòng huấn luyện, chạy hai thí nghiệm; 7.2 (D) giải thích kết quả bằng lời.

<details><summary>Đáp án Bài 3B</summary>

```python
# 1.1
dtypes = [torch.float32, torch.float32, torch.int64]
val = t1[1, 0].item()            # 3.0

# 1.2
x = torch.from_numpy(X_np)
y = torch.from_numpy(Y_np).float()
# shared == 5.0: from_numpy không chép dữ liệu

# 2.1
s3, s4, back = img.unsqueeze(0), img[None, None], img[None, None].squeeze()

# 2.2
chw = hwc.permute(0, 3, 1, 2)
flat = feat.flatten(1)

# 2.3
pooled = x_se.mean(dim=(2, 3))
s = torch.sigmoid(pooled)
out = x_se * s.view(4, 32, 1, 1)

# 3.1
def dice_per_sample(pred, target):
    inter = (pred * target).sum(dim=(1, 2, 3))
    total = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    d = 2 * inter / total.clamp(min=1e-12)
    return torch.where(total == 0, torch.ones_like(d), d)

# 3.2
def soft_dice_loss(prob, target, eps=1e-6):
    inter = (prob * target).sum(dim=(1, 2, 3))
    denom = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = (2 * inter + eps) / (denom + eps)
    return 1 - dice.mean()

# 4.1
def attention(q, k, v):
    d = q.shape[-1]
    A = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(d), dim=-1)
    return A @ v, A

# 4.2 -> 64 MiB, 1 GiB, 256 lần
N = 64 * 64
mib_one = N * N * 4 / 2 ** 20
gib_batch = 16 * N * N * 4 / 2 ** 30
ratio = (N * N) / ((16 * 16) ** 2)

# 5.1
def enc_shapes(c=32, h=64, levels=4):
    return [(c * 2 ** i, h // 2 ** i, h // 2 ** i) for i in range(levels)]

# 5.2 -> (1, 256, 16, 16), (1, 384, 16, 16)
up = nn.ConvTranspose2d(256, 256, 2, stride=2)(b)
cat = torch.cat([up, x3], dim=1)

# 6.1 -> [True, False]

# 7.1
p = torch.sigmoid(w * xs + b)
loss = F.binary_cross_entropy(p, ys)

# 7.2 -> n_bright_pos = 455, n_bright_neg = 1024; phần giải thích xem mục 7 của bài
```

</details>

---

[Mục lục](00_MucLuc.md) · [← Bài 2](Bai02_Python_OOP.md)
