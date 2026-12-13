# Học Deep Learning qua dự án CAAF-ResUNet

Dec 12, 2026 · @Minh Trí

## Cách dùng giáo trình

Giáo trình lấy chính dự án MV\_CAAFNet (phục dựng CAAF-ResUNet) làm bài mẫu. Mỗi khái niệm được học xong là chỉ ra được nó nằm ở file nào, hàm nào trong code của bạn.

**Hồ sơ người học (từ khảo sát 2026-12-12)**

- Đã vững: đạo hàm, quy tắc chuỗi, xác suất cơ bản.
- Cần bổ sung: vector và ma trận, Python, PyTorch.
- Mục tiêu: tự sửa và mở rộng code, trả lời hội đồng, viết bài báo, hiểu bản chất deep learning.

**Cấu trúc mỗi bài**

1. Mục tiêu: học xong làm được gì.
2. Khái niệm: giải thích bằng hình ảnh đời thường trước, định nghĩa chính xác sau.
3. Ví dụ số: tính tay trên vài con số nhỏ.
4. Trong dự án: file, hàm, dòng code tương ứng.
5. Code chạy thử: đoạn ngắn chạy được trên Colab, giải thích từng dòng.
6. Mở rộng: tối đa 3 câu liên hệ kiến thức rộng hơn.
7. Bài tập: tự làm, đáp án ở cuối bài; quiz trắc nghiệm làm trong chat.

**Quy ước**

- Thuật ngữ tiếng Anh giữ nguyên, lần đầu xuất hiện kèm nghĩa tiếng Việt.
- Kích thước tensor viết theo thứ tự (B, C, H, W): số mẫu trong batch, số kênh, chiều cao, chiều rộng.
- Học tuần tự: làm xong quiz của bài trước rồi mới sang bài sau. Chỗ nào chưa hiểu, hỏi lại ngay trong chat.

## Lộ trình

Lộ trình gồm 28 bài trong 10 phần. Mỗi bài dựa trên kiến thức của bài trước. Cột cuối chỉ chỗ khái niệm đó xuất hiện trong code dự án.

| Phần | Bài | Nội dung | Trong dự án |
| --- | --- | --- | --- |
| 0. Nền tảng | 1 | Bài toán: ảnh CT, đơn vị HU, patch, mặt nạ | `src/data/ct_utils.py`, `preprocess_*.py` |
| 0. Nền tảng | 2 | Python tối thiểu để đọc code dự án | `configs/*.yaml`, `src/train.py` |
| 0. Nền tảng | 3 | Mảng, vector, ma trận, tensor và shape | `src/data/dataset.py` |
| 1. Mạng nơ-ron | 4 | Nơ-ron, trọng số, bias; ReLU, sigmoid, softmax | `src/models/` |
| 1. Mạng nơ-ron | 5 | Hàm mất mát; Binary Cross-Entropy | `src/losses/bal.py` |
| 1. Mạng nơ-ron | 6 | Gradient descent và learning rate | `src/train.py` (AdamW) |
| 1. Mạng nơ-ron | 7 | Lan truyền ngược và autograd | `loss.backward()` trong `train.py` |
| 2. Mạng tích chập | 8 | Tích chập 2D: kernel, stride, padding | `src/models/blocks.py` |
| 2. Mạng tích chập | 9 | Kênh, feature map, vùng tiếp nhận | encoder trong `caaf_resunet.py` |
| 2. Mạng tích chập | 10 | Batch Normalization và pooling | `ResidualConvModule`, pool trong `aac.py` |
| 2. Mạng tích chập | 11 | `nn.Module`: tự viết một CNN nhỏ | `caaf_resunet.py` |
| 3. Kiến trúc phân đoạn | 12 | Phân đoạn ảnh và U-Net: encoder, decoder, skip | `ResUNetFamily` |
| 3. Kiến trúc phân đoạn | 13 | Kết nối tắt (residual), RCM, ResUNet | `blocks.ResidualConvModule`, `Stem`Block |
| 3. Kiến trúc phân đoạn | 14 | Tích chập giãn và ASPP | `aspp.ASPP` |
| 3. Kiến trúc phân đoạn | 15 | Squeeze-Excitation và cổng chú ý của decoder | `blocks.SEBlock`, `AttentionModule` |
| 4. Cơ chế chú ý | 16 | Self-attention: Q, K, V, softmax | `aac.py` |
| 4. Cơ chế chú ý | 17 | PAM và CAM (DANet) | `attention.py` |
| 4. Cơ chế chú ý | 18 | AAC và AAF: trộn chú ý thích nghi | `aac.py`, `aaf.py` |
| 5. Hàm mất mát phân đoạn | 19 | Dice và IoU | `losses/dice.py`, `metrics.py` |
| 5. Hàm mất mát phân đoạn | 20 | Loss biên: Sobel, Laplacian | `losses/sobel.py`, `laplacian.py` |
| 5. Hàm mất mát phân đoạn | 21 | EDT, Hausdorff và hiện tượng co mặt nạ | `hausdorff_edt.py`, `compute_edt.py` |
| 6. Huấn luyện | 22 | Epoch, batch; train/val/test; chia theo bệnh nhân | `make_splits.py`, `dataset.py` |
| 6. Huấn luyện | 23 | Optimizer, lịch learning rate, warmup | `train.py` |
| 6. Huấn luyện | 24 | Overfitting, augmentation, checkpoint, tái lập | `train.py`, `utils.py` |
| 7. Đánh giá | 25 | Chỉ số đánh giá và quy ước biên | `metrics.py`, `evaluate.py` |
| 7. Đánh giá | 26 | Kiểm định thống kê, rò rỉ dữ liệu, ngoại viện | `stats_test.py`, `evaluate_external.py` |
| 8. Sản phẩm | 27 | ONNX và suy luận từ 2D ra 3D | `export_bundle.py`, `caafseg/segment.py` |
| 9. Nghiên cứu | 28 | Đọc bài báo, thiết kế thực nghiệm, mở rộng (nnU-Net, SSM) | `docs/` |

## Bài 1. Bài toán của dự án: ảnh CT, HU, patch và mặt nạ

Dự án làm phân đoạn nhị phân: với mỗi pixel của một ô ảnh CT 64×64, mạng trả lời "pixel này có thuộc nốt phổi không". Bài này giải thích dữ liệu đầu vào và đầu ra trông như thế nào, trước khi học mạng.

### Mục tiêu

- Hiểu ảnh CT là một lưới số, và HU là gì.
- Tự tính được phép chuẩn hóa HU về khoảng \[0, 1\].
- Hiểu patch, mặt nạ, mặt nạ đồng thuận, và "phân đoạn" nghĩa là gì.

### 1. Ảnh là một lưới số

Máy tính không "thấy" ảnh, nó chỉ thấy một bảng số. Ảnh xám là bảng 2 chiều: mỗi ô (pixel) giữ một số chỉ độ sáng.

- Một lát CT thường là bảng 512 × 512 số.
- Một lần chụp gồm hàng trăm lát xếp chồng, tạo thành khối 3 chiều `(Z, Y, X)`. Mỗi ô trong khối gọi là voxel.
- Khoảng cách thật giữa hai ô tính bằng mm, gọi là spacing. Trục Z (giữa các lát) thường thưa hơn trục Y, X.

### 2. Đơn vị HU (Hounsfield Unit)

Số trong ảnh CT không phải độ sáng tùy ý mà là mức hấp thụ tia X, đo bằng HU. Thang này cố định: không khí khoảng −1000, nước bằng 0.

| Chất | HU xấp xỉ |
| --- | --- |
| Không khí | −1000 |
| Mô phổi (nhiều khí) | −900 đến −500 |
| Mỡ | −100 |
| Nước | 0 |
| Mô mềm, nốt đặc | +20 đến +60 |
| Xương | vài trăm đến trên +1000 |

Vì phổi chứa đầy khí còn nốt đặc gần giống mô mềm, nốt nổi lên rất rõ trên nền phổi tối. Đó là lý do bài toán này làm được.

### 3. Cửa sổ HU và chuẩn hóa về \[0, 1\]

Mạng học ổn định hơn khi đầu vào là số nhỏ, cùng thang. Dự án kẹp HU vào cửa sổ \[−1000, 400\] rồi đưa tuyến tính về \[0, 1\]:

$$
x = \frac{\operatorname{clip}(HU, -1000, 400) + 1000}{1400}
$$

`clip` nghĩa là giá trị nhỏ hơn −1000 bị nâng lên −1000, lớn hơn 400 bị hạ xuống 400. Cửa sổ này giữ đủ dải từ khí đến mô mềm, còn chi tiết bên trong xương bị cắt bỏ vì không cần cho bài toán.

Ví dụ tính tay:

| HU | Sau kẹp | x |
| --- | --- | --- |
| −1000 | −1000 | 0 |
| −500 | −500 | 500 / 1400 = 0,357 |
| 0 | 0 | 1000 / 1400 = 0,714 |
| 40 | 40 | 1040 / 1400 = 0,743 |
| 1200 | 400 | 1 |

### 4. Patch: ô nhỏ cắt quanh nốt

Nốt phổi rất nhỏ so với lát 512 × 512. Dự án cắt một ô 64 × 64 quanh nốt, gọi là patch, để mạng tập trung vào vùng cần xem và tính toán nhẹ hơn.

- Tâm cắt là trọng tâm 3D của nốt, dùng chung cho mọi lát của nốt đó.
- Nếu ô chạm mép ảnh, phần thiếu được đệm bằng −1000 (coi như không khí), sau chuẩn hóa thành 0.
- Cái giá phải trả: mạng mất ngữ cảnh rộng và luôn được "cho biết" nốt ở gần giữa ô. Bạn sẽ gặp lại điểm yếu này ở phần Đánh giá.

### 5. Mặt nạ và mặt nạ đồng thuận

Mặt nạ (mask) là một bảng cùng kích thước với patch, mỗi ô là 1 nếu thuộc nốt và 0 nếu không. Mặt nạ do bác sĩ vẽ tay.

Trong LIDC-IDRI, mỗi nốt được 1 đến 4 bác sĩ vẽ độc lập, và họ không vẽ giống hệt nhau. Dự án gộp lại theo đồng thuận ≥ 50%: một pixel là 1 nếu ít nhất một nửa số bác sĩ đã vẽ nốt này cùng tô pixel đó.

- 3 bác sĩ, pixel được 2 người tô: 2/3 ≈ 67% ≥ 50%, nên là 1.
- 3 bác sĩ, pixel được 1 người tô: 33% < 50%, nên là 0.
- 4 bác sĩ, pixel được 2 người tô: đúng 50%, nên là 1.

### 6. Phân đoạn là gì

Có ba kiểu bài toán thị giác hay gặp:

- Phân loại: cả ảnh nhận một nhãn ("có nốt" hoặc "không có nốt").
- Phát hiện: vẽ một hộp quanh vật thể.
- Phân đoạn: gán nhãn cho từng pixel. Dự án thuộc loại này.

Mạng xuất ra một bảng xác suất p ∈ \[0, 1\] cho từng pixel. Đặt ngưỡng 0,5: pixel có p ≥ 0,5 thành 1, còn lại thành 0. Kết quả là mặt nạ dự đoán, đem so với mặt nạ của bác sĩ.

Để đo độ khớp, dự án dùng Dice (học kỹ ở Bài 19). Gọi A là tập pixel dự đoán bằng 1, B là tập pixel thật bằng 1:

$$
\text{Dice} = \frac{2\,|A \cap B|}{|A| + |B|}
$$

Dice bằng 1 là khớp hoàn toàn, bằng 0 là không trùng pixel nào.

### 7. Ví dụ số trên patch 4 × 4

Thu nhỏ patch còn 4 × 4 để tính tay. Nốt chiếm 4 ô ở giữa.

| HU | cột 0 | cột 1 | cột 2 | cột 3 |
| --- | --- | --- | --- | --- |
| hàng 0 | −850 | −800 | −780 | −820 |
| hàng 1 | −790 | −20 | 30 | −760 |
| hàng 2 | −770 | 40 | 60 | −750 |
| hàng 3 | −830 | −700 | −740 | −880 |

Sau chuẩn hóa, 4 ô giữa thành 0,700; 0,736; 0,743; 0,757, các ô phổi quanh đó chỉ khoảng 0,09 đến 0,21. Mạng giả định cho xác suất 4 ô giữa là 0,92; 0,81; 0,88; 0,45, các ô khác đều dưới 0,5.

- Mặt nạ dự đoán: 3 ô bằng 1, ô có p = 0,45 bị bỏ sót.
- |A| = 3, |B| = 4, |A ∩ B| = 3, nên Dice = 2 × 3 / (3 + 4) = 6/7 ≈ 0,857.

Dự đoán nhỏ hơn thật một chút gọi là vẽ thiếu (under-segmentation). Đây chính là hiện tượng co mặt nạ bạn sẽ phân tích ở Bài 21.

### Trong dự án

| Việc | Ở đâu |
| --- | --- |
| Cắt đáy HU về −1000 | `floor_hu` trong `src/data/ct_utils.py` (hằng `HU_FLOOR = -1000.0`) |
| Chuẩn hóa \[−1000, 400\] → \[0, 1\] | `window_hu(x, lo=-1000.0, hi=400.0)` trong `ct_utils.py` |
| Cắt patch 64 × 64, đệm −1000 | `crop_patch(img2d_yx, cy, cx, size=64, pad_value=HU_FLOOR)` |
| Gộp mặt nạ đồng thuận ≥ 50% | `src/data/preprocess_lidc.py` |
| Đọc `image`, `mask`, `dist` từ `.h5` | `src/data/dataset.py` |

### Code chạy thử (Colab)

```python
import numpy as np

hu = np.array([
    [-850, -800, -780, -820],
    [-790,  -20,   30, -760],
    [-770,   40,   60, -750],
    [-830, -700, -740, -880],
], dtype=np.float32)

def window_hu(x, lo=-1000.0, hi=400.0):
    x = np.clip(x, lo, hi)
    return (x - lo) / (hi - lo)

img = window_hu(hu)
print(np.round(img, 3))

gt = np.zeros((4, 4), dtype=np.uint8)
gt[1:3, 1:3] = 1

prob = np.array([
    [0.02, 0.05, 0.04, 0.01],
    [0.10, 0.92, 0.81, 0.30],
    [0.08, 0.88, 0.45, 0.12],
    [0.01, 0.06, 0.03, 0.02],
])
pred = (prob >= 0.5).astype(np.uint8)

inter = (pred * gt).sum()
dice = 2 * inter / (pred.sum() + gt.sum())
print(pred)
print(round(float(dice), 3))
```

Đọc từng dòng:

- `import numpy as np`: nạp thư viện NumPy, đặt tên ngắn là `np`.
- `np.array([...], dtype=np.float32)`: tạo bảng số từ danh sách lồng nhau; `float32` là số thực 32 bit, kiểu mà mạng dùng.
- `def window_hu(...)`: định nghĩa một hàm; `lo=-1000.0` là giá trị mặc định nếu không truyền vào; `return` trả kết quả ra.
- `np.clip(x, lo, hi)`: kẹp mọi phần tử vào \[lo, hi\], áp dụng cho cả bảng cùng lúc, không cần vòng lặp.
- `gt[1:3, 1:3] = 1`: chọn hàng 1–2 và cột 1–2 rồi gán bằng 1. Trong Python, `1:3` gồm 1 và 2, không gồm 3.
- `prob >= 0.5`: so sánh từng ô, ra bảng True/False; `.astype(np.uint8)` đổi thành 1/0.
- `pred * gt`: nhân từng ô; chỉ ô nào cả hai đều bằng 1 mới ra 1. `.sum()` đếm số ô đó, chính là |A ∩ B|.

### Mở rộng

Khi đọc phim, bác sĩ thường dùng "cửa sổ phổi" rộng khoảng 1500 HU quanh mức −600. Cửa sổ \[−1000, 400\] của dự án đi theo bài báo gốc. nnU-Net chuẩn hóa CT theo cách khác: kẹp theo phân vị của vùng tiền cảnh rồi trừ trung bình, chia độ lệch chuẩn.

### Bài tập

1. Chuẩn hóa các giá trị HU: −1000, −300, 100, 900.
2. Một nốt có 4 bác sĩ vẽ. Một pixel được 1 người tô thì mặt nạ đồng thuận bằng bao nhiêu? Nếu 3 người tô thì sao?
3. Vì sao phần đệm khi patch chạm mép ảnh lại dùng −1000 mà không dùng 0?
4. Trong ví dụ mục 7, nếu hạ ngưỡng từ 0,5 xuống 0,4 thì Dice bằng bao nhiêu? Nếu nâng lên 0,9 thì sao?

<details><summary>Đáp án</summary>

1. 0; 700/1400 = 0,5; 1100/1400 ≈ 0,786; 900 bị kẹp về 400 nên bằng 1.
2. 1/4 = 25% < 50% nên bằng 0. 3/4 = 75% nên bằng 1.
3. −1000 là HU của không khí, sau chuẩn hóa bằng 0, giống nền phổi tối xung quanh. Đệm bằng 0 HU (giống nước) sẽ tạo ra một dải sáng giả ở mép, mạng có thể nhầm là mô.
4. Ngưỡng 0,4: ô 0,45 thành 1, khớp đủ 4 ô, Dice = 8/8 = 1. Ngưỡng 0,9: chỉ ô 0,92 còn lại, |A| = 1, |A ∩ B| = 1, Dice = 2/5 = 0,4.

</details>

## Bài 2. Python tối thiểu để đọc code dự án

Code dự án chỉ dùng khoảng mười cấu trúc Python lặp đi lặp lại. Nắm được chúng là đọc được `train.py`, các file config và phần lớn `src/models/`.

### Mục tiêu

- Đọc hiểu biến, kiểu dữ liệu, list, tuple, dict.
- Đọc hiểu `if`, `for`, hàm, class, `import`.
- Đọc được một đoạn config và một vòng lặp huấn luyện rút gọn.

### 1. Biến và kiểu dữ liệu

Biến là một cái tên gắn với một giá trị. Dấu `=` nghĩa là "gán", không phải "bằng".

| Kiểu | Ví dụ trong ngữ cảnh dự án | Ý nghĩa |
| --- | --- | --- |
| `int` (số nguyên) | `batch_size = 16` | Số mẫu mỗi batch |
| `float` (số thực) | `lr = 1e-4` | `1e-4` là cách viết khoa học của 0,0001 |
| `str` (chuỗi) | `boundary = "hausdorff"` | Văn bản, đặt trong dấu nháy |
| `bool` (đúng/sai) | `augment = False` | Chỉ có `True` hoặc `False` |
| `None` | `resume = None` | "Không có giá trị" |

### 2. Phép toán

- `+  -  *` như toán thường. `/` luôn ra số thực: `7 / 2` bằng `3.5`.
- `//` là chia lấy phần nguyên, `%` là lấy phần dư: `7 // 2` bằng `3`, `7 % 2` bằng `1`.
- `**` là lũy thừa: `0.1 ** 2` bằng `0.01`.

Ví dụ dự án: tập train LUNA16 có 5.978 patch, batch 16. `5978 // 16 = 373` batch đủ 16 mẫu, `5978 % 16 = 10` mẫu dư tạo thêm 1 batch nhỏ. Tổng cộng 374 batch mỗi epoch, đúng con số ở sơ đồ vòng lặp huấn luyện.

### 3. List và tuple

List là một dãy có thứ tự, viết trong `[ ]`, sửa được. Tuple viết trong `( )`, không sửa được.

```python
channels = [32, 64, 128, 256]   # số kênh 4 tầng encoder
shape = (16, 1, 64, 64)          # (B, C, H, W) của một batch
```

- Chỉ số bắt đầu từ 0: `channels[0]` là `32`, `channels[3]` là `256`.
- Chỉ số âm đếm từ cuối: `channels[-1]` là `256`.
- Cắt lát: `channels[1:3]` là `[64, 128]` (lấy vị trí 1 và 2, không lấy 3).
- `len(channels)` là `4`.

### 4. Dict: kiểu dữ liệu của config

Dict là tập các cặp khóa → giá trị, viết trong `{ }`. Mọi file `configs/*.yaml` khi đọc vào Python đều thành dict lồng nhau.

Một đoạn YAML (rút gọn, tên khóa chỉ để minh họa):

```yaml
train:
  batch_size: 16
  lr: 1.0e-4
  epochs: 100
loss:
  boundary: hausdorff
  lambda: 1.0
```

Sau khi `yaml.safe_load` đọc vào, nó tương đương:

```python
cfg = {
    "train": {"batch_size": 16, "lr": 1e-4, "epochs": 100},
    "loss": {"boundary": "hausdorff", "lambda": 1.0},
}
cfg["train"]["lr"]          # 0.0001
cfg.get("aug", False)        # khóa "aug" không có nên trả về False
```

`cfg["khóa"]` báo lỗi `KeyError` nếu khóa không tồn tại. `cfg.get("khóa", mặc_định)` thì trả về giá trị mặc định.

### 5. Thụt lề và `if`

Python dùng thụt lề (4 dấu cách) để biết dòng nào thuộc khối nào. Thụt sai là sai logic hoặc báo lỗi.

```python
boundary = cfg["loss"]["boundary"]
if boundary == "sobel":
    print("dùng loss biên Sobel")
elif boundary == "hausdorff":
    print("dùng loss biên Hausdorff")
else:
    raise ValueError(f"không hỗ trợ: {boundary}")
```

- `==` là so sánh bằng, khác `=` là gán.
- `raise ValueError(...)` dừng chương trình kèm thông báo lỗi. Dự án dùng kiểu này để chặn config sai ngay từ đầu.

### 6. Vòng lặp `for` và `range`

`range(a, b)` sinh các số từ a đến b − 1. `range(1, 101)` là 1, 2, …, 100, đúng 100 epoch.

```python
for epoch in range(1, 8):
    s = min(1.0, epoch / 5)
    print(epoch, s)
```

Kết quả: `s` lần lượt là 0.2; 0.4; 0.6; 0.8; 1.0; 1.0; 1.0. Đây chính là hệ số warmup của loss biên.

Cách viết gọn một dòng, gọi là list comprehension:

```python
scales = [min(1.0, e / 5) for e in range(1, 8)]
```

### 7. Hàm

Hàm gói một việc lại để dùng nhiều lần. Đây là chữ ký thật của hàm chuẩn hóa trong `src/data/ct_utils.py`:

```python
def window_hu(x: np.ndarray, lo: float = -1000.0, hi: float = 400.0) -> np.ndarray:
    """Kẹp HU vào [lo, hi] rồi đưa tuyến tính về [0, 1]."""
    ...
```

- `def` mở đầu định nghĩa hàm, `window_hu` là tên.
- `x`, `lo`, `hi` là tham số. `lo: float = -1000.0` nghĩa là "kiểu số thực, mặc định −1000".
- `-> np.ndarray` cho biết hàm trả về một mảng NumPy.
- Phần `: float`, `-> np.ndarray` gọi là type hint: chỉ để người đọc và công cụ kiểm tra, Python không bắt buộc.
- Chuỗi trong `""" """` là docstring, mô tả hàm làm gì.
- Gọi hàm: `window_hu(hu)` dùng mặc định; `window_hu(hu, lo=-1350.0, hi=150.0)` đổi cửa sổ.

### 8. Class và object

Class là cái khuôn, object là sản phẩm đúc từ khuôn đó. Mỗi khối mạng trong dự án (`SEBlock`, `ResidualConvModule`, `ASPP`, toàn bộ mạng) đều là một class.

```python
class Scaler:
    def __init__(self, factor: float):
        self.factor = factor

    def forward(self, x: float) -> float:
        return x * self.factor

s = Scaler(0.2)
print(s.factor)        # 0.2
print(s.forward(5.0))  # 1.0
```

- `__init__` chạy một lần khi tạo object, dùng để cất các thông số.
- `self` là chính object đó. `self.factor` là thông số object nhớ lại để dùng về sau.
- `forward` là một phương thức (hàm của class).

Trong PyTorch, mọi khối mạng có cùng bộ khung:

```python
import torch.nn as nn

class KhoiMau(nn.Module):
    def __init__(self):
        super().__init__()
        ...

    def forward(self, x):
        ...
        return x
```

- `class KhoiMau(nn.Module)` là kế thừa: khối mới nhận sẵn mọi khả năng của `nn.Module`.
- `super().__init__()` gọi phần khởi tạo của lớp cha, bắt buộc phải có.
- Gọi `model(x)` sẽ tự chạy `forward(x)`. Bài 11 sẽ viết khung này đầy đủ.

### 9. `import`

```python
import numpy as np
import torch.nn as nn
from src.data.ct_utils import window_hu, crop_patch
```

- `import numpy as np`: nạp cả thư viện, gọi tắt là `np`.
- `from A import B`: chỉ lấy B ra dùng.
- `src.data.ct_utils` ứng với đường dẫn `src/data/ct_utils.py`: dấu chấm thay cho dấu `/`.

### 10. f-string và đọc lỗi

Chuỗi có chữ `f` đứng trước cho phép chèn biến trong `{ }`:

```python
epoch, lr = 31, 1e-5
print(f"epoch {epoch:3d} | lr {lr:.0e}")   # epoch  31 | lr 1e-05
```

`:3d` là số nguyên rộng 3 ký tự, `:.0e` là dạng khoa học không chữ số thập phân. Khi chương trình báo lỗi (traceback), hãy đọc dòng cuối cùng trước: dòng đó ghi loại lỗi và lý do.

### Trong dự án

| Cấu trúc | Gặp ở đâu |
| --- | --- |
| Dict lồng nhau | Config đọc từ `configs/*.yaml` |
| `if / elif / raise` | Chọn và kiểm tra cấu hình loss, `enc_attn` |
| `for epoch in range(...)` | Vòng lặp huấn luyện trong `src/train.py` |
| Hàm có type hint | `window_hu`, `crop_patch` trong `ct_utils.py` |
| Class kế thừa `nn.Module` | Mọi file trong `src/models/` và `src/losses/` |

### Code chạy thử (Colab)

```python
cfg = {
    "train": {"batch_size": 16, "lr": 1e-4, "epochs": 100},
    "data": {"n_train": 5978},
}

bs = cfg["train"]["batch_size"]
n = cfg["data"]["n_train"]
full, rest = n // bs, n % bs
n_batches = full + (1 if rest > 0 else 0)
print(f"{n} mẫu, batch {bs}: {full} batch đủ + {rest} mẫu dư = {n_batches} batch")

def warmup_scale(epoch: int, warmup: int = 5) -> float:
    return min(1.0, epoch / warmup)

def step_lr(epoch: int, base: float = 1e-4, step: int = 30, gamma: float = 0.1) -> float:
    return base * gamma ** ((epoch - 1) // step)

for epoch in [1, 2, 5, 30, 31, 61, 91, 100]:
    print(f"epoch {epoch:3d} | s = {warmup_scale(epoch):.1f} | lr = {step_lr(epoch):.0e}")
```

Kết quả mong đợi:

```
5978 mẫu, batch 16: 373 batch đủ + 10 mẫu dư = 374 batch
epoch   1 | s = 0.2 | lr = 1e-04
epoch   2 | s = 0.4 | lr = 1e-04
epoch   5 | s = 1.0 | lr = 1e-04
epoch  30 | s = 1.0 | lr = 1e-04
epoch  31 | s = 1.0 | lr = 1e-05
epoch  61 | s = 1.0 | lr = 1e-06
epoch  91 | s = 1.0 | lr = 1e-07
epoch 100 | s = 1.0 | lr = 1e-07
```

Ba điểm cần để ý:

- `full, rest = n // bs, n % bs` gán hai biến cùng lúc.
- `1 if rest > 0 else 0` là `if` viết trên một dòng: nếu có mẫu dư thì cộng 1.
- `(epoch - 1) // step` cho biết đã qua mấy mốc 30 epoch, nên lr giảm 10 lần ở epoch 31, 61, 91. Đây đúng là lịch StepLR của dự án.

### Mở rộng

Vòng lặp `for` của Python chạy chậm khi phải đi qua hàng triệu phần tử. Vì vậy dự án gần như không lặp qua từng pixel, mà để NumPy và PyTorch tính cả mảng cùng lúc. Đó là chủ đề của Bài 3.

### Bài tập

1. Tập val LUNA16 có 755 patch, batch 16. Tính `755 // 16`, `755 % 16` và tổng số batch.
2. Với `cfg` ở mục 4, viết biểu thức lấy ra giá trị `lambda`. `cfg.get("epochs", 50)` trả về gì, và vì sao?
3. `list(range(0, 100, 30))` cho ra gì? Gợi ý: tham số thứ ba là bước nhảy.
4. Đoạn code sau có hai lỗi, tìm và sửa:

```python
for epoch in range(1, 4):
if epoch = 1:
    print("bắt đầu")
```

5. Với class `Scaler` ở mục 8, `Scaler(3).forward(2)` trả về bao nhiêu? `self.factor` lúc đó bằng bao nhiêu?

<details><summary>Đáp án</summary>

1. `755 // 16 = 47`, `755 % 16 = 3`, tổng cộng 48 batch.
2. `cfg["loss"]["lambda"]`, bằng `1.0`. `cfg.get("epochs", 50)` trả về `50`, vì `epochs` nằm trong `cfg["train"]` chứ không ở tầng ngoài cùng của `cfg`.
3. `[0, 30, 60, 90]`.
4. Dòng `if` phải thụt vào 4 dấu cách để nằm trong vòng lặp, và phải dùng `==` thay vì `=`: viết lại thành `     if epoch == 1: `, dòng `print` thụt 8 dấu cách.
5. Trả về `6`; `self.factor` bằng `3`.

</details>

## Bài 2A. Lập trình hướng đối tượng (OOP) qua dự án

Mọi khối mạng, hàm loss và bộ dữ liệu trong dự án đều là class. Đọc được OOP là đọc được `src/models/`, `src/losses/` và `src/data/dataset.py`. Mọi đoạn code trong bài này đã được chạy thử, kết quả in kèm bên dưới.

### Mục tiêu

- Phân biệt class, object, thuộc tính, phương thức; hiểu `self` thực chất là gì.
- Đọc được kế thừa, `super()`, ghi đè, đa hình, hợp thành.
- Hiểu vì sao `model(x)` chạy `forward`, và vì sao `DataLoader` lấy được từng mẫu từ `Dataset`.

### 1. Vì sao cần OOP

Một khối mạng có hai thứ đi liền nhau: dữ liệu (trọng số, số kênh) và hành vi (phép tính `forward`). OOP gói hai thứ đó vào một chỗ gọi là class. Nhờ vậy bạn có thể tạo 3 khối AAF ở 3 tầng, mỗi khối giữ trọng số riêng nhưng dùng chung một cách tính.

### 2. Class, object, thuộc tính, phương thức

```python
class Patch:
    SIZE = 64

    def __init__(self, patient_id, mask):
        self.patient_id = patient_id
        self.mask = mask

    def area(self):
        return sum(sum(row) for row in self.mask)

    def is_empty(self):
        return self.area() == 0

p = Patch("LIDC-IDRI-0001", [[0, 1], [1, 1]])
q = Patch("LIDC-IDRI-0002", [[0, 0], [0, 0]])
print(p.area(), p.is_empty(), q.is_empty())   # 3 False True
```

| Thuật ngữ | Trong ví dụ | Ý nghĩa |
| --- | --- | --- |
| Class | `Patch` | Cái khuôn mô tả một patch có gì và làm được gì |
| Object (instance) | `p`, `q` | Từng patch cụ thể đúc từ khuôn |
| Thuộc tính (attribute) | `p.patient_id`, `p.mask` | Dữ liệu riêng của từng object |
| Phương thức (method) | `area`, `is_empty` | Hàm gắn với object, dùng dữ liệu của chính nó |
| Hàm khởi tạo | `__init__` | Chạy một lần khi viết `Patch(...)` |

### 3. `self` thực chất là gì

Khi bạn viết `p.area()`, Python thực hiện `Patch.area(p)`: object `p` được truyền vào làm tham số đầu tiên, và tham số đó tên là `self`.

```python
print(Patch.area(p))   # 3, giống hệt p.area()
```

Vì vậy mọi phương thức đều có `self` đứng đầu, và bên trong phải viết `self.mask` chứ không phải `mask`.

### 4. Thuộc tính của class và thuộc tính của object

`SIZE = 64` khai báo ngay trong class nên mọi object dùng chung. Gán `p.SIZE = 32` chỉ tạo thuộc tính riêng cho `p`, không đổi class.

```python
print(Patch.SIZE, p.SIZE, q.SIZE)   # 64 64 64
p.SIZE = 32
print(Patch.SIZE, p.SIZE, q.SIZE)   # 64 32 64
```

Dự án dùng kiểu hằng dùng chung này ở cấp file, ví dụ `HU_FLOOR = -1000.0` trong `ct_utils.py` hay `AAF_MODES = ("pa", "ca", "static", "adaptive")` trong `aaf.py`.

### 5. Quy ước dấu gạch dưới

Tên bắt đầu bằng `_` nghĩa là "dùng nội bộ, bên ngoài đừng gọi". Python không cấm, đây chỉ là quy ước. Trong dự án có `_check_window` (`ct_utils.py`), `_EPS` (`hausdorff_edt.py`), `_CONST_W` (`caaf_resunet.py`).

### 6. Kế thừa, `super()` và ghi đè

Kế thừa là tạo class mới dựa trên class cũ: class con nhận sẵn mọi thứ của class cha và chỉ viết lại phần khác.

```python
class Block:
    def __init__(self, name):
        self.name = name

    def forward(self, x):
        return x

    def __repr__(self):
        return f"{self.__class__.__name__}(name={self.name!r})"

class Scale(Block):
    def __init__(self, name, factor):
        super().__init__(name)
        self.factor = factor

    def forward(self, x):
        return x * self.factor

class AddBias(Block):
    def __init__(self, name, bias):
        super().__init__(name)
        self.bias = bias

    def forward(self, x):
        return x + self.bias
```

- `class Scale(Block)`: `Scale` kế thừa `Block`.
- `super().__init__(name)`: gọi `__init__` của class cha để nó gán `self.name`, sau đó class con gán thêm `self.factor`.
- `forward` trong `Scale` ghi đè (override) `forward` của `Block`.
- `__repr__` chỉ viết một lần ở `Block` nhưng cả hai class con đều dùng được.

Ví dụ thật trong `src/models/resunetpp.py`:

```python
class ResUNetPP(ResUNetFamily):
    def __init__(self, **kwargs):
        kwargs.pop("enc_attn", None)
        super().__init__(enc_attn="se", **kwargs)
```

Baseline ResUNet++ chính là `ResUNetFamily` với khối chú ý encoder bị khóa thành `"se"`. Đây là lý do cả 11 cấu hình dùng chung một mạng.

- `**kwargs` gom mọi tham số dạng `tên=giá_trị` thành một dict.
- `kwargs.pop("enc_attn", None)` xóa khóa `enc_attn` nếu có, để người gọi không đổi được nó.
- `**kwargs` trong lời gọi `super().__init__(...)` làm ngược lại: bung dict ra thành từng tham số.

### 7. Đa hình: cùng giao diện, khác cách làm

Đa hình (polymorphism) nghĩa là nhiều class có phương thức cùng tên, cùng cách gọi, và nơi gọi không cần biết đang cầm class nào.

```python
blocks = [Block("id"), Scale("x2", 2), AddBias("+1", 1)]
for b in blocks:
    print(b, b.forward(5))
# Block(name='id') 5
# Scale(name='x2') 10
# AddBias(name='+1') 6
```

Ví dụ thật: docstring của `SEBlock` trong `src/models/blocks.py` ghi rõ tham số `w` "bị bỏ qua — chỉ để có cùng giao diện `forward(x, w)` với `AAF`". `SEBlock` không cần `w`, nhưng vẫn nhận `w` để mạng có thể gọi khối chú ý theo cùng một cách, dù đó là `SEBlock` (ResUNet++) hay `AAF` (CAAF). Đổi `enc_attn` là đổi class, phần còn lại của mạng giữ nguyên.

`isinstance(obj, Class)` kiểm tra một object có thuộc class đó (hoặc class con của nó) không: `isinstance(Scale("x2", 2), Block)` cho `True`.

### 8. Hợp thành: object chứa object

Hợp thành (composition) là một object giữ các object khác làm thuộc tính, rồi điều phối chúng.

```python
class Pipeline:
    def __init__(self, blocks):
        self.blocks = blocks

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, i):
        return self.blocks[i]

    def __call__(self, x):
        for b in self.blocks:
            x = b.forward(x)
        return x

pipe = Pipeline([Scale("x2", 2), AddBias("+1", 1), Scale("x10", 10)])
print(len(pipe), pipe[1], pipe(3))   # 3 AddBias(name='+1') 70
```

`pipe(3)` tính (3 × 2 + 1) × 10 = 70. Đây đúng là ý tưởng của `nn.Sequential` trong PyTorch, và của cả mạng `ResUNetFamily`: nó chứa `StemBlock`, các `ResidualConvModule`, các `AAF`, `ASPP`… rồi gọi lần lượt trong `forward`.

Trong PyTorch, gán một khối con vào `self` (ví dụ `self.fc = nn.Sequential(...)`) thì PyTorch tự ghi nhận trọng số của khối con. Nhờ vậy `model.parameters()` gom được toàn bộ trọng số của mạng để đưa cho optimizer.

### 9. Phương thức đặc biệt (dunder)

Các phương thức có hai dấu gạch dưới ở hai đầu được Python tự gọi trong tình huống đặc biệt:

| Phương thức | Python gọi khi bạn viết | Trong dự án |
| --- | --- | --- |
| `__init__` | `Patch(...)` | Mọi class |
| `__repr__` | `print(obj)` | `print(model)` in ra cấu trúc mạng |
| `__len__` | `len(obj)` | `H5SegDataset.__len__`: số patch |
| `__getitem__` | `obj[i]` | `H5SegDataset.__getitem__`: trả về dict của patch thứ i |
| `__call__` | `obj(x)` | `nn.Module.__call__` chuyển sang `forward(x)` |

`DataLoader` của PyTorch chỉ cần dataset có `__len__` và `__getitem__`. Nó hỏi `len(ds)` để biết có bao nhiêu mẫu, rồi gọi `ds[i]` để lấy từng mẫu và gom thành batch. Đó là lý do `H5SegDataset(Dataset)` trong `src/data/dataset.py` chỉ cần viết đúng hai phương thức này.

### 10. `@classmethod` và `@staticmethod`

Dòng bắt đầu bằng `@` đặt ngay trên một hàm gọi là decorator: nó thay đổi cách hàm đó hoạt động.

- `@classmethod`: tham số đầu tiên là chính class (`cls`), không phải object. Thường dùng làm "hàm khởi tạo thay thế".
- `@staticmethod`: không nhận `self` hay `cls`, chỉ là hàm thường đặt trong class cho gọn. Dự án có ở `BoundaryAwareLoss` và `ResUNetFamily`.

Ví dụ thật trong `src/models/caaf_resunet.py`:

```python
class CAAFResUNet(ResUNetFamily):
    @classmethod
    def from_config(cls, cfg: dict) -> "CAAFResUNet":
        mode = cfg["aaf"]["mode"]
        if mode not in AAF_MODES:
            raise ValueError(f"aaf.mode phải thuộc {AAF_MODES}, nhận {mode!r}")
        return cls(enc_attn=mode, **family_kwargs(cfg))
```

Và hàm `build_model` trong `src/models/__init__.py` chọn class theo config:

```python
def build_model(cfg: dict) -> ResUNetFamily:
    name = cfg["model"]["name"]
    if name == "resunetpp":
        return ResUNetPP.from_config(cfg)
    if name == "caaf_resunet":
        return CAAFResUNet.from_config(cfg)
    raise ValueError(f"model.name phải thuộc {MODEL_NAMES}, nhận {name!r}")
```

Kiểu thiết kế này gọi là factory: `train.py` chỉ cần gọi `build_model(cfg)`, không cần biết cụ thể class nào được tạo.

### 11. Bức tranh tổng

| Khái niệm OOP | Chỗ thấy trong dự án |
| --- | --- |
| Kế thừa `nn.Module` | Mọi khối trong `src/models/`, mọi loss trong `src/losses/` |
| Kế thừa giữa class của dự án | `ResUNetPP(ResUNetFamily)`, `CAAFResUNet(ResUNetFamily)` |
| `super().__init__()` | Dòng đầu tiên của mọi `__init__` kế thừa `nn.Module` |
| Đa hình | `SEBlock` và `AAF` cùng giao diện `forward(x, w)` |
| Hợp thành | `ResUNetFamily` chứa các khối con; `SEBlock` chứa `nn.Sequential` |
| `__len__`, `__getitem__` | `H5SegDataset` cho `DataLoader` |
| `__call__` | `model(x)` chạy `forward(x)` |
| `@classmethod` factory | `from_config`, `build_model` |

### Code chạy thử với PyTorch (Colab)

Khối `MiniSE` dưới đây viết theo đúng cấu trúc `SEBlock` của dự án:

```python
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

class MiniSE(nn.Module):
    def __init__(self, ch: int, reduction: int = 8):
        super().__init__()
        hidden = max(1, ch // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Linear(ch, hidden), nn.ReLU(), nn.Linear(hidden, ch), nn.Sigmoid())

    def forward(self, x, w=None):
        b, c = x.shape[:2]
        s = self.fc(self.pool(x).flatten(1))
        return x * s.view(b, c, 1, 1)

se = MiniSE(32)
x = torch.randn(4, 32, 16, 16)
print(se(x).shape)                                   # torch.Size([4, 32, 16, 16])
print(sum(p.numel() for p in se.parameters()))       # 292
for name, p in se.named_parameters():
    print(name, tuple(p.shape))

class ToyPatches(Dataset):
    def __init__(self, n: int):
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict:
        img = torch.full((1, 4, 4), float(i))
        return {"image": img, "mask": (img > 2).float(), "idx": i}

ds = ToyPatches(10)
for batch in DataLoader(ds, batch_size=4):
    print(batch["image"].shape, batch["idx"].tolist())
```

Kết quả:

```
torch.Size([4, 32, 16, 16])
292
fc.0.weight (4, 32)
fc.0.bias (4,)
fc.2.weight (32, 4)
fc.2.bias (32,)
torch.Size([4, 1, 4, 4]) [0, 1, 2, 3]
torch.Size([4, 1, 4, 4]) [4, 5, 6, 7]
torch.Size([2, 1, 4, 4]) [8, 9]
```

Điều cần thấy:

- `se(x)` chạy `forward` nhờ `__call__` của `nn.Module`.
- 292 tham số = (32 × 4 + 4) + (4 × 32 + 32). PyTorch tự tìm thấy chúng vì `self.fc` được gán vào `self`. `pool` và `ReLU` không có trọng số.
- `DataLoader` tự gom 10 mẫu thành batch 4, 4, 2 chỉ nhờ `__len__` và `__getitem__`. Shape `[4, 1, 4, 4]` chính là dạng (B, C, H, W) sẽ học ở Bài 3.

### Mở rộng

Các kiểu thiết kế như factory (`build_model`) hay "cùng giao diện, thay được cho nhau" (đa hình) có tên chung là design pattern. Bạn không cần học thuộc tên chúng, chỉ cần nhận ra khi đọc code.

## Bài 2B. Thực hành Python và OOP

Bài thực hành gồm 26 bài tập, 74 phép chấm tự động, phủ mọi mục của Bài 2 và Bài 2A. Tất cả nằm trong notebook `Bai2B_ThucHanh_Python_OOP.ipynb` (gửi kèm trong chat). Đạt từ 67/74 phép chấm trở lên (khoảng 90%) là đủ vững để sang Bài 3.

### Cách làm

1. Mở Colab, chọn File → Upload notebook, tải file lên.
2. Chạy Ô 0 để nạp hàm chấm.
3. Mỗi bài: đọc đề, thay `None`, `pass` hoặc `raise NotImplementedError` bằng lời giải, chạy ô code, rồi chạy ô Chấm ngay dưới. ✅ là đạt, ❌ kèm gợi ý.
4. Làm theo thứ tự, vì một số bài dùng kết quả bài trước (4.2 dùng `cfg` của 4.1; 8.4 đến 8.6 dùng class của 8.3).
5. Cuối notebook chạy `summary()` để xem tổng điểm và các phép chấm chưa đạt.

Ba phép chấm 8.3c, 8.3d và 8.7b đạt sẵn ngay cả khi chưa làm. Đó là cố ý: chúng cho thấy class con tự nhận `__repr__`, `isinstance` và `forward` từ class cha.

### Danh sách bài

Mức: L = làm quen, V = vận dụng, D = gắn với dự án.

| Bài | Mức | Việc cần làm | Luyện |
| --- | --- | --- | --- |
| 1.1 | L | Tạo 5 biến `batch_size`, `lr`, `boundary`, `augment`, `resume` đúng kiểu | `int`, `float`, `str`, `bool`, `None` |
| 1.2 | L | Đổi chuỗi `"64"` thành số; định dạng 0,857 thành `"0.86"` | Ép kiểu, f-string |
| 2.1 | L | Tính `7 / 2`, `7 // 2`, `7 % 2`, `2 ** 10` | Phép toán |
| 2.2 | V | Hàm `n_batches(n, bs)` | `//`, `%`, hàm |
| 2.3 | D | Viết lại quy tắc `train_drop_last` của `dataset.py` | Điều kiện `and` |
| 3.1 | L | Lấy phần tử đầu, cuối, cắt lát từ `channels` | Chỉ số, cắt lát |
| 3.2 | V | Tạo lại `[32, 64, 128, 256]` bằng một dòng | List comprehension |
| 3.3 | D | Tính số phần tử của batch `(16, 1, 64, 64)`; tách tuple | Vòng lặp, unpacking |
| 4.1 | L | Lấy `lr`, `lambda`, `aug` từ config | Dict lồng nhau, `.get` |
| 4.2 | V | Thêm và sửa khóa, lấy danh sách khóa | Sửa dict |
| 4.3 | D | Hàm `deep_merge` gộp config con lên base | Đệ quy, `isinstance` |
| 5.1 | L | Hàm `tissue(hu)` phân loại theo HU | `if / elif / else` |
| 5.2 | D | `check_mode` theo `ENC_ATTN_MODES` thật | `in`, `raise ValueError` |
| 6.1 | L | Tổng 1 đến 100 | `for`, `range` |
| 6.2 | V | List lr 100 epoch theo StepLR; đếm epoch có lr = 1e-4 | Comprehension, đếm |
| 6.3 | V | Tìm cấu hình tốt nhất trong bảng giả định | `zip`, `enumerate` |
| 7.1 | L | `window_hu_scalar` cho một số | Tham số mặc định, `min`, `max` |
| 7.2 | V | Hàm `dice` cho mặt nạ dạng list | Vòng lặp lồng, trường hợp biên |
| 7.3 | D | `crop_bounds` theo ý tưởng `crop_patch` | Chỉ số cắt ô |
| 8.1 | L | Class `Patch` có `area`, `is_empty` | `__init__`, `self`, phương thức |
| 8.2 | V | `Patch2(Patch)` thêm `bbox()` | Kế thừa, mở rộng |
| 8.3 | V | `Square(Block)` ghi đè `forward` | Ghi đè, đa hình |
| 8.4 | V | `Pipeline` có `__len__`, `__getitem__`, `__call__` | Hợp thành, dunder |
| 8.5 | D | `ToyDataset` theo kiểu `H5SegDataset` | Giao diện Dataset |
| 8.6 | D | `from_config` và factory `build_block` theo kiểu `build_model` | `@classmethod`, factory |
| 8.7 | D | Tính tay số tham số `MiniSE(64)` rồi so với PyTorch | `nn.Module`, `nn.Linear` |

### Đáp án

<details><summary>Phần 1–3: biến, phép toán, list</summary>


```python
# 1.1
batch_size = 16
lr = 1e-4
boundary = "hausdorff"
augment = False
resume = None

# 1.2: "64" * 2 sẽ ra "6464" (lặp chuỗi), nên phải int(...) trước
doubled = int("64") * 2
dice_str = f"{0.857:.2f}"

# 2.1 -> 3.5 3 1 1024
a, b, c, d = 7 / 2, 7 // 2, 7 % 2, 2 ** 10

# 2.2
def n_batches(n, bs):
    return n // bs + (1 if n % bs > 0 else 0)

# 2.3
def drop_last(n, bs):
    return n > bs and n % bs == 1

# 3.1
channels = [32, 64, 128, 256]
first, last, middle, n = channels[0], channels[-1], channels[1:3], len(channels)

# 3.2
channels2 = [32 * 2 ** i for i in range(4)]

# 3.3 -> 65536
n_values = 1
for s in (16, 1, 64, 64):
    n_values *= s
B, C, H, W = (16, 1, 64, 64)
```

</details>

<details><summary>Phần 4–5: dict và if</summary>


```python
# 4.1
lr_cfg = cfg["train"]["lr"]
lam = cfg["loss"]["lambda"]
aug = cfg["train"].get("aug", False)

# 4.2
cfg["train"]["warmup_epochs"] = 5
cfg["train"]["epochs"] = 50
keys = list(cfg["train"].keys())

# 4.3: dict(base) tạo bản sao nên base gốc không bị sửa
def deep_merge(base, override):
    out = dict(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out

# 5.1: chú ý biên, -500 thuộc "mô mềm", 100 thuộc "xương"
def tissue(hu):
    if hu < -500:
        return "khí"
    elif hu < 100:
        return "mô mềm"
    else:
        return "xương"

# 5.2
def check_mode(mode):
    if mode not in ENC_ATTN_MODES:
        raise ValueError(f"enc_attn phải thuộc {ENC_ATTN_MODES}, nhận {mode!r}")
    return mode
```

</details>

<details><summary>Phần 6–7: vòng lặp và hàm</summary>


```python
# 6.1 -> 5050
total = 0
for i in range(1, 101):
    total += i

# 6.2 -> n_top = 30
lrs = [1e-4 * 0.1 ** ((e - 1) // 30) for e in range(1, 101)]
n_top = sum(1 for v in lrs if v == 1e-4)

# 6.3 -> ("static", 0.82)
best_name, best_dice = None, -1.0
for n, d in zip(names, dices):
    if d > best_dice:
        best_name, best_dice = n, d
ranked = [f"{i}. {n}" for i, n in enumerate(names, start=1)]

# 7.1
def window_hu_scalar(hu, lo=-1000.0, hi=400.0):
    x = min(max(hu, lo), hi)
    return (x - lo) / (hi - lo)

# 7.2
def dice(pred, gt):
    inter = sa = sb = 0
    for row_p, row_g in zip(pred, gt):
        for a, b in zip(row_p, row_g):
            inter += a * b
            sa += a
            sb += b
    if sa + sb == 0:
        return 1.0
    return 2 * inter / (sa + sb)

# 7.3: y1 = y0 + size (không phải cy + half) để size lẻ vẫn đúng
def crop_bounds(cy, cx, size=64):
    half = size // 2
    return (cy - half, cy - half + size, cx - half, cx - half + size)
```

</details>

<details><summary>Phần 8: OOP</summary>


```python
# 8.1
class Patch:
    def __init__(self, patient_id, mask):
        self.patient_id = patient_id
        self.mask = mask

    def area(self):
        return sum(sum(row) for row in self.mask)

    def is_empty(self):
        return self.area() == 0

# 8.2
class Patch2(Patch):
    def bbox(self):
        ys = [y for y, row in enumerate(self.mask) for v in row if v]
        xs = [x for row in self.mask for x, v in enumerate(row) if v]
        if not ys:
            return None
        return (min(ys), max(ys), min(xs), max(xs))

# 8.3 -> outs = [3, 6, 4, 9]
class Square(Block):
    def forward(self, x):
        return x ** 2

outs = [b.forward(3) for b in [Block("id"), Scale("x2", 2), AddBias("+1", 1), Square("sq")]]

# 8.4
class Pipeline:
    def __init__(self, blocks):
        self.blocks = blocks

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, i):
        return self.blocks[i]

    def __call__(self, x):
        for b in self.blocks:
            x = b.forward(x)
        return x

# 8.5
class ToyDataset:
    def __init__(self, images, masks):
        if len(images) != len(masks):
            raise ValueError("images và masks phải cùng độ dài")
        self.images = images
        self.masks = masks

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return {"image": self.images[i], "mask": self.masks[i], "idx": i}

# 8.6
class Scale2(Scale):
    @classmethod
    def from_config(cls, cfg):
        return cls(cfg["name"], cfg["factor"])

def build_block(cfg):
    kind = cfg["type"]
    if kind == "scale":
        return Scale2.from_config(cfg)
    if kind == "bias":
        return AddBias(cfg["name"], cfg["bias"])
    raise ValueError(f"type phải là 'scale' hoặc 'bias', nhận {kind!r}")

# 8.7: hidden = 64 // 8 = 8
# Linear(64, 8): 64*8 + 8 = 520; Linear(8, 64): 8*64 + 64 = 576; tổng 1096
my_count = (64 * 8 + 8) + (8 * 64 + 64)
```

</details>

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

Ma trận là bảng số m hàng × n cột. Nhân ma trận A (m × n) với B (n × p) ra C (m × p). Ô C\[i, j\] là tích vô hướng của hàng i của A với cột j của B. Số cột của A phải bằng số hàng của B.

Ví dụ tính tay, A = \[\[1, 2, 3\], \[4, 5, 6\]\] (2 × 3), B = \[\[1, 0\], \[0, 1\], \[2, 1\]\] (3 × 2):

| Ô | Hàng của A · cột của B | Kết quả |
| --- | --- | --- |
| C\[0, 0\] | \[1, 2, 3\] · \[1, 0, 2\] = 1 + 0 + 6 | 7 |
| C\[0, 1\] | \[1, 2, 3\] · \[0, 1, 1\] = 0 + 2 + 3 | 5 |
| C\[1, 0\] | \[4, 5, 6\] · \[1, 0, 2\] = 4 + 0 + 12 | 16 |
| C\[1, 1\] | \[4, 5, 6\] · \[0, 1, 1\] = 0 + 5 + 6 | 11 |

Trong NumPy, nhân ma trận viết bằng `@`: `A @ B` cho \[\[7, 5\], \[16, 11\]\]. Còn `A * B` là nhân từng phần tử, một phép khác hẳn. Chuyển vị `A.T` đổi hàng thành cột, (2 × 3) thành (3 × 2).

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

## Bài tiếp theo

Bài 3 (Mảng, vector, ma trận, tensor và shape) sẽ được thêm vào đây sau khi bạn làm xong notebook Bài 2B (đạt từ 67/74 phép chấm trở lên).
