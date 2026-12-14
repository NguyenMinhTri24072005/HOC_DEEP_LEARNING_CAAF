[Mục lục](00_MucLuc.md) · [Bài 2 →](Bai02_Python_OOP.md)

> Gồm: Bài 1

## Bài 1. Bài toán của dự án: ảnh CT, HU, patch và mặt nạ

Dự án làm phân đoạn nhị phân: với mỗi pixel của một ô ảnh CT 64×64, mạng trả lời "pixel này có thuộc nốt phổi không". Bài này giải thích dữ liệu đầu vào và đầu ra trông như thế nào, trước khi học mạng.

### Mục tiêu

- Hiểu ảnh CT là một lưới số, và HU là gì.
- Tự tính được phép chuẩn hóa HU về khoảng &#91;0, 1&#93;.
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

### 3. Cửa sổ HU và chuẩn hóa về &#91;0, 1&#93;

Mạng học ổn định hơn khi đầu vào là số nhỏ, cùng thang. Dự án kẹp HU vào cửa sổ &#91;−1000, 400&#93; rồi đưa tuyến tính về &#91;0, 1&#93;:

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

Mạng xuất ra một bảng xác suất p ∈ &#91;0, 1&#93; cho từng pixel. Đặt ngưỡng 0,5: pixel có p ≥ 0,5 thành 1, còn lại thành 0. Kết quả là mặt nạ dự đoán, đem so với mặt nạ của bác sĩ.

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
| Chuẩn hóa &#91;−1000, 400&#93; → &#91;0, 1&#93; | `window_hu(x, lo=-1000.0, hi=400.0)` trong `ct_utils.py` |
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
- `np.clip(x, lo, hi)`: kẹp mọi phần tử vào &#91;lo, hi&#93;, áp dụng cho cả bảng cùng lúc, không cần vòng lặp.
- `gt[1:3, 1:3] = 1`: chọn hàng 1–2 và cột 1–2 rồi gán bằng 1. Trong Python, `1:3` gồm 1 và 2, không gồm 3.
- `prob >= 0.5`: so sánh từng ô, ra bảng True/False; `.astype(np.uint8)` đổi thành 1/0.
- `pred * gt`: nhân từng ô; chỉ ô nào cả hai đều bằng 1 mới ra 1. `.sum()` đếm số ô đó, chính là |A ∩ B|.

### Mở rộng

Khi đọc phim, bác sĩ thường dùng "cửa sổ phổi" rộng khoảng 1500 HU quanh mức −600. Cửa sổ &#91;−1000, 400&#93; của dự án đi theo bài báo gốc. nnU-Net chuẩn hóa CT theo cách khác: kẹp theo phân vị của vùng tiền cảnh rồi trừ trung bình, chia độ lệch chuẩn.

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

---

[Mục lục](00_MucLuc.md) · [Bài 2 →](Bai02_Python_OOP.md)
