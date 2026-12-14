[Mục lục](00_MucLuc.md) · [← Bài 1](Bai01_CT_HU_Patch_MatNa.md) · [Bài 3 →](Bai03_NumPy_Tensor.md)

> Gồm: Bài 2 · Bài 2A · Bài 2B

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

---

[Mục lục](00_MucLuc.md) · [← Bài 1](Bai01_CT_HU_Patch_MatNa.md) · [Bài 3 →](Bai03_NumPy_Tensor.md)
