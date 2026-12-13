"""Định nghĩa bài tập Bài 2B: đề, code khởi đầu, lời giải, ô chấm.

Mỗi bài: id, part, level (L = làm quen, V = vận dụng, D = gắn dự án), md, starter, solution, check.
`check` là code gọi run_check(...) — chạy được cả khi học viên chưa làm (báo ❌ thay vì crash).
"""

EX = []


def add(id, part, level, md, starter, solution, check):
    EX.append(dict(id=id, part=part, level=level, md=md.strip(), starter=starter.strip(),
                   solution=solution.strip(), check=check.strip()))


# ---------- Phần 1: Biến và kiểu ----------
add("1.1", "1. Biến và kiểu dữ liệu", "L",
    """Tạo 5 biến đúng kiểu: `batch_size` = 16 (số nguyên), `lr` = 0,0001 (số thực, viết dạng khoa học),
`boundary` = chuỗi "hausdorff", `augment` = sai, `resume` = không có giá trị.""",
    """batch_size = None  # TODO
lr = None          # TODO
boundary = None    # TODO
augment = None     # TODO
resume = 0         # TODO: sửa lại cho đúng""",
    """batch_size = 16
lr = 1e-4
boundary = "hausdorff"
augment = False
resume = None""",
    """run_check("1.1a batch_size là int 16", lambda: type(batch_size) is int and batch_size == 16, "16 không có dấu chấm")
run_check("1.1b lr là float 1e-4", lambda: type(lr) is float and abs(lr - 1e-4) < 1e-12, "viết 1e-4")
run_check("1.1c boundary là chuỗi", lambda: boundary == "hausdorff", "đặt trong dấu nháy")
run_check("1.1d augment là False", lambda: augment is False, "False viết hoa chữ F")
run_check("1.1e resume là None", lambda: resume is None, "None khác 0")""")

add("1.2", "1. Biến và kiểu dữ liệu", "L",
    """Đọc từ file ra, kích thước patch thường là chuỗi `"64"`. Đổi nó thành số nguyên rồi nhân 2, lưu vào `doubled`.
Rồi đổi số thực `0.857` thành chuỗi có đúng 2 chữ số thập phân `"0.86"`, lưu vào `dice_str`.""",
    """size_text = "64"
doubled = None   # TODO
dice_str = None  # TODO: dùng f-string với :.2f""",
    """size_text = "64"
doubled = int(size_text) * 2
dice_str = f"{0.857:.2f}\"""",
    """run_check("1.2a doubled == 128", lambda: doubled == 128, "int(size_text) * 2; \\"64\\" * 2 cho ra \\"6464\\"")
run_check("1.2b dice_str == '0.86'", lambda: dice_str == "0.86", "f\\"{0.857:.2f}\\"")""")

# ---------- Phần 2: Phép toán ----------
add("2.1", "2. Phép toán", "L",
    """Tính và gán: `a = 7 / 2`, `b = 7 // 2`, `c = 7 % 2`, `d = 2 ** 10`. Đoán kết quả trước khi chạy.""",
    """a = None  # TODO
b = None  # TODO
c = None  # TODO
d = None  # TODO
print(a, b, c, d)""",
    """a = 7 / 2
b = 7 // 2
c = 7 % 2
d = 2 ** 10
print(a, b, c, d)""",
    """run_check("2.1 a, b, c, d", lambda: (a, b, c, d) == (3.5, 3, 1, 1024), "/ ra số thực, // chia nguyên, % lấy dư, ** lũy thừa")""")

add("2.2", "2. Phép toán", "V",
    """Viết hàm `n_batches(n, bs)` trả về số batch mỗi epoch khi **giữ** cả batch cuối thiếu mẫu.
Ví dụ `n_batches(5978, 16)` phải bằng 374.""",
    """def n_batches(n, bs):
    raise NotImplementedError("TODO")""",
    """def n_batches(n, bs):
    return n // bs + (1 if n % bs > 0 else 0)""",
    """run_check("2.2a 5978/16 -> 374", lambda: n_batches(5978, 16) == 374, "373 batch đủ + 1 batch dư")
run_check("2.2b 755/16 -> 48", lambda: n_batches(755, 16) == 48)
run_check("2.2c 1200/16 -> 75 (chia hết)", lambda: n_batches(1200, 16) == 75, "chia hết thì không cộng thêm")
run_check("2.2d 5/16 -> 1", lambda: n_batches(5, 16) == 1)""")

add("2.3", "2. Phép toán", "D",
    """Quy tắc thật trong `src/data/dataset.py` (hàm `train_drop_last`): chỉ **bỏ** batch cuối khi
`n > batch_size` **và** batch cuối có đúng 1 mẫu, vì batch 1 mẫu làm `BatchNorm2d` lỗi.
Viết lại hàm `drop_last(n, bs)` trả về `True`/`False`.""",
    """def drop_last(n, bs):
    raise NotImplementedError("TODO")""",
    """def drop_last(n, bs):
    return n > bs and n % bs == 1""",
    """run_check("2.3a 5978/16 -> False (dư 10)", lambda: drop_last(5978, 16) is False)
run_check("2.3b 17/16 -> True (dư 1)", lambda: drop_last(17, 16) is True, "17 % 16 == 1")
run_check("2.3c 1/16 -> False (n không lớn hơn bs)", lambda: drop_last(1, 16) is False, "cần cả n > bs")
run_check("2.3d 33/16 -> True", lambda: drop_last(33, 16) is True)""")

# ---------- Phần 3: List và tuple ----------
add("3.1", "3. List và tuple", "L",
    """Với `channels = [32, 64, 128, 256]`, lấy ra: `first` (phần tử đầu), `last` (phần tử cuối, dùng chỉ số âm),
`middle` (list hai phần tử giữa, dùng cắt lát), `n` (số phần tử).""",
    """channels = [32, 64, 128, 256]
first = None   # TODO
last = None    # TODO
middle = None  # TODO
n = None       # TODO""",
    """channels = [32, 64, 128, 256]
first = channels[0]
last = channels[-1]
middle = channels[1:3]
n = len(channels)""",
    """run_check("3.1a first == 32", lambda: first == 32, "chỉ số bắt đầu từ 0")
run_check("3.1b last == 256", lambda: last == 256, "channels[-1]")
run_check("3.1c middle == [64, 128]", lambda: middle == [64, 128], "channels[1:3] không lấy vị trí 3")
run_check("3.1d n == 4", lambda: n == 4)""")

add("3.2", "3. List và tuple", "V",
    """Số kênh encoder gấp đôi sau mỗi tầng: 32 · 2^i với i = 0, 1, 2, 3.
Tạo lại list `channels2` bằng **một dòng** list comprehension.""",
    """channels2 = None  # TODO: [... for i in range(4)]""",
    """channels2 = [32 * 2 ** i for i in range(4)]""",
    """run_check("3.2 channels2 == [32, 64, 128, 256]", lambda: channels2 == [32, 64, 128, 256], "[32 * 2 ** i for i in range(4)]")""")

add("3.3", "3. List và tuple", "D",
    """Một batch có shape `(16, 1, 64, 64)` theo thứ tự (B, C, H, W). Tính `n_values` = tổng số giá trị trong batch
bằng vòng lặp `for` qua tuple (không dùng thư viện). Rồi tách tuple thành 4 biến `B, C, H, W` trong một dòng.""",
    """shape = (16, 1, 64, 64)
n_values = None  # TODO: vòng lặp nhân dồn
B = C = H = W = None  # TODO: B, C, H, W = shape""",
    """shape = (16, 1, 64, 64)
n_values = 1
for s in shape:
    n_values *= s
B, C, H, W = shape""",
    """run_check("3.3a n_values == 65536", lambda: n_values == 65536, "khởi tạo 1 rồi nhân dồn: n_values *= s")
run_check("3.3b B, C, H, W", lambda: (B, C, H, W) == (16, 1, 64, 64), "B, C, H, W = shape")""")

# ---------- Phần 4: Dict ----------
add("4.1", "4. Dict", "L",
    """Từ `cfg`, lấy `lr` và `lam` (giá trị của khóa `"lambda"`). Rồi dùng `.get` để lấy `aug` với mặc định `False`
(khóa `"aug"` không có trong `cfg["train"]`).""",
    """cfg = {
    "train": {"batch_size": 16, "lr": 1e-4, "epochs": 100},
    "loss": {"boundary": "hausdorff", "lambda": 1.0},
}
lr_cfg = None  # TODO
lam = None     # TODO
aug = None     # TODO""",
    """cfg = {
    "train": {"batch_size": 16, "lr": 1e-4, "epochs": 100},
    "loss": {"boundary": "hausdorff", "lambda": 1.0},
}
lr_cfg = cfg["train"]["lr"]
lam = cfg["loss"]["lambda"]
aug = cfg["train"].get("aug", False)""",
    """run_check("4.1a lr_cfg == 1e-4", lambda: lr_cfg == 1e-4, "cfg[\\"train\\"][\\"lr\\"]")
run_check("4.1b lam == 1.0", lambda: lam == 1.0)
run_check("4.1c aug is False", lambda: aug is False, "cfg[\\"train\\"].get(\\"aug\\", False)")""")

add("4.2", "4. Dict", "V",
    """Thêm khóa `"warmup_epochs": 5` vào `cfg["train"]`, đổi `epochs` thành 50, rồi tạo list `keys` gồm các khóa của
`cfg["train"]` (dùng `list(...keys())`).""",
    """# dùng lại cfg ở bài 4.1
# TODO: thêm warmup_epochs, đổi epochs
keys = None  # TODO""",
    """cfg["train"]["warmup_epochs"] = 5
cfg["train"]["epochs"] = 50
keys = list(cfg["train"].keys())""",
    """run_check("4.2a warmup_epochs == 5", lambda: cfg["train"]["warmup_epochs"] == 5)
run_check("4.2b epochs == 50", lambda: cfg["train"]["epochs"] == 50)
run_check("4.2c keys", lambda: keys == ["batch_size", "lr", "epochs", "warmup_epochs"], "dict giữ thứ tự thêm vào")""")

add("4.3", "4. Dict", "D",
    """Config con của dự án chỉ ghi phần khác so với `base.yaml`, rồi được **gộp đè** lên base.
Viết hàm đệ quy `deep_merge(base, override)` trả về dict mới: khóa nào ở cả hai mà đều là dict thì gộp tiếp vào trong,
còn lại lấy giá trị của `override`. Không sửa `base` gốc.""",
    """def deep_merge(base, override):
    raise NotImplementedError("TODO")""",
    """def deep_merge(base, override):
    out = dict(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out""",
    """_base = {"train": {"lr": 1e-4, "epochs": 100}, "loss": {"boundary": "dice", "lambda": 1.0}}
_child = {"loss": {"boundary": "hausdorff"}, "seed": 1}
run_check("4.3a gộp đè đúng", lambda: deep_merge(_base, _child) == {"train": {"lr": 1e-4, "epochs": 100}, "loss": {"boundary": "hausdorff", "lambda": 1.0}, "seed": 1}, "lambda phải còn giữ lại")
run_check("4.3b không sửa base", lambda: (deep_merge(_base, _child), _base["loss"]["boundary"])[1] == "dice", "out = dict(base) rồi gộp vào out")""")

# ---------- Phần 5: if ----------
add("5.1", "5. Thụt lề và if", "L",
    """Viết hàm `tissue(hu)` trả về: `"khí"` nếu hu < −500; `"mô mềm"` nếu −500 ≤ hu < 100; `"xương"` nếu hu ≥ 100.""",
    """def tissue(hu):
    raise NotImplementedError("TODO")""",
    """def tissue(hu):
    if hu < -500:
        return "khí"
    elif hu < 100:
        return "mô mềm"
    else:
        return "xương\"""",
    """run_check("5.1 phân loại HU", lambda: [tissue(h) for h in (-1000, -500, 40, 99, 100, 1200)] == ["khí", "mô mềm", "mô mềm", "mô mềm", "xương", "xương"], "chú ý dấu < và <= ở biên -500 và 100")""")

add("5.2", "5. Thụt lề và if", "D",
    """Hằng thật trong `caaf_resunet.py`: `ENC_ATTN_MODES = ("se", "pa", "ca", "static", "adaptive")`.
Viết `check_mode(mode)`: nếu `mode` không thuộc tuple thì `raise ValueError(...)`, ngược lại trả về chính `mode`.""",
    """ENC_ATTN_MODES = ("se", "pa", "ca", "static", "adaptive")

def check_mode(mode):
    raise NotImplementedError("TODO")""",
    """ENC_ATTN_MODES = ("se", "pa", "ca", "static", "adaptive")

def check_mode(mode):
    if mode not in ENC_ATTN_MODES:
        raise ValueError(f"enc_attn phải thuộc {ENC_ATTN_MODES}, nhận {mode!r}")
    return mode""",
    """run_check("5.2a mode hợp lệ", lambda: check_mode("adaptive") == "adaptive")
run_check("5.2b mode sai phải ValueError", lambda: raises(ValueError, check_mode, "mamba"), "dùng: if mode not in ENC_ATTN_MODES: raise ValueError(...)")""")

# ---------- Phần 6: for ----------
add("6.1", "6. Vòng lặp for", "L",
    """Dùng `for` và `range` tính `total` = 1 + 2 + … + 100.""",
    """total = 0
# TODO: vòng lặp""",
    """total = 0
for i in range(1, 101):
    total += i""",
    """run_check("6.1 total == 5050", lambda: total == 5050, "range(1, 101) mới gồm 100")""")

add("6.2", "6. Vòng lặp for", "V",
    """Tạo list `lrs` gồm learning rate của 100 epoch theo StepLR (1e-4, giảm 10 lần mỗi 30 epoch, epoch đếm từ 1).
Rồi đếm `n_top` = số epoch có lr đúng bằng 1e-4.""",
    """lrs = None   # TODO: 100 phần tử
n_top = None # TODO""",
    """lrs = [1e-4 * 0.1 ** ((e - 1) // 30) for e in range(1, 101)]
n_top = sum(1 for v in lrs if v == 1e-4)""",
    """run_check("6.2a len(lrs) == 100", lambda: len(lrs) == 100)
run_check("6.2b lrs[29] (epoch 30) == 1e-4", lambda: abs(lrs[29] - 1e-4) < 1e-12, "epoch 30 vẫn là 1e-4; chỉ số list = epoch - 1")
run_check("6.2c lrs[30] (epoch 31) ≈ 1e-5", lambda: abs(lrs[30] - 1e-5) < 1e-12)
run_check("6.2d n_top == 30", lambda: n_top == 30)""")

add("6.3", "6. Vòng lặp for", "V",
    """Bảng kết quả **giả định** (không phải số thật của dự án). Dùng `zip` duyệt song song hai list, tìm `best_name` và
`best_dice` lớn nhất. Rồi dùng `enumerate` tạo list `ranked` dạng `"1. tên"` theo đúng thứ tự gốc.""",
    """names = ["se", "pa", "ca", "static", "adaptive"]
dices = [0.80, 0.81, 0.79, 0.82, 0.815]
best_name, best_dice = None, -1.0
# TODO: for n, d in zip(names, dices): ...
ranked = None  # TODO: [f"{i}. {n}" for i, n in enumerate(names, start=1)]""",
    """names = ["se", "pa", "ca", "static", "adaptive"]
dices = [0.80, 0.81, 0.79, 0.82, 0.815]
best_name, best_dice = None, -1.0
for n, d in zip(names, dices):
    if d > best_dice:
        best_name, best_dice = n, d
ranked = [f"{i}. {n}" for i, n in enumerate(names, start=1)]""",
    """run_check("6.3a best == static 0.82", lambda: (best_name, best_dice) == ("static", 0.82))
run_check("6.3b ranked", lambda: ranked == ["1. se", "2. pa", "3. ca", "4. static", "5. adaptive"], "enumerate(names, start=1)")""")

# ---------- Phần 7: Hàm ----------
add("7.1", "7. Hàm", "L",
    """Viết `window_hu_scalar(hu, lo=-1000.0, hi=400.0)` cho **một số**: kẹp vào [lo, hi] (dùng `min`, `max`)
rồi đưa về [0, 1].""",
    """def window_hu_scalar(hu, lo=-1000.0, hi=400.0):
    raise NotImplementedError("TODO")""",
    """def window_hu_scalar(hu, lo=-1000.0, hi=400.0):
    x = min(max(hu, lo), hi)
    return (x - lo) / (hi - lo)""",
    """run_check("7.1a các giá trị chuẩn", lambda: all(abs(window_hu_scalar(h) - v) < 1e-9 for h, v in [(-1000, 0.0), (-300, 0.5), (400, 1.0), (1500, 1.0), (-3024, 0.0)]), "kẹp trước rồi mới chuẩn hóa")
run_check("7.1b đổi cửa sổ", lambda: abs(window_hu_scalar(0, lo=-1350, hi=150) - 0.9) < 1e-9, "(0 + 1350) / 1500 = 0.9")""")

add("7.2", "7. Hàm", "V",
    """Viết `dice(pred, gt)` cho hai mặt nạ dạng list các list 0/1 cùng kích thước.
Quy ước cho bài này: nếu cả hai đều rỗng thì trả về 1.0.""",
    """def dice(pred, gt):
    raise NotImplementedError("TODO")""",
    """def dice(pred, gt):
    inter = sa = sb = 0
    for row_p, row_g in zip(pred, gt):
        for a, b in zip(row_p, row_g):
            inter += a * b
            sa += a
            sb += b
    if sa + sb == 0:
        return 1.0
    return 2 * inter / (sa + sb)""",
    """_gt = [[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]]
_pr = [[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]]
run_check("7.2a ví dụ Bài 1: 6/7", lambda: abs(dice(_pr, _gt) - 6 / 7) < 1e-9)
run_check("7.2b trùng khớp -> 1", lambda: dice(_gt, _gt) == 1.0)
run_check("7.2c dự đoán rỗng -> 0", lambda: dice([[0] * 4] * 4, _gt) == 0.0)
run_check("7.2d cả hai rỗng -> 1", lambda: dice([[0] * 4] * 4, [[0] * 4] * 4) == 1.0, "xử lý trường hợp mẫu số bằng 0")""")

add("7.3", "7. Hàm", "D",
    """`crop_patch` của dự án cắt ô `size × size` quanh tâm `(cy, cx)`. Viết `crop_bounds(cy, cx, size=64)` trả về tuple
`(y0, y1, x0, x1)` sao cho lát cắt `img[y0:y1, x0:x1]` có đúng `size × size` ô và tâm nằm ở vị trí `size // 2`.""",
    """def crop_bounds(cy, cx, size=64):
    raise NotImplementedError("TODO")""",
    """def crop_bounds(cy, cx, size=64):
    half = size // 2
    return (cy - half, cy - half + size, cx - half, cx - half + size)""",
    """run_check("7.3a size 64", lambda: crop_bounds(100, 200) == (68, 132, 168, 232), "y0 = cy - 32, y1 = y0 + 64")
run_check("7.3b size 4", lambda: crop_bounds(10, 10, size=4) == (8, 12, 8, 12))
run_check("7.3c độ rộng đúng size", lambda: (lambda b: (b[1] - b[0], b[3] - b[2]))(crop_bounds(5, 7, size=9)) == (9, 9), "dùng y1 = y0 + size thay vì cy + half để size lẻ vẫn đúng")""")

# ---------- Phần 8: OOP ----------
add("8.1", "8. OOP: class và object", "L",
    """Viết class `Patch` có `__init__(self, patient_id, mask)`, phương thức `area()` (số ô bằng 1) và `is_empty()`.""",
    """class Patch:
    pass  # TODO""",
    """class Patch:
    def __init__(self, patient_id, mask):
        self.patient_id = patient_id
        self.mask = mask

    def area(self):
        return sum(sum(row) for row in self.mask)

    def is_empty(self):
        return self.area() == 0""",
    """run_check("8.1a area", lambda: Patch("A", [[0, 1], [1, 1]]).area() == 3, "nhớ self.mask")
run_check("8.1b is_empty", lambda: Patch("B", [[0, 0], [0, 0]]).is_empty() is True)
run_check("8.1c lưu patient_id", lambda: Patch("LIDC-IDRI-0001", [[1]]).patient_id == "LIDC-IDRI-0001")""")

add("8.2", "8. OOP: class và object", "V",
    """Thêm vào class `Patch` (viết lại cả class, kế thừa từ `Patch` cũ cũng được) phương thức `bbox()` trả về
`(ymin, ymax, xmin, xmax)` của các ô bằng 1, hoặc `None` nếu rỗng. Đặt tên class mới là `Patch2`.""",
    """class Patch2(Patch):
    def bbox(self):
        raise NotImplementedError("TODO")""",
    """class Patch2(Patch):
    def bbox(self):
        ys = [y for y, row in enumerate(self.mask) for v in row if v]
        xs = [x for row in self.mask for x, v in enumerate(row) if v]
        if not ys:
            return None
        return (min(ys), max(ys), min(xs), max(xs))""",
    """run_check("8.2a bbox", lambda: Patch2("A", [[0, 0, 0], [0, 1, 1], [0, 1, 0]]).bbox() == (1, 2, 1, 2))
run_check("8.2b rỗng -> None", lambda: Patch2("B", [[0, 0], [0, 0]]).bbox() is None)
run_check("8.2c vẫn có area() từ lớp cha", lambda: Patch2("C", [[1, 1]]).area() == 2, "class Patch2(Patch) kế thừa area")""")

add("8.3", "8. OOP: kế thừa và đa hình", "V",
    """Cho sẵn `Block`, `Scale`, `AddBias` như Bài 2A. Viết thêm `Square(Block)` có `forward` trả về `x ** 2`.
Rồi tạo list `outs` = kết quả `forward(3)` của lần lượt `[Block("id"), Scale("x2", 2), AddBias("+1", 1), Square("sq")]`.""",
    """class Block:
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

class Square(Block):
    pass  # TODO: ghi đè forward

outs = None  # TODO""",
    """class Block:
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

class Square(Block):
    def forward(self, x):
        return x ** 2

outs = [b.forward(3) for b in [Block("id"), Scale("x2", 2), AddBias("+1", 1), Square("sq")]]""",
    """run_check("8.3a Square(3) == 9", lambda: Square("sq").forward(3) == 9)
run_check("8.3b outs", lambda: outs == [3, 6, 4, 9])
run_check("8.3c repr kế thừa", lambda: repr(Square("sq")) == "Square(name='sq')", "không cần viết lại __repr__")
run_check("8.3d isinstance", lambda: isinstance(Square("sq"), Block))""")

add("8.4", "8. OOP: hợp thành và dunder", "V",
    """Viết class `Pipeline` nhận list các block, có `__len__`, `__getitem__` và `__call__(x)` cho `x` đi qua lần lượt từng block.""",
    """class Pipeline:
    pass  # TODO""",
    """class Pipeline:
    def __init__(self, blocks):
        self.blocks = blocks

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, i):
        return self.blocks[i]

    def __call__(self, x):
        for b in self.blocks:
            x = b.forward(x)
        return x""",
    """_pipe = safe(lambda: Pipeline([Scale("x2", 2), AddBias("+1", 1), Square("sq")]))
run_check("8.4a len", lambda: len(_pipe) == 3, "__len__")
run_check("8.4b getitem", lambda: _pipe[1].name == "+1", "__getitem__")
run_check("8.4c call: (3*2+1)**2 = 49", lambda: _pipe(3) == 49, "__call__ cho x đi qua từng block")""")

add("8.5", "8. OOP: hợp thành và dunder", "D",
    """Viết class `ToyDataset` theo kiểu `H5SegDataset`: `__init__(self, images, masks)` nhận hai list cùng độ dài;
`__len__` trả số mẫu; `__getitem__(i)` trả dict `{"image": ..., "mask": ..., "idx": i}`.
Nếu độ dài hai list khác nhau thì `raise ValueError` ngay trong `__init__`.""",
    """class ToyDataset:
    pass  # TODO""",
    """class ToyDataset:
    def __init__(self, images, masks):
        if len(images) != len(masks):
            raise ValueError("images và masks phải cùng độ dài")
        self.images = images
        self.masks = masks

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return {"image": self.images[i], "mask": self.masks[i], "idx": i}""",
    """_ds = safe(lambda: ToyDataset(["a", "b", "c"], [0, 1, 1]))
run_check("8.5a len", lambda: len(_ds) == 3)
run_check("8.5b item", lambda: _ds[2] == {"image": "c", "mask": 1, "idx": 2})
run_check("8.5c lệch độ dài -> ValueError", lambda: raises(ValueError, ToyDataset, ["a"], [0, 1]))
run_check("8.5d duyệt được bằng vòng lặp", lambda: [d["idx"] for d in (_ds[i] for i in range(len(_ds)))] == [0, 1, 2])""")

add("8.6", "8. OOP: classmethod và factory", "D",
    """Theo mẫu `from_config` và `build_model` của dự án: thêm `@classmethod from_config(cls, cfg)` vào `Scale2` (kế thừa
`Scale`) đọc `cfg["name"]`, `cfg["factor"]`. Rồi viết `build_block(cfg)`: `cfg["type"] == "scale"` → `Scale2.from_config(cfg)`,
`"bias"` → `AddBias(cfg["name"], cfg["bias"])`, khác → `raise ValueError`.""",
    """class Scale2(Scale):
    pass  # TODO: @classmethod from_config

def build_block(cfg):
    raise NotImplementedError("TODO")""",
    """class Scale2(Scale):
    @classmethod
    def from_config(cls, cfg):
        return cls(cfg["name"], cfg["factor"])

def build_block(cfg):
    kind = cfg["type"]
    if kind == "scale":
        return Scale2.from_config(cfg)
    if kind == "bias":
        return AddBias(cfg["name"], cfg["bias"])
    raise ValueError(f"type phải là 'scale' hoặc 'bias', nhận {kind!r}")""",
    """run_check("8.6a from_config", lambda: Scale2.from_config({"name": "x5", "factor": 5}).forward(2) == 10)
run_check("8.6b from_config trả đúng class", lambda: type(Scale2.from_config({"name": "x5", "factor": 5})) is Scale2, "return cls(...)")
run_check("8.6c factory scale", lambda: build_block({"type": "scale", "name": "s", "factor": 3}).forward(2) == 6)
run_check("8.6d factory bias", lambda: build_block({"type": "bias", "name": "b", "bias": 1}).forward(2) == 3)
run_check("8.6e type lạ -> ValueError", lambda: raises(ValueError, build_block, {"type": "ssm", "name": "x"}))""")

add("8.7", "8. OOP: nn.Module (PyTorch)", "D",
    """Tính tay số tham số của `MiniSE(ch=64, reduction=8)` (cùng cấu trúc `SEBlock`): hidden = 64 // 8.
Hai lớp `nn.Linear(64, hidden)` và `nn.Linear(hidden, 64)`, mỗi lớp có trọng số và bias. Gán kết quả tính tay vào `my_count`;
ô chấm sẽ đếm thật bằng PyTorch để so.""",
    """import torch
from torch import nn

class MiniSE(nn.Module):
    def __init__(self, ch, reduction=8):
        super().__init__()
        hidden = max(1, ch // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Linear(ch, hidden), nn.ReLU(), nn.Linear(hidden, ch), nn.Sigmoid())

    def forward(self, x, w=None):
        b, c = x.shape[:2]
        s = self.fc(self.pool(x).flatten(1))
        return x * s.view(b, c, 1, 1)

my_count = None  # TODO: tính tay""",
    """import torch
from torch import nn

class MiniSE(nn.Module):
    def __init__(self, ch, reduction=8):
        super().__init__()
        hidden = max(1, ch // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Linear(ch, hidden), nn.ReLU(), nn.Linear(hidden, ch), nn.Sigmoid())

    def forward(self, x, w=None):
        b, c = x.shape[:2]
        s = self.fc(self.pool(x).flatten(1))
        return x * s.view(b, c, 1, 1)

my_count = (64 * 8 + 8) + (8 * 64 + 64)""",
    """_true = sum(p.numel() for p in MiniSE(64).parameters())
print("PyTorch đếm được:", _true)
run_check("8.7a tính tay khớp PyTorch", lambda: my_count == _true, "Linear(a, b) có a*b trọng số + b bias")
run_check("8.7b forward giữ nguyên shape", lambda: tuple(MiniSE(64)(torch.randn(2, 64, 8, 8)).shape) == (2, 64, 8, 8))""")
