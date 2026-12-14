"""Ví dụ nhỏ cho từng mục 1–10 của Bài 3A. Mỗi khối chạy độc lập; in ra kết quả để đưa vào giáo trình."""
import contextlib
import io
import numpy as np

BLOCKS = {}

BLOCKS["1"] = '''import numpy as np

hu = [-1000, -500, 40, 400]          # list Python
print([h + 1000 for h in hu])        # list: phải viết vòng lặp
a = np.array(hu)                     # mảng NumPy
print(a + 1000)                      # mảng: cộng cả mảng một lần
print((a + 1000) / 1400)
print([1, 2] * 2)                    # list * 2 là lặp lại list
print(np.array([1, 2]) * 2)          # mảng * 2 là nhân từng số'''

BLOCKS["1t"] = '''x = np.array([-1200, -1000, 300, 600])
print((np.clip(x, -1000, 400) + 1000) / 1400)'''

BLOCKS["2"] = '''a = np.array([[1, 2, 3],
              [4, 5, 6]])
print(a.shape, a.ndim, a.size, a.dtype)

z = np.zeros((2, 3), dtype=np.float32)
print(z)
print(z.dtype, z.nbytes)             # 6 số x 4 byte

r = np.arange(6).reshape(2, 3)
print(r)

m = np.array([0, 1, 1]).astype(np.uint8)
print(m, m.dtype, m.nbytes)          # 3 số x 1 byte
print(np.array([1.7, -0.2]).astype(np.int32))   # astype sang số nguyên: bỏ phần thập phân'''

BLOCKS["2t"] = '''p = np.full((3, 4), -1000.0, dtype=np.float32)
print(p.shape, p.dtype, p.nbytes)'''

BLOCKS["3"] = '''v = np.arange(24).reshape(2, 3, 4)  # 2 "lát", mỗi lát 3 hàng x 4 cột
print(v)
print(v[1])                  # nguyên lát 1
print(v[1, 2, 3])            # một phần tử: lát 1, hàng 2, cột 3
print(v[:, 0, 0])            # dọc trục lát tại (0, 0)
print(v[0, 1:3, 1:3])        # cắt ô 2 x 2: hàng 1-2, cột 1-2 (số sau dấu : không lấy)
print(v[0, -1])              # chỉ số âm: hàng cuối của lát 0'''

BLOCKS["3t"] = '''print(v[1, :, 2])
print(v[0, 1:, 2:])'''

BLOCKS["4"] = '''x = np.array([-900, 30, 50, -850, 45])   # HU của 5 pixel
g = np.array([0, 1, 1, 0, 0])            # nhãn thật: pixel 1 và 2 là nốt

pred = x > -400              # so sánh: ra mảng bool
print(pred)
print(x[pred])               # chỉ lấy phần tử có True
print(pred.sum())            # True đếm là 1
print(x[g == 1].mean())      # HU trung bình trong nốt
inter = (pred & (g == 1)).sum()
print(inter, (~pred).sum())  # & là "và", ~ là phủ định
print(2 * inter / (pred.sum() + g.sum()))   # Dice'''

BLOCKS["4t"] = '''print(((x > -100) & (x < 100)).sum())'''

BLOCKS["5"] = '''a = np.array([[1, 2, 3],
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
print(zs, ys, xs)'''

BLOCKS["5t"] = '''print(a.mean(axis=0))'''

BLOCKS["6"] = '''r = np.arange(6)
print(r.reshape(2, 3))
print(r.reshape(3, -1).shape)        # -1: để NumPy tự tính chiều còn lại

a = np.array([[1, 2, 3], [4, 5, 6]])
print(a.reshape(3, 2))               # đọc lần lượt rồi xếp lại
print(a.T)                           # đổi hàng thành cột: cùng shape (3, 2), khác thứ tự!

x = np.array([1, 2, 3])
print(x.shape, x[np.newaxis].shape, x[:, np.newaxis].shape)

p = np.zeros((2, 2))
print(np.stack([p, p, p]).shape)        # tạo trục mới ở đầu
print(np.concatenate([p, p, p]).shape)  # nối theo trục có sẵn'''

BLOCKS["6t"] = '''ps = [np.full((2, 2), i) for i in range(4)]
batch = np.stack(ps)[:, np.newaxis]
print(batch.shape)'''

BLOCKS["7"] = '''a = np.array([[1, 2, 3],
              [4, 5, 6]])            # (2, 3)
print(a + 100)                       # số được kéo giãn ra mọi ô
print(a * np.array([1, 0, -1]))      # (3,) kéo giãn theo hàng
print(a - a.mean(axis=0))            # trừ trung bình từng cột

try:
    a + np.array([1, 2])             # (2, 3) với (2,): 3 và 2 không khớp
except ValueError as e:
    print("Lỗi:", e)
print(a + np.array([[10], [20]]))    # (2, 1): kéo giãn theo cột'''

BLOCKS["7t"] = '''x = np.ones((2, 3, 2, 2))             # (B, C, H, W)
s = np.array([[1, 2, 3], [0, 0, 1]])  # (B, C): trọng số từng kênh
y = x * s[:, :, None, None]           # (2, 3, 1, 1) kéo giãn ra (2, 3, 2, 2)
print(y.sum(axis=(2, 3)))'''

BLOCKS["8"] = '''u = np.array([1, 2, 3])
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
print(X @ W.T + b)'''

BLOCKS["8t"] = '''print(np.array([[1, 2], [3, 4]]) @ np.array([[0, 1], [1, 0]]))'''

BLOCKS["9"] = '''a = np.arange(6)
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
print(np.shares_memory(a, a[1:4]), np.shares_memory(a, a + 1))'''

BLOCKS["9t"] = '''a = np.arange(6)
p = a[:2]
p *= 10
print(a)'''

BLOCKS["10"] = '''import matplotlib.pyplot as plt

img = np.arange(16).reshape(4, 4)
plt.imshow(img, cmap="gray")         # số nhỏ -> tối, số lớn -> sáng
plt.colorbar()                       # thanh thang màu bên cạnh
plt.title("Mảng 4 x 4")
plt.show()

m = np.zeros((4, 4)); m[1:3, 1:3] = 1
plt.imshow(img, cmap="gray")
plt.contour(m, levels=[0.5], colors="red")   # viền của vùng bằng 1
plt.show()'''

BLOCKS["10t"] = '''epochs = range(1, 6)
train = [0.9, 0.6, 0.45, 0.38, 0.35]
val = [0.95, 0.7, 0.55, 0.52, 0.53]
plt.plot(epochs, train, label="train")
plt.plot(epochs, val, label="val")
plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend()
plt.show()'''

if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    ns = {}
    for k in ["1", "1t", "2", "2t", "3", "3t", "4", "4t", "5", "5t", "6", "6t", "7", "7t", "8", "8t", "9", "9t", "10", "10t"]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(BLOCKS[k], ns)
        print(f"===== {k}\n{buf.getvalue()}")
    import matplotlib.pyplot as plt
    print("figs ok")
