# 04_CHAY_THU — nơi chạy thử ví dụ

Chỗ này để chép ví dụ trong giáo trình ra chạy và sửa thử. Khác với `02_THUC_HANH` (bài có ô chấm), ở đây không chấm gì, làm hỏng cũng không sao.

- `NhapChayThu.ipynb`: notebook nháp. Ô **Chuẩn bị** tạo sẵn khối CT giả lập (`vol`, `mask`) và 7 patch (`X_np`, `Y_np`, bản tensor `x`, `y`) giống trong Bài 3A/3B.
- Muốn tách riêng theo bài thì nhân bản notebook này và đặt tên như `Nhap_Bai3B.ipynb`.
- Tệp `.py` nhỏ cũng được: tạo `thu_permute.py`, chạy bằng nút ▶ của VS Code.

## Cài một lần để chạy ngay trong VS Code

1. Cài Python 3.11 hoặc 3.12 từ python.org (tick "Add python.exe to PATH").
2. Trong VS Code cài hai extension: **Python** và **Jupyter** (đều của Microsoft).
3. Mở terminal của VS Code ngay trong thư mục `HOC_DEEP_LEARNING_CAAF` và chạy:

   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r 04_CHAY_THU\requirements.txt
   ```

   Trên Windows, `pip install torch` mặc định cài bản chạy CPU, đủ cho Phần 0–1 của giáo trình.
4. Mở `NhapChayThu.ipynb`, góc phải trên bấm **Select Kernel** → chọn `.venv`. Chạy ô Chuẩn bị (Shift+Enter): nếu in ra `mask 455 voxel` là xong.

Nếu chưa muốn cài: tải `NhapChayThu.ipynb` lên Colab, chạy y như vậy (Colab có sẵn numpy, torch, matplotlib).

Khi tới các bài huấn luyện mô hình thật (từ Phần 3), chạy trên Colab hoặc Kaggle vì cần GPU.
