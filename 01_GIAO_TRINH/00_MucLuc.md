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
| 0. Nền tảng | 3 | 3A: NumPy (mảng, shape, ma trận) · 3B: Tensor PyTorch | `src/data/dataset.py` |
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

## Các bài

- [Bài 1](Bai01_CT_HU_Patch_MatNa.md): 1. Bài toán của dự án: ảnh CT, HU, patch và mặt nạ
- [Bài 2](Bai02_Python_OOP.md): 2. Python tối thiểu để đọc code dự án; 2A. Lập trình hướng đối tượng (OOP) qua dự án; 2B. Thực hành Python và OOP
- [Bài 3](Bai03_NumPy_Tensor.md): 3A. NumPy, ma trận và matplotlib; 3B. Tensor PyTorch

## Bài tiếp theo

Bài 4 (mở đầu Phần 1: nơ-ron và mạng nơ-ron) sẽ được thêm vào đây sau khi bạn làm xong hai notebook Bai3A_ThucHanh_NumPy.ipynb và Bai3B_ThucHanh_Tensor.ipynb (đạt khoảng 90% phép chấm mỗi notebook trở lên).
