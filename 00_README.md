# HOC_DEEP_LEARNING_CAAF

Giáo trình tự học deep learning từ cơ bản đến nâng cao, lấy dự án MV_CAAFNet (CAAF-ResUNet phân đoạn nốt phổi) làm bài mẫu.

Mỗi lần mở thư mục này để làm tiếp, Claude đọc tệp này trước tiên.

## Bản chính của giáo trình

- **Bản chính là các tệp Markdown trong `01_GIAO_TRINH/`** (từ 2026-12-14). Mọi chỉnh sửa, bài mới, ví dụ mới đều viết thẳng vào đây. Đọc trong VS Code: mở tệp rồi bấm Ctrl+Shift+V.
- `00_MucLuc.md`: cách dùng, lộ trình, liên kết tới các bài. `BaiNN_<TenNgan>.md`: bài N gồm cả các phần A, B. Đầu và cuối mỗi tệp có liên kết Mục lục / Bài trước / Bài sau. Ảnh minh họa nằm trong `01_GIAO_TRINH/hinh/`.
- Claude Doc cũ (https://claude.ai/artifact/16Cfs2dkQBgMDBfyaynTu6) chỉ còn là bản lưu, không cập nhật nữa. `tach_giao_trinh.py` và `md_cho_vscode.py` là công cụ của thời kỳ đó, giữ lại để tham khảo.
- Quy ước viết Markdown để preview VS Code hiển thị đúng:
  - Công thức: khối `$$ ... $$`. Không dùng `\[ ... \]`; dấu ngoặc vuông trong câu chữ viết thẳng `[ ]`.
  - Đáp án, lời giải ẩn: `<details><summary>Lời giải</summary>`, dòng trống, nội dung, dòng trống, `</details>`.
  - Mỗi mục lý thuyết kết thúc bằng `#### Tự tay chạy thử`: code ngắn có `print`, khối Kết quả (chạy thật), Điểm cần thấy, Tự viết kèm kết quả đúng và lời giải ẩn.
  - Mọi con số và kết quả in ra phải lấy từ code đã chạy thật (lưu code trong `03_NGUON_NOTEBOOK/b<số>/`).

## Cấu trúc thư mục

```
HOC_DEEP_LEARNING_CAAF/
├── 00_README.md               tệp này: chỉ mục, tiến độ, quy ước
├── 01_GIAO_TRINH/             BẢN CHÍNH của giáo trình: 00_MucLuc.md, BaiNN_*.md, hinh/
├── 02_THUC_HANH/              notebook của người học, mỗi phần một thư mục
│   ├── P0_NEN_TANG/           Bài 1–3
│   ├── P1_MANG_NO_RON/        Bài 4 trở đi (tạo khi có bài)
│   └── ...
├── 03_NGUON_NOTEBOOK/         code Python dựng và tự kiểm notebook (Claude dùng)
│   ├── build_common.py        bộ dựng dùng chung: ô chấm, safe(), run_check()
│   ├── fakect.py              khối CT giả lập make_fake_ct()
│   ├── md_cho_vscode.py       (cũ) sửa bản xuất từ Claude Doc cho VS Code
│   ├── tach_giao_trinh.py     (cũ) tách bản xuất Claude Doc thành từng tệp bài
│   ├── b2/                    exercises.py, build.py của Bài 2B
│   └── b3/                    ex3a.py, ex3b.py, vidu3a.py (ví dụ Tự tay chạy thử)
└── 04_CHAY_THU/               nháp: chạy thử ví dụ trong giáo trình, không chấm điểm
```

## Tiến độ

| Bài | Nội dung | Notebook | Trạng thái |
| --- | --- | --- | --- |
| 1 | Bài toán của dự án: CT, HU, patch, mặt nạ | (chưa có) | Đã học |
| 2, 2A | Python tối thiểu, OOP | | Đã học |
| 2B | Thực hành Python + OOP | `P0_NEN_TANG/Bai2B_ThucHanh_Python_OOP.ipynb` (26 bài, 74 phép chấm) | Đã làm |
| 3A | NumPy, ma trận, matplotlib | `P0_NEN_TANG/Bai3A_ThucHanh_NumPy.ipynb` (22 bài, 66 phép chấm) | Đang làm |
| 3B | Tensor PyTorch + bài xem trước huấn luyện | `P0_NEN_TANG/Bai3B_ThucHanh_Tensor.ipynb` (14 bài, 35 phép chấm) | Đang làm |
| 4 | Mở đầu Phần 1: nơ-ron và mạng nơ-ron | | Chưa soạn |

Cập nhật bảng này mỗi khi xong một bài.

## Quy ước

- Tên notebook: `Bai<số><chữ>_ThucHanh_<ChuDe>.ipynb`, không dấu, không khoảng trắng. Giáo trình nhắc notebook theo đúng tên này.
- Notebook trong `02_THUC_HANH/` là bản người học đang làm. Claude không ghi đè; nếu sửa đề, Claude tạo bản mới có hậu tố `_v2`.
- Ngưỡng qua bài: khoảng 90% phép chấm của notebook.
- Mọi con số trong bài giảng lấy từ code đã chạy thật; mọi lời giải mẫu phải đạt hết phép chấm, bản để trống phải chạy không lỗi.

## Quy trình khi Claude thêm hoặc sửa bài

1. Đọc tệp này, `01_GIAO_TRINH/00_MucLuc.md` và tệp bài liên quan để biết đang ở bài nào, bài trước đã dạy gì.
2. Bài mới: cho người học xem trước dàn ý; duyệt xong mới soạn.
3. Chạy mọi ví dụ trong `03_NGUON_NOTEBOOK/b<số>/` để lấy kết quả thật; viết `ex<số>.py`, dựng notebook bằng `build_common.verify_and_write`, kiểm tra lời giải mẫu và bản để trống.
4. Viết bài thẳng vào `01_GIAO_TRINH/BaiNN_*.md` (bài mới: tệp mới, thêm liên kết Bài trước / Bài sau ở các tệp kề nó và một dòng trong mục "Các bài" của `00_MucLuc.md`).
5. Lưu notebook vào `02_THUC_HANH/P<phần>_.../`, sửa đoạn "Bài tiếp theo" trong `00_MucLuc.md`, cập nhật bảng tiến độ ở trên.

## Môi trường

- Chạy notebook trên Colab (CPU đủ cho Phần 0), hoặc máy cục bộ có `numpy`, `torch`, `matplotlib`.
- Dựng notebook (Claude): `MPLBACKEND=Agg python3 ex3b.py` trong thư mục chứa `build_common.py`.
