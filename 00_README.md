# HOC_DEEP_LEARNING_CAAF

Giáo trình tự học deep learning từ cơ bản đến nâng cao, lấy dự án MV_CAAFNet (CAAF-ResUNet phân đoạn nốt phổi) làm bài mẫu.

Mỗi lần mở thư mục này để làm tiếp, Claude đọc tệp này trước tiên.

## Bản chính của giáo trình

- **Bản chính (sửa ở đây):** Claude Doc "Học Deep Learning qua dự án CAAF-ResUNet"
  https://claude.ai/artifact/16Cfs2dkQBgMDBfyaynTu6
- `01_GIAO_TRINH/GiaoTrinh_DeepLearning_CAAF.md` là **bản đọc** trong VS Code (mở rồi bấm Ctrl+Shift+V để xem preview) và để Claude đối chiếu. Không sửa tay tệp này: mọi chỉnh sửa làm trên bản chính, rồi Claude xuất lại để ghi đè.
- Khi xuất lại, Claude chạy `03_NGUON_NOTEBOOK/md_cho_vscode.py` trên bản xuất: công thức thành `$$...$$` để preview hiển thị được, mục đáp án thành `<details>` để vẫn ẩn như trong bản chính.

## Cấu trúc thư mục

```
HOC_DEEP_LEARNING_CAAF/
├── 00_README.md               tệp này: chỉ mục, tiến độ, quy ước
├── 01_GIAO_TRINH/             bản chụp giáo trình (.md), có thể thêm bản .pdf để đọc
├── 02_THUC_HANH/              notebook của người học, mỗi phần một thư mục
│   ├── P0_NEN_TANG/           Bài 1–3
│   ├── P1_MANG_NO_RON/        Bài 4 trở đi (tạo khi có bài)
│   └── ...
├── 03_NGUON_NOTEBOOK/         code Python dựng và tự kiểm notebook (Claude dùng)
│   ├── build_common.py        bộ dựng dùng chung: ô chấm, safe(), run_check()
│   ├── fakect.py              khối CT giả lập make_fake_ct()
│   ├── md_cho_vscode.py       chuyển bản xuất giáo trình sang dạng đọc tốt trong VS Code
│   ├── b2/                    exercises.py, build.py của Bài 2B
│   └── b3/                    ex3a.py, ex3b.py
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

## Quy trình khi Claude thêm một bài mới

1. Đọc tệp này và bản chụp giáo trình để biết đang ở bài nào, bài trước đã dạy gì.
2. Hỏi người học xem trước dàn ý bài mới; duyệt xong mới soạn.
3. Viết `03_NGUON_NOTEBOOK/b<số>/ex<số>.py`, dựng notebook bằng `build_common.verify_and_write`, kiểm tra lời giải mẫu và bản để trống.
4. Đưa bài giảng vào bản chính (Claude Doc) dưới dạng đề xuất để người học duyệt.
5. Lưu notebook vào `02_THUC_HANH/P<phần>_.../`. Sau khi người học duyệt bài, xuất lại giáo trình dạng Markdown, chạy `md_cho_vscode.py`, ghi đè bản đọc, cập nhật bảng tiến độ ở trên.

## Môi trường

- Chạy notebook trên Colab (CPU đủ cho Phần 0), hoặc máy cục bộ có `numpy`, `torch`, `matplotlib`.
- Dựng notebook (Claude): `MPLBACKEND=Agg python3 ex3b.py` trong thư mục chứa `build_common.py`.
