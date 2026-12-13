"""Dựng notebook bài tập Bài 2B và tự kiểm tra: lời giải phải qua hết, code khởi đầu phải chạy không crash."""
import json
import sys
import contextlib
import io

import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exercises import EX  # noqa: E402

HELPER = '''# Ô 0: chạy ô này trước tiên. Nó định nghĩa hàm chấm bài.
_results = {}

def run_check(name, fn, hint=""):
    """Chạy một phép kiểm tra; không bao giờ làm notebook dừng vì lỗi."""
    try:
        ok = bool(fn())
        err = None
    except NotImplementedError:
        ok, err = False, "chưa làm (còn NotImplementedError)"
    except Exception as e:
        ok, err = False, f"{type(e).__name__}: {e}"
    _results[name] = ok
    if ok:
        print(f"✅ {name}")
    else:
        msg = f"❌ {name}"
        if err:
            msg += f"  [{err}]"
        if hint:
            msg += f"  → gợi ý: {hint}"
        print(msg)

def raises(exc_type, fn, *args, **kwargs):
    """True nếu fn(*args, **kwargs) ném đúng loại lỗi exc_type."""
    try:
        fn(*args, **kwargs)
    except exc_type:
        return True
    return False

def safe(fn):
    """Tạo đối tượng dùng cho ô chấm; trả về None nếu code của bạn còn lỗi."""
    try:
        return fn()
    except Exception:
        return None

def summary():
    n_ok = sum(_results.values())
    print(f"Đạt {n_ok}/{len(_results)} phép kiểm tra.")
    failed = [k for k, v in _results.items() if not v]
    if failed:
        print("Chưa đạt:", ", ".join(failed))
'''

LEVEL = {"L": "Làm quen", "V": "Vận dụng", "D": "Gắn với dự án"}


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.splitlines(keepends=True)}


def build(use_solution: bool):
    cells = [md(
        "# Bài 2B — Thực hành Python và OOP qua dự án CAAF-ResUNet\n\n"
        "Cách làm: chạy **Ô 0** trước. Với mỗi bài: đọc đề, sửa ô code (thay `None`, `pass` hoặc "
        "`raise NotImplementedError` bằng lời giải), chạy ô đó, rồi chạy ô **Chấm** ngay bên dưới.\n\n"
        "- ✅ là đạt, ❌ là chưa đạt kèm gợi ý.\n"
        "- Mức: **Làm quen** → **Vận dụng** → **Gắn với dự án**.\n"
        "- Các bài nối tiếp nhau trong cùng phần (ví dụ 4.2 dùng `cfg` của 4.1, 8.4 dùng class của 8.3), "
        "nên hãy chạy theo thứ tự.\n"
        "- Đáp án nằm trong giáo trình, mục Bài 2B. Cố tự làm trước khi mở.\n"
        "- Phần 8.7 cần PyTorch (Colab có sẵn).")]
    cells.append(code(HELPER))
    part = None
    for e in EX:
        if e["part"] != part:
            part = e["part"]
            cells.append(md(f"## {part}"))
        cells.append(md(f"### Bài {e['id']} · {LEVEL[e['level']]}\n\n{e['md']}"))
        cells.append(code(e["solution"] if use_solution else e["starter"]))
        cells.append(code("# Chấm\n" + e["check"]))
    cells.append(md("## Tổng kết"))
    cells.append(code("summary()"))
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                          "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def run_nb(nb):
    ns = {}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for c in nb["cells"]:
            if c["cell_type"] == "code":
                exec("".join(c["source"]), ns)
    return ns["_results"], buf.getvalue()


if __name__ == "__main__":
    sol = build(True)
    res, out = run_nb(sol)
    bad = [k for k, v in res.items() if not v]
    print(f"Lời giải: {sum(res.values())}/{len(res)} đạt; lỗi: {bad}")
    st = build(False)
    res2, out2 = run_nb(st)
    print(f"Khởi đầu: chạy hết không crash; {sum(res2.values())}/{len(res2)} đạt (mong 0 hoặc rất ít)")
    print("Đạt sẵn ở bản khởi đầu:", [k for k, v in res2.items() if v])
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "Bai2B_ThucHanh_Python_OOP.ipynb"), "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)
    print(len(EX), "bài,", len(res), "phép kiểm tra")
