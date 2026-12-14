"""Chuyển bản xuất Markdown của Claude Doc sang dạng đọc tốt trong VS Code preview.

- Khối ```latex ... ``` -> $$ ... $$ (VS Code preview hiển thị công thức bằng KaTeX).
- \\[ \\] ngoài code -> &#91; &#93;, để preview không nhầm thành công thức.
- Mục thu gọn bị xuất thành gạch đầu dòng ("- Đáp án ...", hoặc mục có khối code thụt lề ngay dưới)
  -> <details><summary>...</summary> ... </details>, để đáp án được ẩn như trong giáo trình.

Cách dùng: python md_cho_vscode.py <tệp vào.md> [tệp ra.md]   (bỏ tệp ra = ghi đè tệp vào)
"""
import re
import sys


def latex_blocks(text: str) -> str:
    return re.sub(r"```latex\n(.*?)\n```", lambda m: "$$\n" + m.group(1).strip() + "\n$$", text, flags=re.S)


def escaped_brackets(text: str) -> str:
    """Bản xuất viết dấu ngoặc vuông thành \\[ \\]; VS Code preview lại hiểu \\[ ... \\] là công thức
    và báo lỗi KaTeX. Đổi thành mã HTML &#91; &#93; (hiện ra vẫn là [ ]), bỏ qua khối code và `code`."""
    out, in_code = [], False
    for ln in text.split("\n"):
        if ln.lstrip().startswith("```") or ln.strip() == "$$":
            in_code = not in_code
            out.append(ln)
            continue
        if in_code:
            out.append(ln)
            continue
        parts = ln.split("`")
        for k in range(0, len(parts), 2):  # chỉ phần nằm ngoài `...`
            parts[k] = parts[k].replace("\\[", "&#91;").replace("\\]", "&#93;")
        out.append("`".join(parts))
    return "\n".join(out)


def toggles(text: str) -> tuple[str, int]:
    lines = text.split("\n")
    out, i, n = [], 0, 0
    head = re.compile(r"^[-*] (\S.*)$")
    while i < len(lines):
        m = head.match(lines[i])
        if not m:
            out.append(lines[i]); i += 1
            continue
        body, j = [], i + 1
        while j < len(lines) and (lines[j].startswith("  ") or lines[j].strip() == ""):
            body.append(lines[j][2:] if lines[j].startswith("  ") else "")
            j += 1
        while body and body[-1] == "":
            body.pop()
        first = next((b for b in body if b.strip()), "")
        is_toggle = m.group(1).startswith("Đáp án") or first.startswith("```")
        if not body or not is_toggle:  # gạch đầu dòng bình thường
            out.append(lines[i]); i += 1
            continue
        out += [f"<details><summary>{m.group(1)}</summary>", ""] + body + ["", "</details>", ""]
        n += 1
        i = j
    return "\n".join(out), n


def main():
    src = sys.argv[1]
    dst = sys.argv[2] if len(sys.argv) > 2 else src
    text = open(src, encoding="utf-8").read()
    n_latex = text.count("```latex")
    text = latex_blocks(text)
    text = escaped_brackets(text)
    text, n_tog = toggles(text)
    open(dst, "w", encoding="utf-8").write(text)
    print(f"Đã đổi {n_latex} khối công thức và {n_tog} mục đáp án thu gọn -> {dst}")


if __name__ == "__main__":
    main()
