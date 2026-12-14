"""Tách bản xuất Markdown của giáo trình thành từng tệp theo số bài, để đọc trong VS Code.

- 00_MucLuc.md: tiêu đề, "Cách dùng giáo trình", "Lộ trình", "Bài tiếp theo" và danh sách liên kết tới các bài.
- BaiNN_<TenNgan>.md: mọi mục "## Bài N..." cùng số N (ví dụ 2, 2A, 2B) gộp chung một tệp.
- Trước khi tách, chạy các bước của md_cho_vscode.py (công thức -> $$, đáp án -> <details>).
- Mỗi tệp bài có thanh điều hướng: Mục lục · Bài trước · Bài sau.

Cách dùng: python tach_giao_trinh.py <bản xuất.md> <thư mục ra>
Các tệp BaiNN_*.md cũ trong thư mục ra bị ghi đè; tệp của bài không còn trong bản xuất thì để nguyên.
"""
import os
import re
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from md_cho_vscode import escaped_brackets, latex_blocks, toggles  # noqa: E402

LESSON = re.compile(r"^## Bài (\d+)([A-Z]?)\. (.+)$")
OTHER_H2 = re.compile(r"^## (.+)$")

# Tên ngắn cho tên tệp; bài chưa có trong đây thì lấy 4 từ đầu của tiêu đề. Thêm dòng khi có bài mới.
TEN_NGAN = {
    1: "CT_HU_Patch_MatNa",
    2: "Python_OOP",
    3: "NumPy_Tensor",
}


def ascii_slug(text: str, max_words: int = 4) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    words = re.findall(r"[A-Za-z0-9]+", text)[:max_words]
    return "_".join(w.capitalize() for w in words)


def split_sections(text: str):
    """Trả về (phần mở đầu trước ## đầu tiên, list[(tiêu đề h2, nội dung kể cả dòng tiêu đề)])."""
    lines = text.split("\n")
    head, sections, cur, in_code = [], [], None, False
    for ln in lines:
        if ln.lstrip().startswith("```"):
            in_code = not in_code
        if not in_code and OTHER_H2.match(ln):
            cur = [ln]
            sections.append(cur)
        elif cur is None:
            head.append(ln)
        else:
            cur.append(ln)
    return "\n".join(head).strip(), [(s[0], "\n".join(s).strip()) for s in sections]


def main():
    src, out_dir = sys.argv[1], sys.argv[2]
    text = open(src, encoding="utf-8").read()
    text = latex_blocks(text)
    text = escaped_brackets(text)
    text, _ = toggles(text)
    head, sections = split_sections(text)

    groups = {}      # số bài -> list nội dung
    titles = {}      # số bài -> list (mã bài, tên)
    misc = []        # các mục không phải bài
    for h2, body in sections:
        m = LESSON.match(h2)
        if m:
            n = int(m.group(1))
            groups.setdefault(n, []).append(body)
            titles.setdefault(n, []).append((f"{m.group(1)}{m.group(2)}", m.group(3)))
        else:
            misc.append((h2, body))

    nums = sorted(groups)
    fname = {n: f"Bai{n:02d}_{TEN_NGAN.get(n) or ascii_slug(titles[n][0][1])}.md" for n in nums}
    os.makedirs(out_dir, exist_ok=True)

    for i, n in enumerate(nums):
        nav = ["[Mục lục](00_MucLuc.md)"]
        if i > 0:
            nav.append(f"[← Bài {nums[i-1]}]({fname[nums[i-1]]})")
        if i + 1 < len(nums):
            nav.append(f"[Bài {nums[i+1]} →]({fname[nums[i+1]]})")
        nav_line = " · ".join(nav)
        parts = " · ".join(f"Bài {code}" for code, _ in titles[n])
        body = "\n\n".join(groups[n])
        content = f"{nav_line}\n\n> Gồm: {parts}\n\n{body}\n\n---\n\n{nav_line}\n"
        open(os.path.join(out_dir, fname[n]), "w", encoding="utf-8").write(content)

    toc = ["## Các bài", ""]
    for n in nums:
        subs = "; ".join(f"{code}. {t}" for code, t in titles[n])
        toc.append(f"- [Bài {n}]({fname[n]}): {subs}")
    misc_before = [b for h, b in misc if not h.startswith("## Bài tiếp theo")]
    misc_after = [b for h, b in misc if h.startswith("## Bài tiếp theo")]
    index = "\n\n".join([head] + misc_before + ["\n".join(toc)] + misc_after) + "\n"
    open(os.path.join(out_dir, "00_MucLuc.md"), "w", encoding="utf-8").write(index)

    print("00_MucLuc.md")
    for n in nums:
        print(fname[n], "<-", ", ".join(c for c, _ in titles[n]))


if __name__ == "__main__":
    main()
