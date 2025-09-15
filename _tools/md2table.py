import sys
import re

BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)


def is_sep_row(line: str) -> bool:
    s = line.strip().strip("|").strip()
    return bool(s and all(ch in "-:| " for ch in s) and "-" in s)


def unescape_backslashes(s: str) -> str:
    return s.replace("\\|", "|").replace("\\\\", "\\")


def split_md_row(line: str) -> list:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]

    cells, buf = [], []
    escaped, in_backtick = False, False
    for ch in s:
        if escaped:
            buf.append(ch)
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == "`":
            in_backtick = not in_backtick
            buf.append(ch)
        elif ch == "|" and not in_backtick:
            cells.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    cells.append("".join(buf))
    return cells


def normalize_cell(text: str) -> str:
    t = text.strip()
    t = BR_RE.sub("\n", t)
    t = unescape_backslashes(t)
    return t


def quote_if_needed(cell: str) -> str:
    if any(ch in cell for ch in ['\n', '\t', '"']):
        cell = cell.replace('"', '""')
        return f'"{cell}"'
    return cell


def main():
    print("请粘贴md表格，然后按Ctrl+D")
    lines = [ln.rstrip("\r\n") for ln in sys.stdin]
    out_rows = []
    for ln in lines:
        if not ln.strip():
            continue
        if is_sep_row(ln):
            continue
        if "|" in ln:
            cells = [normalize_cell(c) for c in split_md_row(ln)]
            out_rows.append(cells)

    if out_rows:
        max_cols = max(len(r) for r in out_rows)
        for r in out_rows:
            r.extend([""] * (max_cols - len(r)))
        for r in out_rows:
            sys.stdout.write("\t".join(quote_if_needed(c) for c in r) + "\n")


if __name__ == "__main__":
    main()
