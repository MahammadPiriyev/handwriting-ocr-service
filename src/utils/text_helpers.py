import re
from typing import List, Tuple

def _score_text(t: str) -> Tuple[int, int]:
    t = (t or "").strip()
    lines = [x for x in t.splitlines() if x.strip()]
    return (len(t), len(lines))

def pre_normalize_ocr(text: str) -> str:
    t = (text or "").strip()
    t = (
        t.replace("\u2010", "-")
         .replace("\u2011", "-")
         .replace("\u2012", "-")
         .replace("\u2013", "–")
         .replace("\u2014", "–")
    )
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)

    fixes = [
        (r"\bCOz\b", "CO2"),
        (r"\bSIO2\b", "SiO2"),
        (r"\bC02\b", "CO2"),
        (r"\bSİO2\b", "SiO2"),
    ]
    for p, rpl in fixes:
        t = re.sub(p, rpl, t)
    return t

def chunk_text(text: str, max_chars: int = 9000) -> List[str]:
    if max_chars < 1:
        raise ValueError("max_chars must be positive")

    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    parts, buf, buf_len = [], [], 0
    for para in text.split("\n\n"):
        p = para.strip()
        if not p:
            continue
        if buf and buf_len + 2 + len(p) > max_chars:
            parts.append("\n\n".join(buf))
            buf, buf_len = [], 0

        start = 0
        while len(p) - start > max_chars:
            end = start + max_chars
            boundary = max(p.rfind(" ", start, end), p.rfind("\n", start, end))
            if boundary > start:
                end = boundary + 1
            parts.append(p[start:end].strip())
            start = end

        remainder = p[start:].strip()
        if remainder:
            buf_len += len(remainder) + (2 if buf else 0)
            buf.append(remainder)
    if buf:
        parts.append("\n\n".join(buf))
    return [part for part in parts if part]
