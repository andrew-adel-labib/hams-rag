"""Small shared helpers."""


def first_line(text: str) -> str:
    for line in (text or "").splitlines():
        if line.strip():
            return line
    return ""
