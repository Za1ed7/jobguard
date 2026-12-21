from __future__ import annotations

import re


def detect_language(text: str) -> str:
    """Lightweight script heuristic, not a full language-identification model."""
    cyrillic = len(re.findall(r"[А-Яа-яЁё]", text or ""))
    latin = len(re.findall(r"[A-Za-z]", text or ""))
    if cyrillic == 0:
        return "en" if latin else "unknown"
    return "ru" if cyrillic >= latin else "mixed"
