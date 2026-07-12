from __future__ import annotations

import re


def clean_for_analysis(text: str) -> str:
    text = text.replace("\u00ad", "")
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\bdoi:\s*\S+", " ", text, flags=re.I)
    text = re.sub(r"\[[0-9,\-\s]+\]", " ", text)
    text = re.sub(r"\([A-Z][a-z]+ et al\.,?\s*\d{4}\)", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
    return [s.strip() for s in sentences if 40 <= len(s.strip()) <= 500]

