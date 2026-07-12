from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

from app.common.pdf_extract import PaperText
from app.common.text_clean import clean_for_analysis, split_sentences
from app.common.zh_terms import zh_hint_for_english


TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[-/][A-Za-z0-9]+)*")

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "than", "to", "of", "in", "on", "for", "from",
    "with", "without", "by", "as", "at", "is", "are", "was", "were", "be", "been", "being", "this",
    "that", "these", "those", "it", "its", "we", "our", "their", "they", "can", "may", "using",
    "used", "use", "based", "proposed", "approach", "method", "methods", "model", "models", "paper",
    "study", "studies", "result", "results", "data", "analysis", "section", "table", "figure",
    "different", "several", "various", "given", "new", "high", "low", "large", "small", "total",
    "first", "second", "also", "however", "therefore", "respectively", "between", "within", "across",
}

GENERIC_PHRASES = {
    "case study", "numerical experiment", "simulation result", "experimental result", "proposed method",
    "this paper", "this study", "previous studies", "future research",
}

DOMAIN_HINTS = {
    "traffic", "vehicle", "vehicles", "driving", "driver", "road", "lane", "speed", "flow", "network",
    "control", "autonomous", "connected", "automated", "platoon", "trajectory", "intersection",
    "signal", "mobility", "transport", "transportation", "demand", "route", "routing", "simulation",
    "car", "cars", "cav", "av", "v2x", "v2i", "v2v", "emission", "safety", "congestion",
}


@dataclass
class TermRecord:
    term_id: str
    term_en: str
    aliases_en: str
    term_zh_optional: str
    frequency: int
    document_count: int
    tfidf_score: float
    topic_cluster: str
    example_sentence: str
    source_papers: str
    notes: str

    def to_dict(self) -> dict:
        return asdict(self)


def extract_terms(papers: list[PaperText], max_terms: int = 500) -> list[TermRecord]:
    per_doc_counts: dict[str, Counter[str]] = {}
    examples: dict[str, str] = {}
    sources: dict[str, set[str]] = defaultdict(set)

    for paper in papers:
        counter: Counter[str] = Counter()
        for paragraph in paper.paragraphs:
            cleaned = clean_for_analysis(paragraph.text)
            for sentence in split_sentences(cleaned):
                sentence_terms = candidates_from_sentence(sentence)
                counter.update(sentence_terms)
                for term in sentence_terms:
                    examples.setdefault(term, sentence)
                    sources[term].add(paper.paper_id)
        per_doc_counts[paper.paper_id] = counter

    doc_count = max(1, len(per_doc_counts))
    total_tf: Counter[str] = Counter()
    df: Counter[str] = Counter()
    for counter in per_doc_counts.values():
        total_tf.update(counter)
        for term in counter:
            df[term] += 1

    scored: list[tuple[float, str]] = []
    for term, tf in total_tf.items():
        if tf < min_frequency(term):
            continue
        idf = math.log((doc_count + 1) / (df[term] + 0.5)) + 1
        score = tf * idf * quality_bonus(term)
        scored.append((score, term))

    scored.sort(reverse=True)
    records: list[TermRecord] = []
    for idx, (score, term) in enumerate(scored[:max_terms], start=1):
        records.append(
            TermRecord(
                term_id=f"term_{idx:04d}",
                term_en=display_term(term),
                aliases_en="",
                term_zh_optional=zh_hint_for_english(term),
                frequency=int(total_tf[term]),
                document_count=int(df[term]),
                tfidf_score=round(float(score), 6),
                topic_cluster=topic_for(term),
                example_sentence=examples.get(term, ""),
                source_papers=";".join(sorted(sources[term])),
                notes="auto_extracted",
            )
        )
    return records


def candidates_from_sentence(sentence: str) -> list[str]:
    tokens = [normalize_token(t) for t in TOKEN_RE.findall(sentence)]
    tokens = [t for t in tokens if valid_token(t)]
    terms: list[str] = []
    for n in range(1, 5):
        for i in range(0, len(tokens) - n + 1):
            gram = tokens[i : i + n]
            term = " ".join(gram)
            if valid_candidate(gram, term):
                terms.append(term)
    return terms


def normalize_token(token: str) -> str:
    token = token.strip("-/").lower()
    if len(token) > 4 and token.endswith("ies"):
        token = token[:-3] + "y"
    elif len(token) > 4 and token.endswith("ses"):
        token = token[:-2]
    elif len(token) > 5 and token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]
    return token


def valid_token(token: str) -> bool:
    if len(token) < 2:
        return False
    if token in STOPWORDS:
        return False
    if token.isdigit():
        return False
    return True


def valid_candidate(gram: list[str], term: str) -> bool:
    if term in GENERIC_PHRASES:
        return False
    if gram[0] in STOPWORDS or gram[-1] in STOPWORDS:
        return False
    if len(gram) == 1:
        token = gram[0]
        return len(token) >= 4 and (token in DOMAIN_HINTS or "-" in token or token.isupper() or token in {"cav", "v2x", "v2i", "v2v"})
    if len(term) > 80:
        return False
    if all(token in STOPWORDS for token in gram):
        return False
    return any(token in DOMAIN_HINTS or "-" in token or token in {"cav", "v2x", "v2i", "v2v"} for token in gram)


def min_frequency(term: str) -> int:
    return 2 if " " in term or "-" in term else 4


def quality_bonus(term: str) -> float:
    parts = term.split()
    bonus = 1.0 + min(len(parts), 4) * 0.15
    if any(part in DOMAIN_HINTS for part in parts):
        bonus += 0.35
    if "-" in term or any(part in {"cav", "v2x", "v2i", "v2v"} for part in parts):
        bonus += 0.25
    return bonus


def display_term(term: str) -> str:
    acronyms = {"cav": "CAV", "av": "AV", "v2x": "V2X", "v2i": "V2I", "v2v": "V2V"}
    return " ".join(acronyms.get(part, part) for part in term.split())


def topic_for(term: str) -> str:
    if any(key in term for key in ("cav", "connected", "autonomous", "automated", "v2x", "v2i", "v2v")):
        return "connected_automated_vehicle"
    if any(key in term for key in ("traffic", "flow", "congestion", "signal", "intersection")):
        return "traffic_operations"
    if any(key in term for key in ("safety", "collision", "risk")):
        return "safety"
    if any(key in term for key in ("emission", "energy", "fuel")):
        return "environment_energy"
    return "general_transportation"
