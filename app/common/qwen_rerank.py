from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

from app.common.zh_terms import expand_zh_query


OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "qwen3:8b"


SYSTEM_PROMPT = (
    "You are a bilingual academic terminology retrieval reranker. "
    "Given a Chinese query and candidate English terms from transportation papers, "
    "rank the candidates by semantic match. Return JSON only."
)

REWRITE_SYSTEM_PROMPT = (
    "You are a bilingual transportation terminology search assistant. "
    "Rewrite a Chinese user description into concise English academic retrieval intents. "
    "Return JSON only."
)


def rewrite_query_with_qwen(
    query: str,
    model: str = DEFAULT_MODEL,
    url: str = OLLAMA_URL,
    timeout: int = 90,
) -> str:
    if not contains_cjk(query):
        return query
    payload = {
        "model": model,
        "system": REWRITE_SYSTEM_PROMPT,
        "prompt": build_rewrite_prompt(query),
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.0, "num_ctx": 4096},
        "think": False,
    }
    try:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            response = json.loads(resp.read().decode("utf-8", errors="replace")).get("response", "")
        rewritten = parse_rewrite(response)
        if rewritten:
            expanded = expand_zh_query(query)
            return "\n".join(dict.fromkeys([query, expanded, rewritten]))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError, ValueError):
        pass
    expanded = expand_zh_query(query)
    return expanded if expanded != query else query


def build_rewrite_prompt(query: str) -> str:
    return (
        f"Chinese query: {query}\n"
        "Generate 3 to 6 short English academic search phrases for transportation/CAV literature. "
        "Include likely abbreviations if relevant. Do not explain.\n"
        "Return JSON schema:\n"
        '{"rewritten_query":"phrase one; phrase two; abbreviation"}'
    )


def parse_rewrite(text: str) -> str:
    text = text.strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            return ""
        data = json.loads(match.group(0))
    value = data.get("rewritten_query", "")
    if isinstance(value, list):
        return "; ".join(str(item) for item in value if str(item).strip())
    return str(value).strip()


def rerank_with_qwen(
    query: str,
    candidates: list[dict],
    top_k: int,
    model: str = DEFAULT_MODEL,
    url: str = OLLAMA_URL,
    timeout: int = 120,
) -> list[dict]:
    if not candidates:
        return []

    prompt = build_prompt(query, candidates, top_k)
    payload = {
        "model": model,
        "system": SYSTEM_PROMPT,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.0, "num_ctx": 8192},
        "think": False,
    }
    try:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            response = json.loads(resp.read().decode("utf-8", errors="replace")).get("response", "")
        ranking = parse_ranking(response)
        return apply_ranking(candidates, ranking, top_k)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError, ValueError):
        return candidates[:top_k]


def build_prompt(query: str, candidates: list[dict], top_k: int) -> str:
    rows = []
    for item in candidates:
        rows.append(
            {
                "term_id": item.get("term_id"),
                "term_en": item.get("term_en"),
                "zh_hint": item.get("term_zh_optional"),
                "score": item.get("score"),
                "frequency": item.get("frequency"),
                "example_sentence": shorten(str(item.get("example_sentence", "")), 260),
            }
        )
    return (
        f"Chinese query: {query}\n"
        f"Return the best {top_k} candidates.\n"
        "Use candidate term_id exactly. Prefer precise academic term equivalence over frequency.\n"
        "Return JSON schema:\n"
        '{"ranking":[{"term_id":"term_0000","score":0.0,"reason":"short Chinese reason"}]}\n'
        f"Candidates:\n{json.dumps(rows, ensure_ascii=False, indent=2)}"
    )


def parse_ranking(text: str) -> list[dict]:
    text = text.strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            return []
        data = json.loads(match.group(0))
    ranking = data.get("ranking", [])
    return ranking if isinstance(ranking, list) else []


def apply_ranking(candidates: list[dict], ranking: list[dict], top_k: int) -> list[dict]:
    by_id = {str(item.get("term_id")): dict(item) for item in candidates}
    output: list[dict] = []
    seen: set[str] = set()
    for row in ranking:
        term_id = str(row.get("term_id", ""))
        if term_id not in by_id or term_id in seen:
            continue
        item = by_id[term_id]
        item["llm_score"] = row.get("score", "")
        item["llm_reason"] = row.get("reason", "")
        item["rerank_stage"] = "qwen3"
        output.append(item)
        seen.add(term_id)
        if len(output) >= top_k:
            break

    if len(output) < top_k:
        for item in candidates:
            term_id = str(item.get("term_id"))
            if term_id not in seen:
                fallback = dict(item)
                fallback.setdefault("rerank_stage", "rules")
                output.append(fallback)
                if len(output) >= top_k:
                    break

    for rank, item in enumerate(output, start=1):
        item["rank"] = rank
    return output


def shorten(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


def contains_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)
