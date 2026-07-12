from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Literal

import numpy as np

from app.common.term_extract import TermRecord
from app.common.qwen_rerank import rerank_with_qwen, rewrite_query_with_qwen
from app.common.zh_terms import expand_zh_query


INDEX_DIM = 1024
Backend = Literal["auto", "faiss", "hash"]


def build_index(index_dir: Path, terms: list[TermRecord], backend: Backend = "auto", model_path: str | Path | None = None) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    chosen_backend = choose_backend(backend, model_path)
    if chosen_backend == "faiss":
        matrix = semantic_embeddings(terms, model_path)
        write_faiss(index_dir / "faiss.index", matrix)
    else:
        matrix = np.vstack([hash_embed(index_text(term)) for term in terms]).astype("float32") if terms else np.zeros((0, INDEX_DIM), dtype="float32")
    np.save(index_dir / "embeddings.npy", matrix)
    metadata = [term.to_dict() for term in terms]
    with (index_dir / "terms_meta.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    with (index_dir / "index_info.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "backend": chosen_backend,
                "dim": int(matrix.shape[1]) if matrix.ndim == 2 and matrix.shape[0] else INDEX_DIM,
                "model_path": str(model_path) if model_path else "",
            },
            f,
            ensure_ascii=False,
            indent=2,
        )


def search(
    index_dir: Path,
    query: str,
    top_k: int = 5,
    llm_rerank: bool = False,
    llm_rewrite: bool = False,
) -> list[dict]:
    return TermSearcher(index_dir).search(query, top_k, llm_rerank=llm_rerank, llm_rewrite=llm_rewrite)


class TermSearcher:
    def __init__(self, index_dir: str | Path):
        self.index_dir = Path(index_dir)
        self.info = read_index_info(self.index_dir)
        with (self.index_dir / "terms_meta.json").open("r", encoding="utf-8") as f:
            self.metadata = json.load(f)
        self.matrix = None
        self.faiss_index = None
        self.model = None
        if self.info.get("backend") == "faiss":
            import faiss
            from sentence_transformers import SentenceTransformer

            self.faiss_index = faiss.read_index(str(self.index_dir / "faiss.index"))
            model_path = self.info.get("model_path") or None
            resolved = resolve_model_path(model_path)
            if not resolved:
                raise RuntimeError("Missing embedding model path.")
            self.model = SentenceTransformer(str(resolved), local_files_only=resolved.exists(), device="cpu")
        else:
            self.matrix = np.load(self.index_dir / "embeddings.npy")

    def search(
        self,
        query: str,
        top_k: int = 5,
        llm_rerank: bool = False,
        llm_rewrite: bool = False,
        llm_model: str = "qwen3:8b",
        ollama_url: str = "http://localhost:11434/api/generate",
    ) -> list[dict]:
        metadata = self.metadata
        if not metadata:
            return []
        retrieval_query = rewrite_query_with_qwen(query, model=llm_model, url=ollama_url) if llm_rewrite else query
        if self.info.get("backend") == "faiss":
            expanded = expand_zh_query(retrieval_query)
            query_vec = np.asarray(
                self.model.encode([expanded], normalize_embeddings=True, batch_size=1, show_progress_bar=False),
                dtype="float32",
            )
            retrieve_k = min(len(metadata), max(top_k * 40, 100))
            scores, indices = self.faiss_index.search(query_vec, retrieve_k)
            scores, order = scores[0], indices[0]
        else:
            if self.matrix.size == 0:
                return []
            query_vec = hash_embed(expand_zh_query(retrieval_query)).astype("float32")
            all_scores = self.matrix @ query_vec
            retrieve_k = min(len(metadata), max(top_k * 40, 100))
            order = np.argsort(-all_scores)[:retrieve_k]
            scores = all_scores[order]
        candidate_k = min(len(metadata), max(top_k * 10, 40)) if llm_rerank else top_k
        candidates = rank_candidates(retrieval_query, metadata, order, scores, candidate_k)
        if retrieval_query != query:
            for item in candidates:
                item["rewritten_query"] = retrieval_query
        if llm_rerank:
            return rerank_with_qwen(query, candidates, top_k, model=llm_model, url=ollama_url)
        return candidates


def rank_candidates(query: str, metadata: list[dict], order: np.ndarray, scores: np.ndarray, top_k: int) -> list[dict]:
    candidates: list[dict] = []
    seen_ids: set[str] = set()
    for rank, idx in enumerate(order, start=1):
        if int(idx) < 0:
            continue
        item = dict(metadata[int(idx)])
        seen_ids.add(str(item.get("term_id")))
        score = float(scores[rank - 1])
        item["raw_score"] = round(score, 6)
        item["score"] = round(score + rerank_boost(query, item), 6)
        candidates.append(item)
    inject_exact_mapping_candidates(query, metadata, candidates, seen_ids)
    candidates.sort(key=lambda item: (item["score"], int(item.get("frequency", 0))), reverse=True)
    for rank, item in enumerate(candidates[:top_k], start=1):
        item["rank"] = rank
    return candidates[:top_k]


def inject_exact_mapping_candidates(query: str, metadata: list[dict], candidates: list[dict], seen_ids: set[str]) -> None:
    expanded = expand_zh_query(query).lower()
    for item in metadata:
        term_id = str(item.get("term_id"))
        term = str(item.get("term_en", "")).lower()
        if not term or term_id in seen_ids:
            continue
        if term in expanded:
            injected = dict(item)
            injected["raw_score"] = 1.0
            injected["score"] = round(1.0 + rerank_boost(query, injected) + 0.25, 6)
            injected["injected"] = "exact_mapping"
            candidates.append(injected)
            seen_ids.add(term_id)


def choose_backend(backend: Backend, model_path: str | Path | None) -> str:
    if backend == "hash":
        return "hash"
    try:
        import faiss  # noqa: F401
        from sentence_transformers import SentenceTransformer  # noqa: F401

        resolved = resolve_model_path(model_path)
        if resolved and resolved.exists():
            return "faiss"
    except Exception:
        if backend == "faiss":
            raise
    if backend == "faiss":
        raise RuntimeError("FAISS backend requested, but sentence-transformers/faiss/model path is unavailable.")
    return "hash"


def semantic_embeddings(terms: list[TermRecord], model_path: str | Path | None) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    resolved = resolve_model_path(model_path)
    if not resolved:
        raise RuntimeError("Missing embedding model path.")
    model = SentenceTransformer(str(resolved), local_files_only=resolved.exists(), device="cpu")
    texts = [index_text(term) for term in terms]
    if not texts:
        return np.zeros((0, INDEX_DIM), dtype="float32")
    embeddings = model.encode(texts, normalize_embeddings=True, batch_size=8, show_progress_bar=True)
    return np.asarray(embeddings, dtype="float32")


def encode_query(query: str, model_path: str | Path | None) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    resolved = resolve_model_path(model_path)
    if not resolved:
        raise RuntimeError("Missing embedding model path.")
    model = SentenceTransformer(str(resolved), local_files_only=resolved.exists(), device="cpu")
    expanded = expand_zh_query(query)
    embedding = model.encode([expanded], normalize_embeddings=True, batch_size=1, show_progress_bar=False)
    return np.asarray(embedding, dtype="float32")


def write_faiss(path: Path, matrix: np.ndarray) -> None:
    import faiss

    dim = matrix.shape[1] if matrix.ndim == 2 and matrix.shape[0] else INDEX_DIM
    index = faiss.IndexFlatIP(dim)
    if matrix.size:
        index.add(matrix)
    faiss.write_index(index, str(path))


def search_faiss(path: Path, query_vec: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    import faiss

    index = faiss.read_index(str(path))
    scores, indices = index.search(query_vec, top_k)
    return scores[0], indices[0]


def read_index_info(index_dir: Path) -> dict:
    info_path = index_dir / "index_info.json"
    if not info_path.exists():
        return {"backend": "hash"}
    with info_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_model_path(model_path: str | Path | None) -> Path | None:
    if model_path:
        return Path(model_path).resolve()
    direct = Path("models/embedding/bge-m3").resolve()
    if direct.exists():
        return direct
    snapshots = sorted(Path("models/embedding/models--BAAI--bge-m3/snapshots").glob("*"))
    return snapshots[-1].resolve() if snapshots else None


def rerank_boost(query: str, item: dict) -> float:
    expanded = expand_zh_query(query).lower()
    term = str(item.get("term_en", "")).lower()
    boost = 0.0
    if term and term in expanded:
        boost += 0.35
    expanded_words = normalized_words(expanded)
    term_words = normalized_words(term)
    if term_words:
        overlap = len(expanded_words & term_words) / len(term_words)
        boost += min(0.25, overlap * 0.18)
    if str(item.get("term_zh_optional", "")) and str(item.get("term_zh_optional", "")) in query:
        boost += 0.2
    if len(term_words) >= 2:
        boost += 0.03
    return boost


def normalized_words(text: str) -> set[str]:
    words = set(re.findall(r"[a-z0-9]+", text.lower()))
    normalized = set(words)
    for word in words:
        if word.endswith("ing") and len(word) > 5:
            normalized.add(word[:-3])
        if word == "platooning":
            normalized.add("platoon")
        if word == "platoons":
            normalized.add("platoon")
        if word == "vehicles":
            normalized.add("vehicle")
    return normalized


def index_text(term: TermRecord) -> str:
    return " ".join([term.term_en, term.aliases_en, term.example_sentence])


def hash_embed(text: str) -> np.ndarray:
    vec = np.zeros(INDEX_DIM, dtype="float32")
    for token in features(text):
        digest = hashlib.md5(token.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % INDEX_DIM
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(float(vec @ vec))
    if norm:
        vec /= norm
    return vec


def features(text: str) -> list[str]:
    lowered = text.lower()
    words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", lowered)
    feats = words[:]
    compact = re.sub(r"\s+", " ", lowered)
    for n in range(3, 6):
        for i in range(0, max(0, len(compact) - n + 1)):
            gram = compact[i : i + n]
            if gram.strip():
                feats.append(gram)
    return feats or [lowered]
