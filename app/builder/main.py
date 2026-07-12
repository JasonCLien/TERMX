from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.common.config import build_paths, ensure_dirs
from app.common.pdf_extract import extract_pdf, list_pdfs
from app.common.storage import write_cleaned_text, write_extracted_jsonl, write_sqlite, write_terms_csv, write_terms_json
from app.common.term_extract import extract_terms
from app.common.vector_index import build_index


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a local PDF terminology glossary.")
    parser.add_argument("--papers", default=None, help="PDF folder. Defaults to rawPDF if present.")
    parser.add_argument("--data", default="data", help="Output data directory.")
    parser.add_argument("--max-terms", type=int, default=500)
    parser.add_argument("--embedding-backend", choices=["auto", "faiss", "hash"], default="auto")
    parser.add_argument("--embedding-model", default=None, help="Local sentence-transformers model path.")
    args = parser.parse_args()

    paths = build_paths(Path.cwd(), args.papers, args.data)
    ensure_dirs(paths)
    pdfs = list_pdfs(paths.papers_dir)
    if not pdfs:
        raise SystemExit(f"No PDF files found: {paths.papers_dir}")

    papers = [extract_pdf(pdf, f"paper_{idx:03d}") for idx, pdf in enumerate(pdfs, start=1)]
    terms = extract_terms(papers, max_terms=args.max_terms)

    write_extracted_jsonl(paths.extracted_dir / "paragraphs.jsonl", papers)
    write_cleaned_text(paths.cleaned_dir, papers)
    write_terms_csv(paths.glossary_dir / "terms.csv", terms)
    write_terms_json(paths.glossary_dir / "terms.json", terms)
    write_sqlite(paths.db_dir / "meta.db", papers, terms)
    build_index(paths.index_dir, terms, backend=args.embedding_backend, model_path=args.embedding_model)

    summary = {
        "pdf_count": len(pdfs),
        "paragraph_count": sum(len(p.paragraphs) for p in papers),
        "term_count": len(terms),
        "terms_csv": str(paths.glossary_dir / "terms.csv"),
        "terms_json": str(paths.glossary_dir / "terms.json"),
        "sqlite": str(paths.db_dir / "meta.db"),
        "index": str(paths.index_dir / "embeddings.npy"),
    }
    with (paths.data_dir / "build_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
