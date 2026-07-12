from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.common.vector_index import search


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Query local terminology glossary.")
    parser.add_argument("query", nargs="?", help="Chinese or English query term.")
    parser.add_argument("--data", default="data")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--llm-rewrite", action="store_true", help="Use Qwen3 8B to rewrite Chinese query into English retrieval intents.")
    parser.add_argument("--llm-rerank", action="store_true", help="Use local Qwen3 8B to rerank retrieved candidates.")
    args = parser.parse_args()

    query = args.query or input("query> ").strip()
    results = search(Path(args.data) / "index", query, args.top_k, llm_rerank=args.llm_rerank, llm_rewrite=args.llm_rewrite)
    for item in results:
        print(f"{item['rank']}. {item['term_en']}  score={item['score']}")
        if item.get("rewritten_query"):
            print(f"   rewritten={item.get('rewritten_query')}")
        if item.get("llm_score") not in ("", None):
            print(f"   llm_score={item.get('llm_score')} reason={item.get('llm_reason', '')}")
        print(f"   freq={item['frequency']} docs={item['document_count']} topic={item['topic_cluster']}")
        print(f"   source={item['source_papers']}")
        print(f"   example={item['example_sentence'][:260]}")


if __name__ == "__main__":
    main()
