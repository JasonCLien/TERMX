from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.common.env_check import check_environment
from app.common.vector_index import TermSearcher


def main() -> None:
    root = ROOT
    db_path = root / "data/db/meta.db"
    counts = {}
    with sqlite3.connect(db_path) as con:
        for table in ["papers", "paragraphs", "terms", "term_examples"]:
            counts[table] = con.execute(f"select count(*) from {table}").fetchone()[0]

    index_info = json.loads((root / "data/index/index_info.json").read_text(encoding="utf-8"))
    searcher = TermSearcher(root / "data/index")
    traffic_query = "\u4ea4\u901a\u6d41"
    platoon_query = "\u8f66\u8f86\u7f16\u961f"
    queries = {
        traffic_query: searcher.search(traffic_query, 3),
        platoon_query: searcher.search(platoon_query, 3),
    }

    env = check_environment()
    required_packages_ok = all(env["packages"].values())
    core_ok = required_packages_ok and env["ocr_available"] and env["ollama_qwen3"] and env["bge_m3_loadable"]

    assert core_ok, env
    assert index_info["backend"] == "faiss", index_info
    assert counts["papers"] >= 1, counts
    assert counts["terms"] >= 500, counts
    assert queries[traffic_query][0]["term_en"] == "traffic flow", queries[traffic_query][0]
    assert "platoon" in queries[platoon_query][0]["term_en"], queries[platoon_query][0]

    print("FULL_TEST_OK")
    print(json.dumps({"counts": counts, "index": index_info, "top_results": {k: v[0]["term_en"] for k, v in queries.items()}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
