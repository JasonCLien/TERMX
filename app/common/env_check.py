from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path


def check_environment() -> dict:
    root = Path.cwd()
    model_snapshot = next((root / "models/embedding/models--BAAI--bge-m3/snapshots").glob("*"), None)
    ollama = shutil.which("ollama") or ""
    checks: dict[str, object] = {
        "python_venv": str(root / ".venv/Scripts/python.exe"),
        "bge_m3_snapshot": str(model_snapshot.resolve()) if model_snapshot else "",
        "ocr_python": "",
        "ollama": ollama,
    }
    checks["packages"] = package_checks()
    checks["ocr_available"] = False
    checks["ollama_qwen3"] = ollama_has_model(Path(ollama), "qwen3:8b") if ollama else False
    checks["bge_m3_loadable"] = bge_loadable(Path(str(checks["bge_m3_snapshot"]))) if checks["bge_m3_snapshot"] else False
    return checks


def package_checks() -> dict[str, bool]:
    import importlib.util

    names = ["fitz", "pypdf", "sklearn", "jieba", "sentence_transformers", "faiss", "numpy"]
    return {name: importlib.util.find_spec(name) is not None for name in names}


def ollama_has_model(ollama_path: Path, model_name: str) -> bool:
    if not ollama_path.exists():
        return False
    try:
        result = subprocess.run([str(ollama_path), "list"], text=True, capture_output=True, timeout=20)
        return model_name in result.stdout
    except Exception:
        return False


def bge_loadable(model_path: Path) -> bool:
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(str(model_path), local_files_only=True, device="cpu")
        vec = model.encode(["test"], normalize_embeddings=True)
        return tuple(vec.shape) == (1, 1024)
    except Exception:
        return False


def main() -> None:
    print(json.dumps(check_environment(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
