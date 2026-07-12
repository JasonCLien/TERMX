# TERMX

TERMX is a local PDF terminology glossary and retrieval tool. It extracts terms from your own PDF collection, builds a searchable local index, and provides command-line and GUI query interfaces.

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Build an index

Place PDFs you are permitted to process in `rawPDF/`, then run:

```powershell
python -m app.builder.main --papers rawPDF --max-terms 500
```

Generated files are written to `data/` and intentionally excluded from this repository.

## Search

```powershell
python -m app.query.main "traffic flow" --top-k 5
```

TERMX uses `bge-m3 + FAISS` when a local model is supplied; otherwise it falls back to a lightweight hash n-gram index. Optional Qwen rewrite/reranking requires a locally installed Ollama model.

```powershell
python -m app.gui.main
python scripts\full_test.py
```

## Privacy and data

No PDFs, generated indexes, databases, local models, virtual environments, or machine-specific configuration are included in the repository. Copy `config.example.yaml` to `config.yaml` for local customization.

## License

MIT. See [LICENSE](LICENSE).
