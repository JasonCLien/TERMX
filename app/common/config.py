from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    papers_dir: Path
    data_dir: Path
    extracted_dir: Path
    cleaned_dir: Path
    glossary_dir: Path
    index_dir: Path
    db_dir: Path


def build_paths(root: str | Path, papers_dir: str | Path | None = None, data_dir: str | Path = "data") -> ProjectPaths:
    root_path = Path(root).resolve()
    data_path = (root_path / data_dir).resolve() if not Path(data_dir).is_absolute() else Path(data_dir).resolve()
    if papers_dir is None:
        default_raw = root_path / "rawPDF"
        papers_path = default_raw if default_raw.exists() else data_path / "papers"
    else:
        papers_path = Path(papers_dir)
        if not papers_path.is_absolute():
            papers_path = root_path / papers_path
    return ProjectPaths(
        root=root_path,
        papers_dir=papers_path.resolve(),
        data_dir=data_path,
        extracted_dir=data_path / "extracted",
        cleaned_dir=data_path / "cleaned",
        glossary_dir=data_path / "glossary",
        index_dir=data_path / "index",
        db_dir=data_path / "db",
    )


def ensure_dirs(paths: ProjectPaths) -> None:
    for path in (
        paths.data_dir,
        paths.extracted_dir,
        paths.cleaned_dir,
        paths.glossary_dir,
        paths.index_dir,
        paths.db_dir,
    ):
        path.mkdir(parents=True, exist_ok=True)

