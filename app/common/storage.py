from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

from app.common.pdf_extract import PaperText
from app.common.term_extract import TermRecord


TERM_FIELDS = [
    "term_id",
    "term_en",
    "aliases_en",
    "term_zh_optional",
    "frequency",
    "document_count",
    "tfidf_score",
    "topic_cluster",
    "example_sentence",
    "source_papers",
    "notes",
]


def write_extracted_jsonl(path: Path, papers: list[PaperText]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for paper in papers:
            for paragraph in paper.paragraphs:
                f.write(json.dumps(paragraph.__dict__, ensure_ascii=False) + "\n")


def write_cleaned_text(cleaned_dir: Path, papers: list[PaperText]) -> None:
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    for paper in papers:
        path = cleaned_dir / f"{paper.paper_id}.txt"
        with path.open("w", encoding="utf-8") as f:
            for paragraph in paper.paragraphs:
                f.write(f"[page={paragraph.page} section={paragraph.section} id={paragraph.paragraph_id}]\n")
                f.write(paragraph.text + "\n\n")


def write_terms_csv(path: Path, terms: list[TermRecord]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TERM_FIELDS)
        writer.writeheader()
        for term in terms:
            writer.writerow(term.to_dict())


def write_terms_json(path: Path, terms: list[TermRecord]) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump([term.to_dict() for term in terms], f, ensure_ascii=False, indent=2)


def write_sqlite(path: Path, papers: list[PaperText], terms: list[TermRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    try:
        cur = con.cursor()
        cur.executescript(
            """
            drop table if exists papers;
            drop table if exists paragraphs;
            drop table if exists terms;
            drop table if exists term_examples;

            create table papers (
              paper_id text primary key,
              title text,
              authors text,
              year text,
              file_path text,
              pages_with_text integer,
              total_pages integer
            );

            create table paragraphs (
              paragraph_id text primary key,
              paper_id text,
              page integer,
              section text,
              text text
            );

            create table terms (
              term_id text primary key,
              term_en text,
              aliases_en text,
              term_zh_optional text,
              frequency integer,
              document_count integer,
              tfidf_score real,
              topic_cluster text,
              source_papers text,
              notes text
            );

            create table term_examples (
              term_id text,
              paragraph_id text,
              example_sentence text
            );
            """
        )
        for paper in papers:
            cur.execute(
                "insert into papers values (?, ?, ?, ?, ?, ?, ?)",
                (paper.paper_id, paper.title, "", "", paper.file_path, paper.pages_with_text, paper.total_pages),
            )
            for paragraph in paper.paragraphs:
                cur.execute(
                    "insert into paragraphs values (?, ?, ?, ?, ?)",
                    (paragraph.paragraph_id, paragraph.paper_id, paragraph.page, paragraph.section, paragraph.text),
                )
        for term in terms:
            cur.execute(
                "insert into terms values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    term.term_id,
                    term.term_en,
                    term.aliases_en,
                    term.term_zh_optional,
                    term.frequency,
                    term.document_count,
                    term.tfidf_score,
                    term.topic_cluster,
                    term.source_papers,
                    term.notes,
                ),
            )
            cur.execute("insert into term_examples values (?, ?, ?)", (term.term_id, "", term.example_sentence))
        con.commit()
    finally:
        con.close()

