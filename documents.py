"""Parsing of the local movie corpus into structured records and LangChain Documents."""

from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document

CORPUS_FILE = Path(__file__).parent / "corpus" / "movies.txt"


@dataclass
class Movie:
    title: str
    year: str
    director: str
    genres: list[str]
    cast: str
    rating: str
    summary: str
    themes: str
    similar: str

    def as_text(self) -> str:
        return (
            f"Title: {self.title}\n"
            f"Year: {self.year}\n"
            f"Director: {self.director}\n"
            f"Genres: {', '.join(self.genres)}\n"
            f"Cast: {self.cast}\n"
            f"Rating: {self.rating}\n"
            f"Summary: {self.summary}\n"
            f"Themes: {self.themes}\n"
            f"Similar: {self.similar}"
        )


def _parse_block(block: str) -> Movie:
    fields: dict[str, str] = {}
    for line in block.strip().splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        fields[key.strip().lower()] = value.strip()
    return Movie(
        title=fields["title"],
        year=fields["year"],
        director=fields["director"],
        genres=[g.strip() for g in fields["genres"].split(",")],
        cast=fields["cast"],
        rating=fields.get("rating", "N/A"),
        summary=fields["summary"],
        themes=fields.get("themes", ""),
        similar=fields.get("similar", ""),
    )


def load_movies() -> list[Movie]:
    raw = CORPUS_FILE.read_text(encoding="utf-8")
    blocks = raw.split("===")
    return [_parse_block(b) for b in blocks if b.strip()]


def movies_to_documents(movies: list[Movie]) -> list[Document]:
    """One Document per movie; entries are short and self-contained (see vectorstore.py)."""
    return [
        Document(
            page_content=m.as_text(),
            metadata={"title": m.title, "genres": m.genres, "year": m.year},
        )
        for m in movies
    ]
