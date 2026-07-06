"""Preprocessing and vectorization of the movie corpus (RAG index)."""

from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from documents import load_movies, movies_to_documents

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

MOVIES = load_movies()
MOVIES_BY_TITLE = {m.title.lower(): m for m in MOVIES}


def _build_vectorstore() -> InMemoryVectorStore:
    documents = movies_to_documents(MOVIES)

    # Each movie entry is already a short, self-contained unit (~500-700 chars).
    # The splitter is kept as a safety net for any unusually long entry rather
    # than to fragment a movie's fields across chunks, which would hurt
    # retrieval precision (e.g. separating a title from its own summary).
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=60,
        separators=["\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return InMemoryVectorStore.from_documents(chunks, embeddings)


VECTORSTORE = _build_vectorstore()
