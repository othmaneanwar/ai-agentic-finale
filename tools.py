"""Agent tools: semantic RAG search, exact structured lookup, genre filtering, and memory.

`remember_preference` / `get_preferences` return a plain string fallback so they behave
correctly if ever invoked outside the graph (e.g. in a unit test). The real state update
happens in `graph.py`'s `tool_node`, which intercepts these two tool names and reads/writes
`preferences` directly on the graph state.
"""

from langchain.tools import tool

from vectorstore import MOVIES, MOVIES_BY_TITLE, VECTORSTORE


@tool
def search_movies_rag(query: str) -> str:
    """Semantically search the local movie knowledge base for plot, themes, cast or director information relevant to the query."""
    docs = VECTORSTORE.similarity_search(query, k=3)
    if not docs:
        return "No matching movies found in the knowledge base."
    return "\n\n---\n\n".join(d.page_content for d in docs)


@tool
def get_movie_details(title: str) -> str:
    """Look up the exact structured record (year, director, cast, rating) for a movie by its title."""
    movie = MOVIES_BY_TITLE.get(title.strip().lower())
    if movie is None:
        for m in MOVIES:
            if title.strip().lower() in m.title.lower():
                movie = m
                break
    if movie is None:
        return f"No movie titled '{title}' found in the knowledge base."
    return movie.as_text()


@tool
def list_movies_by_genre(genre: str) -> str:
    """List every movie title in the knowledge base that belongs to a given genre (e.g. 'Sci-Fi', 'Horror')."""
    matches = [m.title for m in MOVIES if genre.strip().lower() in [g.lower() for g in m.genres]]
    if not matches:
        return f"No movies found for genre '{genre}'."
    return f"Movies in genre '{genre}': " + ", ".join(matches)


@tool
def remember_preference(preference: str) -> str:
    """Store a user preference (favourite genre, actor, director, or a movie/genre they dislike) in long-term memory."""
    return f"Preference saved: {preference}"


@tool
def get_preferences() -> str:
    """Retrieve all previously stored user preferences (favourite genres, actors, directors, dislikes)."""
    return "No preferences stored yet."


TOOLS = [search_movies_rag, get_movie_details, list_movies_by_genre, remember_preference, get_preferences]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}
