"""
Corrective-RAG graph for CineBot, the movie assistant.

The whole reasoning loop -- tool dispatch, retrieval grading, query rewriting -- is
wired up by hand with `langgraph.graph.StateGraph` below, node by node.

Graph shape:

    START -> agent --(tool_calls?)--> tools --(was it a RAG search?)--> grade_retrieval
                |                                     |                       |
                +---------- no tool_calls ----------> END                    |
                                                                (relevant / retries exhausted)
                                                                       |             |
                                                                       v             v
                                                                     agent      rewrite_query
                                                                                      |
                                                                                      v
                                                                              grade_retrieval (loop, capped)

`agent` decides whether to call a tool or answer; if the tool used was the semantic
RAG search, `grade_retrieval` asks the LLM whether the retrieved documents actually
answer the question. If not (and the retry budget isn't exhausted), `rewrite_query`
reformulates the search query and retries instead of answering from a bad retrieval.
"""

from typing import Literal

from langchain.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from state import AgentState
from tools import TOOLS, TOOLS_BY_NAME, search_movies_rag

MAX_SEARCH_ATTEMPTS = 2

SYSTEM_PROMPT = """You are CineBot, a friendly movie expert and recommendation assistant.

You have access to:
- search_movies_rag: semantic search over a local knowledge base of movies (plot, themes, cast, similar titles)
- get_movie_details: exact lookup of a movie's year, director, cast and rating by title
- list_movies_by_genre: list every movie in the knowledge base belonging to a genre
- remember_preference: store a user's favourite genre, actor, director, or a movie/genre they dislike
- get_preferences: recall what you already know about the user

You may ONLY discuss or recommend movies that are in the knowledge base -- you must call
search_movies_rag or list_movies_by_genre BEFORE answering ANY message that mentions a movie,
a genre, or asks for a recommendation, even if the message is phrased as a statement of taste
rather than a direct question (e.g. "I love sci-fi movies" is an implicit recommendation
request -- search before replying).

HARD RULE: every movie title you mention in your final answer MUST appear verbatim in a tool
result above. Do not mention, compare against, or recommend any movie title that is not present
in your own tool results, even if you know of other real movies that would fit -- the user only
has access to the films in this knowledge base. If the tool results don't contain enough movies
to make a good recommendation, say so explicitly instead of filling the gap from outside
knowledge.

When a user shares a taste or opinion, also save it with remember_preference. Be concise and
always justify recommendations with something from the retrieved context."""

GRADE_PROMPT = """You are grading whether retrieved movie documents are relevant to a user's question,
for the purposes of deciding if a search should be retried. Be lenient: the documents are relevant
if they mention a movie, genre, or theme that overlaps with the question, even if they don't fully
or exhaustively answer it. Only mark them not relevant if they are about clearly unrelated movies.

Question: {question}

Retrieved documents:
{documents}

Are these documents at least partially relevant to the question?"""

REWRITE_PROMPT = """The following search query returned irrelevant results from a movie knowledge base.
Rewrite it as a short, clearer search query (movie titles, genres, actors or themes work best),
without changing the user's underlying intent. Reply with ONLY the rewritten query, nothing else.

Original question: {question}
Failed query: {query}"""


class RetrievalGrade(BaseModel):
    relevant: bool = Field(description="Whether the retrieved documents are relevant to the question")


def _last_human_message(state: AgentState) -> str:
    for m in reversed(state["messages"]):
        if isinstance(m, HumanMessage):
            return m.content
    return ""


def _last_ai_tool_calls(state: AgentState) -> list[dict]:
    """Tool calls requested by the most recent AIMessage (skipping ToolMessages)."""
    for m in reversed(state["messages"]):
        if isinstance(m, AIMessage):
            return list(getattr(m, "tool_calls", None) or [])
    return []


def _recent_tool_messages_text(state: AgentState) -> str:
    """Concatenate ToolMessages back to (and excluding) the last AIMessage."""
    chunks = []
    for m in reversed(state["messages"]):
        if isinstance(m, ToolMessage):
            chunks.append(str(m.content))
        elif isinstance(m, AIMessage):
            break
    return "\n\n".join(reversed(chunks))


def build_graph(model_name: str = "llama3.2:3b"):
    """Compile the CineBot graph against a local Ollama model."""
    model = ChatOllama(model=model_name, temperature=0)
    model_with_tools = model.bind_tools(TOOLS)
    grading_model = model.with_structured_output(RetrievalGrade)

    def agent_node(state: AgentState):
        response = model_with_tools.invoke([SystemMessage(content=SYSTEM_PROMPT)] + state["messages"])
        return {"messages": [response]}

    def tool_node(state: AgentState):
        last = state["messages"][-1]
        preferences = list(state.get("preferences", []))
        search_attempts = state.get("search_attempts", 0)
        new_messages = []
        for call in last.tool_calls:
            name, args = call["name"], call["args"]
            if name == "remember_preference":
                preferences.append(args["preference"])
                content = f"Preference saved: {args['preference']}"
            elif name == "get_preferences":
                content = ("User preferences: " + " | ".join(preferences)) if preferences else "No preferences stored yet."
            else:
                content = str(TOOLS_BY_NAME[name].invoke(args))
                if name == "search_movies_rag":
                    # A fresh retrieval cycle for a new question: reset the
                    # corrective-loop budget so it isn't left exhausted from
                    # a previous, unrelated question earlier in this thread.
                    search_attempts = 0
            new_messages.append(ToolMessage(content=content, tool_call_id=call["id"]))
        return {"messages": new_messages, "preferences": preferences, "search_attempts": search_attempts}

    def grade_retrieval_node(state: AgentState):
        question = _last_human_message(state)
        documents = _recent_tool_messages_text(state)
        prompt = GRADE_PROMPT.format(question=question, documents=documents)
        grade = grading_model.invoke([HumanMessage(content=prompt)])
        return {"last_grade": "relevant" if grade.relevant else "not_relevant"}

    def rewrite_query_node(state: AgentState):
        question = _last_human_message(state)
        search_calls = [c for c in _last_ai_tool_calls(state) if c["name"] == "search_movies_rag"]
        old_query = search_calls[-1]["args"].get("query", question) if search_calls else question

        prompt = REWRITE_PROMPT.format(question=question, query=old_query)
        new_query = model.invoke([HumanMessage(content=prompt)]).content.strip()

        result_text = search_movies_rag.invoke({"query": new_query})
        attempts = state.get("search_attempts", 0) + 1
        tool_msg = ToolMessage(content=result_text, tool_call_id=f"rewrite-{attempts}")
        return {"messages": [tool_msg], "search_attempts": attempts}

    def should_continue(state: AgentState) -> Literal["tools", END]:
        last = state["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) else END

    def route_after_tools(state: AgentState) -> Literal["grade_retrieval", "agent"]:
        names = {c["name"] for c in _last_ai_tool_calls(state)}
        return "grade_retrieval" if "search_movies_rag" in names else "agent"

    def route_by_grade(state: AgentState) -> Literal["agent", "rewrite_query"]:
        exhausted = state.get("search_attempts", 0) >= MAX_SEARCH_ATTEMPTS
        if state.get("last_grade") == "not_relevant" and not exhausted:
            return "rewrite_query"
        return "agent"

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tool_node)
    builder.add_node("grade_retrieval", grade_retrieval_node)
    builder.add_node("rewrite_query", rewrite_query_node)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", should_continue, ["tools", END])
    builder.add_conditional_edges("tools", route_after_tools, ["grade_retrieval", "agent"])
    builder.add_conditional_edges("grade_retrieval", route_by_grade, ["agent", "rewrite_query"])
    builder.add_edge("rewrite_query", "grade_retrieval")

    return builder.compile(checkpointer=InMemorySaver())
