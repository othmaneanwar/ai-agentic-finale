"""Shared state schema for the CineBot agent graph."""

from operator import add
from typing_extensions import Annotated, TypedDict

from langchain_core.messages import AnyMessage


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add]
    preferences: list[str]
    search_attempts: int
    last_grade: str
