"""State definition for the copied joke workflow."""

from typing import Optional, TypedDict


class JokeState(TypedDict):
    topic: str
    joke: Optional[str]
    explanation: Optional[str]
    status: str