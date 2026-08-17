"""Normalized service around the copied two-stage joke agent."""

from __future__ import annotations

import uuid
from typing import Any, Dict

from joke_agent.graph import continue_with_explanation, start_joke_generation

from .whiteboard.compiler import compile_whiteboard_patch
from .whiteboard.models import TutorTurn, WhiteboardState
from .whiteboard.reducer import apply_patch


class TutorService:
    """Own one joke workflow and its cumulative semantic whiteboard."""

    def __init__(self) -> None:
        self.topic: str | None = None
        self.thread_id: str | None = None
        self.phase = "idle"
        self.board_state = WhiteboardState()
        self.agent_state: Dict[str, Any] = {}

    def start_joke_session(self, topic: str) -> TutorTurn:
        normalized_topic = " ".join(topic.split())
        if not normalized_topic:
            raise ValueError("Enter a joke topic first")
        self.topic = normalized_topic
        self.thread_id = f"whiteboard-joke-{uuid.uuid4().hex}"
        self.board_state = WhiteboardState()
        try:
            self.agent_state = dict(start_joke_generation(normalized_topic, self.thread_id))
        except Exception:
            self.phase = "idle"
            self.agent_state = {}
            raise
        self.phase = "joke"
        message = str(self.agent_state.get("joke") or "")
        return self._to_turn(message, "GENERATE_JOKE")

    def continue_session(self, user_text: str = "Explain the joke") -> TutorTurn:
        if self.phase == "idle" or not self.thread_id:
            raise RuntimeError("Generate a joke first")
        if self.phase == "complete":
            raise RuntimeError("This joke has already been explained; start a new topic")
        result = dict(continue_with_explanation(self.thread_id))
        self.agent_state = result
        self.phase = "complete"
        message = str(self.agent_state.get("explanation") or "")
        return self._to_turn(
            message,
            "GENERATE_EXPLANATION",
            extra_metadata={"user_request": user_text},
        )

    def reset_board(self) -> None:
        self.board_state = WhiteboardState(revision=self.board_state.revision + 1)

    def _to_turn(
        self,
        message: str,
        current_node: str,
        *,
        extra_metadata: Dict[str, Any] | None = None,
    ) -> TutorTurn:
        trusted_context = "\n".join(
            part
            for part in (
                f"Topic: {self.topic}" if self.topic else "",
                f"Joke: {self.agent_state.get('joke')}" if self.agent_state.get("joke") else "",
                f"Explanation: {self.agent_state.get('explanation')}" if self.agent_state.get("explanation") else "",
            )
            if part
        )
        patch, compiler_error = compile_whiteboard_patch(
            subject="joke",
            tutor_message=message,
            current_node=current_node,
            trusted_context=trusted_context,
            state=self.board_state,
        )
        self.board_state = apply_patch(self.board_state, patch)
        metadata: Dict[str, Any] = {
            "topic": self.topic,
            "thread_id": self.thread_id,
            "agent_status": self.agent_state.get("status", "unknown"),
            "source_agent": "Shared GitHub/AgenticDeploymentEC2/Statefull",
        }
        if extra_metadata:
            metadata.update(extra_metadata)
        if compiler_error:
            metadata["whiteboard_error"] = compiler_error
        return TutorTurn(
            subject="joke",
            message=message,
            current_node=current_node,
            whiteboard_patch=patch,
            whiteboard_state=self.board_state,
            metadata=metadata,
        )


_default_service = TutorService()


def start_joke_session(topic: str) -> TutorTurn:
    return _default_service.start_joke_session(topic)


def continue_session(user_text: str = "Explain the joke") -> TutorTurn:
    return _default_service.continue_session(user_text)