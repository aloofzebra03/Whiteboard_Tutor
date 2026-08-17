"""The two LLM nodes copied from the simple joke agent."""

from typing import Any

from .config import get_llm


class JokeAgentError(RuntimeError):
    """An actionable failure in one stage of the joke workflow."""


def _response_text(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(part for part in parts if part).strip()
    return str(content).strip()


def generate_joke(state):
    topic = str(state.get("topic") or "general").strip()
    try:
        response = get_llm().invoke(
            f"Generate one short, family-friendly joke about {topic}. Return only the joke."
        )
        joke = _response_text(response)
        if not joke:
            raise ValueError("Gemini returned an empty joke response")
        return {"joke": joke, "status": "joke_generated"}
    except Exception as exc:
        raise JokeAgentError(f"generate_joke failed: {type(exc).__name__}: {exc}") from exc


def generate_explanation(state):
    joke = str(state.get("joke") or "").strip()
    if not joke:
        raise JokeAgentError("generate_explanation failed: the graph state contains no joke")
    try:
        response = get_llm().invoke(
            "Explain briefly why this joke is funny, including any wordplay: " + joke
        )
        explanation = _response_text(response)
        if not explanation:
            raise ValueError("Gemini returned an empty explanation response")
        return {"explanation": explanation, "status": "completed"}
    except Exception as exc:
        raise JokeAgentError(f"generate_explanation failed: {type(exc).__name__}: {exc}") from exc