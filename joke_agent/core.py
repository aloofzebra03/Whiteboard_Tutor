"""The two LLM nodes copied from the simple joke agent."""

from typing import Any

from .config import get_llm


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
        return {"joke": _response_text(response), "status": "joke_generated"}
    except Exception:
        return {
            "joke": f"Sorry, I couldn't generate a joke about {topic} right now.",
            "status": "error",
        }


def generate_explanation(state):
    joke = str(state.get("joke") or "").strip()
    try:
        response = get_llm().invoke(
            "Explain briefly why this joke is funny, including any wordplay: " + joke
        )
        return {"explanation": _response_text(response), "status": "completed"}
    except Exception:
        return {
            "explanation": "Sorry, I couldn't generate an explanation for this joke.",
            "status": "error",
        }