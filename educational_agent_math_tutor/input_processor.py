"""Text-only input adapter for the standalone whiteboard POC."""

from typing import Any, Dict


def detect_and_process_input(content: Any) -> Dict[str, Any]:
    """Normalize a copied math-agent input without enabling OCR or audio."""
    if not isinstance(content, str):
        content = str(content or "")
    return {
        "input_type": "text",
        "processed_text": content,
        "original_input": content,
    }
