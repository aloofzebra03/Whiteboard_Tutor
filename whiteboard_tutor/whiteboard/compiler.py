"""Compile joke-agent turns into validated semantic whiteboard patches."""

from __future__ import annotations

from .models import (
    FocusCommand,
    UpsertCommand,
    WhiteboardObject,
    WhiteboardPatch,
    WhiteboardState,
)


def compile_whiteboard_patch(
    *,
    subject: str,
    tutor_message: str,
    current_node: str,
    trusted_context: str,
    state: WhiteboardState,
) -> tuple[WhiteboardPatch, str | None]:
    """Map a joke-agent turn to a small, deterministic board patch.

    The joke POC only needs text cards. Building this patch in code avoids a
    second LLM call whose structured-output format can vary between providers.
    Pydantic still validates the exact same agent/renderer contract.
    """
    del subject, trusted_context, state  # Reserved for future compiler variants.

    text = tutor_message.strip()
    if not text:
        return WhiteboardPatch(), None

    if current_node == "GENERATE_JOKE":
        instance_id = "joke-card"
        zone_id = "main"
        order = 10
        style = "question"
    elif current_node == "GENERATE_EXPLANATION":
        instance_id = "explanation-card"
        zone_id = "summary"
        order = 20
        style = "explanation"
    else:
        instance_id = "tutor-note"
        zone_id = "main"
        order = 50
        style = "key_point"

    try:
        board_object = WhiteboardObject(
            instance_id=instance_id,
            object_type_id="text_card",
            zone_id=zone_id,
            order=order,
            props={"text": text, "style": style},
        )
        patch = WhiteboardPatch(
            commands=[
                UpsertCommand(op="upsert", object=board_object),
                FocusCommand(op="focus", instance_ids=[instance_id]),
            ]
        )
        return patch, None
    except Exception as exc:
        return WhiteboardPatch(), f"{type(exc).__name__}: {exc}"