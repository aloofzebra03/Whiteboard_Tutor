"""Deterministically apply validated patches to cumulative whiteboard state."""

from __future__ import annotations

from .models import (
    ClearCommand,
    FocusCommand,
    RemoveCommand,
    UpsertCommand,
    WhiteboardPatch,
    WhiteboardState,
)

MAX_OBJECTS = 24


def apply_patch(state: WhiteboardState, patch: WhiteboardPatch) -> WhiteboardState:
    objects = dict(state.objects)
    focused_ids: list[str] = []

    for command in patch.commands:
        if isinstance(command, ClearCommand):
            objects.clear()
            focused_ids = []
        elif isinstance(command, UpsertCommand):
            objects[command.object.instance_id] = command.object
        elif isinstance(command, RemoveCommand):
            objects.pop(command.instance_id, None)
        elif isinstance(command, FocusCommand):
            focused_ids = [item_id for item_id in command.instance_ids if item_id in objects]

    while len(objects) > MAX_OBJECTS:
        removable = [item for item in objects.values() if not item.pinned]
        if not removable:
            break
        oldest = sorted(removable, key=lambda item: (item.order, item.instance_id))[0]
        objects.pop(oldest.instance_id, None)
        focused_ids = [item_id for item_id in focused_ids if item_id != oldest.instance_id]

    return WhiteboardState(
        revision=state.revision + 1,
        objects=objects,
        focused_ids=focused_ids,
    )
