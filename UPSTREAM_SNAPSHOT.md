# Upstream Snapshot

The active POC copies the simple joke workflow from:

`Shared GitHub/AgenticDeploymentEC2/Statefull`

Source repository commit:

`71994ffe6706ce86d0a404ac3358da1cb7bfee72`

## Source files used

- `src/__init__.py`
- `src/config.py`
- `src/core.py`
- `src/graph.py`
- `src/models.py`

They are represented in the active POC under `joke_agent/`.

## Adaptations

- PostgreSQL and `psycopg_pool` were removed.
- Checkpointing uses process-local `InMemorySaver`.
- Gemini configuration uses `GOOGLE_API_KEY` and `GOOGLE_MODEL`.
- LLM content normalization handles both plain strings and text-part lists.
- Prompts request a short family-friendly joke and a concise explanation.
- Source API-server, Docker, notebook, database, and test files were not copied.

The source joke-agent repository was not modified.

## Preserved previous POC

The complete pre-conversion math/science Whiteboard Tutor was copied and hash-verified at:

`../Whiteboard_Tutor_Math_Science_POC`

The active `Whiteboard_Tutor` no longer contains the copied education agents, science JSONs, math JSONs, education catalog, or shared education utility package.