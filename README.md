# Joke Agent Whiteboard POC

A small Streamlit proof of concept that connects a copied two-stage LangGraph joke agent to the existing constrained semantic whiteboard.

The previous math/science implementation is preserved separately at `../Whiteboard_Tutor_Math_Science_POC`.

## Flow

1. Enter a topic such as `mathematics`, `space`, or `pizza`.
2. The copied agent generates one short joke and pauses after `generate_joke`.
3. Reply in chat to resume the graph.
4. The agent runs `generate_explanation` and explains the joke.
5. After each agent turn, a small deterministic compiler produces a validated whiteboard patch.

The joke agent never emits HTML, SVG, coordinates, or renderer code. For this POC, the compiler maps joke and explanation turns to validated text-card commands; the renderer owns all HTML and inline SVG.

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and set GOOGLE_API_KEY
streamlit run app.py
```

## Error diagnostics

The sidebar reports whether `.env` is missing, `GOOGLE_API_KEY` is empty, or the key is still a placeholder. The Runtime diagnostics expander shows the active Python executable and selected models without displaying the key. Request failures are classified as invalid/leaked key, missing key, quota/rate limit, unavailable model, network failure, or an exact fallback exception type.
## Repository layout

- `app.py`: joke-topic Streamlit interface, chat, whiteboard, and developer JSON view.
- `joke_agent/`: copied and adapted `generate_joke → generate_explanation` LangGraph workflow.
- `whiteboard_tutor/service.py`: normalizes joke-agent results into `TutorTurn` objects and owns cumulative board state.
- `whiteboard_tutor/whiteboard/models.py`: validated whiteboard command and state contracts.
- `whiteboard_tutor/whiteboard/compiler.py`: deterministic joke-turn to text-card compiler.
- `whiteboard_tutor/whiteboard/reducer.py`: deterministic patch application.
- `whiteboard_tutor/whiteboard/renderer.py`: trusted HTML, MathJax, and inline-SVG rendering.

## Standalone adaptations

- Replaced the source joke agent's PostgreSQL checkpointer with `InMemorySaver`.
- Reads `GOOGLE_API_KEY` and `GOOGLE_MODEL` at call time.
- Keeps only the two simple joke nodes; no API server, database, notebooks, or source tests were copied.
- Uses unique `whiteboard-joke-*` thread IDs.
- Whiteboard patches are built locally, so no second Gemini request is required.

See `UPSTREAM_SNAPSHOT.md` for source provenance and `WHITEBOARD_TUTOR_ARCHITECTURE.md` for the broader tutor-whiteboard design that this joke agent is being used to exercise.