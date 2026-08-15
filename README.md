# Standalone AI Whiteboard Tutor

A Streamlit proof of concept that combines copied educational LangGraph agents with a constrained semantic whiteboard.

- Science uses the copied V5 concept tutor and all 58 concepts from the 12 `science_jsons` chapters.
- Math uses the copied adaptive math tutor and 60 problems from eight valid math JSON files.
- The original `Agentic-AI-For-Education` repository is not imported or modified at runtime.
- A separate Gemini call converts each tutor response into validated whiteboard commands; deterministic HTML/SVG code renders those commands.

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and set GOOGLE_API_KEY
streamlit run app.py
```

For Streamlit Community Cloud, set `GOOGLE_API_KEY`, `GOOGLE_MODEL`, and optionally `WHITEBOARD_MODEL` in app secrets.

## Whiteboard protocol

The allowed commands are `clear`, `upsert`, `remove`, and `focus`. The initial object catalog is:

- `text_card`
- `equation_stack`
- `answer_box`
- `number_line`
- `geometry_figure`
- `process_flow`
- `comparison_table`
- `scene_asset` (reserved and rejected until a trusted asset is registered)

The model cannot provide coordinates, HTML, CSS, SVG source, or JavaScript. Text and numeric content must be grounded in the tutor response or selected JSON record. Invalid commands are discarded without affecting the tutor response.

## SVG approach

A hand-authored photosynthesis SVG is intentionally not required. Broad science coverage uses `process_flow` and `comparison_table`; math uses renderer-owned inline SVG for number lines, arrows, and trusted geometry templates. Curated topic scenes can later be registered behind `scene_asset`, giving parts stable semantic IDs without ever accepting model-generated SVG source.
## Repository layout

- `whiteboard_tutor/`: unified service, catalogs, whiteboard compiler, reducer, and renderer.
- `educational_agent_optimized_langsmith_v5/`: copied science tutor.
- `educational_agent_math_tutor/`: copied math tutor.
- `science_jsons/` and `math_problems_jsons/`: standalone content snapshot.
- `autosuggestion/` and `utils/`: copied/trimmed compatibility dependencies.

See `UPSTREAM_SNAPSHOT.md` for source provenance and `WHITEBOARD_TUTOR_ARCHITECTURE.md` for the broader product architecture.

## Architecture scope

Retained from `WHITEBOARD_TUTOR_ARCHITECTURE.md`:

- The model emits semantic instructions rather than pixels.
- Agent and renderer share a fixed, validated JSON contract.
- Visible objects have stable IDs and support deterministic reveal/focus behavior.
- Equations and diagrams are renderer-owned; labels remain text rather than image pixels.
- The cumulative board follows the tutor turn by turn.

Deliberately deferred for this POC:

- Arbitrary typed problem capture outside the copied JSON collections.
- Camera input, OCR confirmation, student-photo annotation, voice input, STT, TTS, and barge-in.
- Kannada labels or narration.
- Whole-lesson generation/verification and Play/Pause/Next timelines.
- CAS checking of generated math steps and independent science source-entailment checking.
- Collision-aware freeform layout and model-generated procedural geometry.
- Curated science scenes, semantic scene retrieval, and decorative image generation.
- Format-shift chips, automatic practice-problem generation, lesson caching, and human review/promotion.
- Full specialized visual coverage for every long-tail concept; generic objects are the fallback.
