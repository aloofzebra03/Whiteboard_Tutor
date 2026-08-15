# Dynamic AI Whiteboard Tutor — Architecture & Concept

**Status:** concept / design spec. Purpose: define how EduAI turns any student query into a live, taught-on-a-board lesson — dynamically generated, verified, and reusing the coaching engine we already ship.

**Inspiration:** Google *Learn Your Way* (one concept → many personalized representations) and *Studdy* (live, problem-anchored tutoring on a shared interactive whiteboard with voice). This doc fuses both into a single system built mostly from EduAI parts we already have.

---

## 1. The one principle

> **The AI generates the *lesson*, never the *pixels*.**

The model emits a **semantic JSON description** of a lesson — what to say, which parts to show, what parameters a figure takes, which element to highlight — and **deterministic renderers** turn that JSON into correct visuals (handwriting, equations, geometry, science scenes). The model never draws raw art, never places pixels, never hand-computes an answer that isn't checked.

Everything "dynamic" lives in the JSON layer. Everything "correct" lives in the deterministic layer. Keeping these separate is what makes on-the-fly generation trustworthy.

This is also exactly how our existing V5 coach works: the sim publishes a `window.__eduRound` object (what to glow, what to say) and the engine renders it on one clock. The whiteboard is the same idea, generalized from authored sims to generated lessons.

---

## 2. What the experience looks like

Three interaction modes, all rendered by the same board:

1. **Solve on the board (authored).** A known problem with pre-written steps — what our current sims already do. The coach reveals + glows + narrates one step at a time.
2. **Solve on the board (live / on-the-go).** The student brings *any* problem (typed, snapped, or spoken). The tutor generates the steps live, verifies each, and teaches them on the board. Confirm-before-teaching guards against OCR misreads; a "checking → verified" beat guards against wrong steps.
3. **Narrated concept / science scene.** For explanations (photosynthesis, the water cycle), the board draws a labeled illustration and the tutor lights up one part at a time while narrating.

All three:
- reveal progressively (human pace, not instant) — better for comprehension and it hides generation/verify latency,
- point-and-narrate using the coach's glow + one-clock voice,
- end with "practice 3 like this" spun off the current problem,
- support format-shift chips (Narrate · Show me · Simpler · Quiz me) — the Learn Your Way move.

---

## 3. Runtime pipeline

```
Capture → Route → Generate (grounded) → Verify → Lay out → Render → Coach → Practice
                                     �‑ cache ‑↓
```

**Capture.** Input arrives as typed text, a photo (vision/OCR), or voice (STT). For photo/voice, **confirm the parsed problem with the student before teaching** ("Solve 3x + 5 = 20 — is that it?"). A silent OCR misread that becomes a confidently-taught wrong lesson is the worst failure mode.

**Route.** A lightweight classifier decides the lesson *type* — procedure to solve (math), concept to explain (text + maybe a figure), or labeled-scene topic (biology/process). Each type goes to a different generator, but all emit the **same lesson-JSON schema** (§5).

**Generate, grounded.** The dynamic step. The generator is grounded via RAG on **our own NCERT chapter content** (already stored per concept), not the model's general knowledge, so lessons match the class-7 syllabus, method, and notation. The model outputs steps, narration, labels, equation strings, and *references* to visuals — never the visuals themselves.

**Verify.** The trust gate (§7). Math steps are checked computationally; science labels are checked against the retrieved source; JSON is validated against the schema; an off-canvas/overlap check runs. Nothing unverified reaches the board.

**Lay out.** A layout engine assigns positions so the model never has to reason about pixels — it emits semantic elements, the engine places them.

**Render.** One SVG renderer over the schema (§6).

**Coach.** The existing one-clock engine drives glow + on-screen line + voice off the same JSON.

**Practice.** Near-clones of the solved problem are generated for reps.

**Cache.** Every generated-and-verified lesson is memoized by `(topic, language, level)`. First ask is generated; repeats are instant; with light human review the cache *becomes* a growing verified library — dynamic generation and a "curated kit" stop being opposites.

---

## 4. The three image/visual buckets

Not all visuals are made the same way. This taxonomy drives the whole rendering strategy.

| Bucket | Examples | How it's made | Dynamic strategy |
|---|---|---|---|
| **Precise / procedural** (must be correct) | triangles, number lines, graphs, bar models, force diagrams | Model emits **parameters/primitives**; deterministic code draws them | Fully dynamic, correct by construction — model picks the points/range/function, the renderer draws |
| **Curated domain scenes** | photosynthesis, cell, water cycle, circuit, digestive system | Trusted **base art** (SVG with named parts) authored once; AI supplies labels/arrows/highlights/narration | Dynamic **selection + annotation** (semantic search over a scene kit) and/or **assembly from named parts** — never dynamic art |
| **Decorative / contextual** | a leafy plant beside a problem, a rocket for a speed word-problem | AI image generation or a curated asset pack | Optional, cached, **never carries teaching-critical labels**; stays out of the critical path |

**Guardrail across all buckets:** keep labels and numbers as **SVG text layered over** the figure, never baked into a raster. That keeps them correct, selectable, translatable to Kannada, and glow-able by the coach.

---

## 5. The lesson-JSON schema (the contract)

Every generator emits this; the renderer and the coach both consume it. It is intentionally the same shape family as our `window.__eduRound`.

```json
{
  "title": "Solve for x",
  "subject": "math",
  "language": "en",
  "level": "class-7",
  "elements": [
    { "id": "e1", "type": "eq",       "text": "3x + 5 = 20",       "x": 40, "y": 70 },
    { "id": "e2", "type": "step",     "text": "3x = 15",            "why": "subtract 5 from both sides",
      "hint": "How do we get x by itself?", "verify": "3*5+5==20", "x": 40, "y": 115 },
    { "id": "e3", "type": "answer",   "text": "x = 5",              "x": 40, "y": 160 },
    { "id": "e4", "type": "underline","from": [40,175], "to": [120,175] }
  ],
  "narration": [
    { "at": "e1", "line": "You entered 3x + 5 = 20. First move — how do we get x alone?" },
    { "at": "e2", "line": "Take 5 off both sides. Now it's 3x = 15." },
    { "at": "e3", "line": "Divide both sides by 3. So x = 5.", "glow": "e3" }
  ]
}
```

**Element types** (extensible): `heading`, `text`, `eq` (LaTeX), `step`, `answer`, `label`, `arrow`, `underline`, `highlight`; procedural figures `triangle`/`polygon`, `numberline`, `graph`, `barmodel`; and `scene` (references a kit scene by id with per-part overrides).

**Cross-cutting fields:**
- `verify` — an expression or check the verifier runs before the element is shown.
- `hint` / `why` — Socratic question shown before the reveal, and the rule behind the step (feeds the "Explain" panel).
- `glow` / `at` — binds narration and highlight to an element `id`, so the coach can point at exactly the thing being said.

Because narration binds to element ids, **the whiteboard and the coach are one system** — the tutor highlights `leaf` while saying "the leaf takes in carbon dioxide."

---

## 6. Rendering layer

- **Handwriting** — an SVG + a handwriting web font (e.g. Caveat), with slight per-line rotation/jitter for a natural hand feel. Optional progressive "write-on" (type characters, pen follows the caret) for pacing.
- **Equations** — render as **LaTeX → SVG** (KaTeX/MathJax), *not* the handwriting font, so fractions/exponents/subscripts stay correct. Style to sit alongside the handwriting.
- **Procedural figures** — deterministic SVG from parameters; strokes can animate on via `stroke-dashoffset` (draws the figure like a marker).
- **Science scenes** — trusted base SVG from the kit with named part ids; the renderer places the AI-supplied label/arrow/highlight overlays and plays them in sequence.
- **Decorative raster** — only as a backdrop, cached.

Everything is one renderer over the schema; the difference between a math step, a triangle, and a plant is only the element `type`.

---

## 7. Verification — the trust layer

Our authored sims are "correct by construction." Generated lessons are not, so we add a gate. **A tutor that confidently teaches a wrong step is worse than no tutor.**

- **Math:** evaluate each step numerically / symbolically (arithmetic check, small CAS, or sandboxed code execution). Reject or regenerate a step that fails.
- **Science labels/facts:** ground against the retrieved NCERT source; flag labels not supported by the source.
- **Schema + layout:** validate JSON against the schema; reject off-canvas or overlapping elements.
- **Method fidelity:** prompt + few-shot the generator to use the textbook method and notation, not clever shortcuts a 12-year-old can't follow.

Generate the whole plan up front, verify it, *then* reveal step-by-step — so the board feels instant and the student watches it "think" during any latency.

---

## 8. Dynamic generation, per layer

The tension between "dynamic" and "correct/curated" dissolves when you generate at the right layer:

- **Text & equations** — fully generated per request; safe because checkable.
- **Procedural figures** — model emits parameters, code draws → infinitely dynamic, zero pre-drawing, correct by construction.
- **Domain scenes** — dynamic *selection* (embed the query, semantic-search the scene kit for the best base) + generated overlays; for the long tail, dynamic *assembly* from a library of trusted parts (sun, leaf, arrow, cell). Not dynamic art.
- **Cache grows the kit** — first ask generated + verified; repeats instant; light human review promotes cached lessons into the permanent library. The kit builds itself from real usage.

---

## 9. Reuse map — what we already have

This is mostly assembly, not green-field.

| Need | Existing EduAI asset |
|---|---|
| Point-and-narrate on one clock (glow + text + voice) | **`edu-coach.js` V5 engine** — already does exactly this |
| Parametric, correct figures | **The HTML sims** — already parametric figures with named controls |
| Step-by-step math solving | **The math agent** — seed of the "solve" stage |
| Voice output, incl. Kannada | **Existing TTS** (`keyConceptTts`) |
| Syllabus grounding (RAG) | **Concept content in the DB** (`ConceptRepository`, per chapter) |
| The lesson contract | **`window.__eduRound`** — the schema is the same family |
| Progressive animation assets | **The Animation workspace** |

**Genuinely new engineering:** the solver→verifier stage feeding the coach, the scene kit + retrieval, camera/OCR input, and voice input (STT). Everything else is generalizing parts we ship today.

---

## 10. Multimodal input

- **Photo** → vision/OCR extracts the problem; **confirm before teaching**.
- **Voice** → STT for talk-it-through; barge-in (interrupt the tutor mid-sentence). STT is the main net-new capability.
- **The student's own photo** → display on the board and **annotate on top of it** (circle the term they got wrong), Photomath-style.

---

## 11. Build phases

1. **Phase 1 — math, fully dynamic.** Solver → verifier → coach board, for arithmetic / fractions / simple algebra + procedural figures (number lines, bar models, graphs). Almost free given the math agent + sims. Add the camera entry point.
2. **Phase 2 — format-shift + narration.** The chips (Narrate / Show me / Simpler / Quiz me), reading-level slider, interest-based examples. Progressive handwriting rendering.
3. **Phase 3 — science scenes.** Seed ~15–20 base scenes + a parts library; retrieval + overlay; cache-grows-the-kit loop. Kannada label parity.
4. **Phase 4 — voice conversation.** STT + barge-in; talk-it-through mode; annotate-the-photo.

Full image-generation stays out of the critical path throughout — decoration only.

---

## 12. Open questions / risks

- **Long-tail science coverage** — how big must the scene kit + parts library be before retrieval+overlay feels complete? Start small, let the cache reveal gaps.
- **Latency budget** — generate-verify-then-reveal must feel instant; measure and, if needed, pre-generate for the current chapter.
- **Verification depth for word problems** — numeric checks are easy; multi-step reasoning verification is harder. Scope Phase 1 to checkable problem types.
- **Layout engine vs. model-placed coordinates** — prefer a layout engine; only let the model emit semantic order, not pixels.
- **Handwriting vs. clarity** — keep equations in LaTeX, handwriting for prose/labels only.

---

## References

- Google *Learn Your Way* — https://learnyourway.withgoogle.com/
- Studdy AI — https://studdyai.com/

*Companion docs: `COACH_SPEC_math_ch5..ch8.md` (the authored-round coaching model this generalizes).*
