"""Deterministic HTML/SVG renderer for validated whiteboard state."""

from __future__ import annotations

from html import escape
from typing import Any

from .models import UpsertCommand, WhiteboardObject, WhiteboardPatch, WhiteboardState


def _text(value: Any) -> str:
    return escape(str(value), quote=True)


def _number_line(props: dict[str, Any]) -> str:
    minimum = float(props["min"])
    maximum = float(props["max"])
    width, left, right, y = 620, 45, 575, 62

    def x_for(value: float) -> float:
        return left + ((value - minimum) / (maximum - minimum)) * (right - left)

    ticks = []
    span = maximum - minimum
    step = max(1.0, span / 10.0)
    cursor = minimum
    while cursor <= maximum + 1e-9 and len(ticks) <= 12:
        x = x_for(cursor)
        label = f"{cursor:g}"
        ticks.append(f'<line x1="{x:.1f}" y1="55" x2="{x:.1f}" y2="69"/><text x="{x:.1f}" y="88">{_text(label)}</text>')
        cursor += step

    markers = []
    for marker in props.get("markers", []):
        value = float(marker["value"])
        x = x_for(value)
        label = marker.get("label", f"{value:g}")
        markers.append(f'<circle cx="{x:.1f}" cy="{y}" r="7"/><text class="marker-label" x="{x:.1f}" y="37">{_text(label)}</text>')

    return f'''<svg class="diagram" viewBox="0 0 {width} 105" role="img" aria-label="Number line">
      <line class="axis" x1="{left}" y1="{y}" x2="{right}" y2="{y}"/>
      <path class="axis" d="M{right-10},{y-7} L{right},{y} L{right-10},{y+7}"/>
      {''.join(ticks)}{''.join(markers)}
    </svg>'''


def _geometry(props: dict[str, Any]) -> str:
    template = props.get("template_id")
    labels = [_text(item) for item in props.get("labels", [])]
    label = lambda index, default: labels[index] if index < len(labels) else default

    if template == "parallel_lines":
        body = f'''<line x1="70" y1="55" x2="550" y2="55"/><line x1="70" y1="145" x2="550" y2="145"/>
        <text x="45" y="60">{label(0, 'p')}</text><text x="45" y="150">{label(1, 'q')}</text>
        <path d="M285,48 l14,7 l-14,7"/><path d="M285,138 l14,7 l-14,7"/>'''
    elif template == "intersecting_lines":
        body = f'''<line x1="90" y1="35" x2="530" y2="170"/><line x1="95" y1="170" x2="525" y2="35"/>
        <circle cx="310" cy="102" r="5"/><text x="320" y="95">{label(0, 'O')}</text>'''
    elif template == "triangle_angles":
        body = f'''<polygon points="310,25 95,175 525,175"/><text x="304" y="20">{label(0, 'A')}</text>
        <text x="75" y="190">{label(1, 'B')}</text><text x="530" y="190">{label(2, 'C')}</text>'''
    elif template == "exterior_angle":
        body = f'''<polygon points="270,30 100,165 450,165"/><line x1="450" y1="165" x2="570" y2="165"/>
        <path d="M450,145 A42,42 0 0 1 490,165"/><text x="474" y="142">{label(0, 'exterior angle')}</text>'''
    else:
        body = f'''<polygon points="80,50 190,50 190,150 130,150 130,100 80,100"/>
        <polygon points="430,50 540,50 540,100 490,100 490,150 430,150"/>
        <text x="112" y="180">{label(0, 'Shape A')}</text><text x="462" y="180">{label(1, 'Shape B')}</text>'''

    return f'<svg class="diagram geometry" viewBox="0 0 620 210" role="img" aria-label="Geometry figure">{body}</svg>'


def _object_html(obj: WhiteboardObject, focused: set[str], new_ids: set[str]) -> str:
    classes = ["board-object", f"type-{obj.object_type_id}"]
    if obj.instance_id in focused:
        classes.append("focused")
    if obj.instance_id in new_ids:
        classes.append("new-object")
    props = obj.props

    if obj.object_type_id == "text_card":
        style = _text(props.get("style", "explanation"))
        body = f'<div class="note-style">{style.replace("_", " ")}</div><div>{_text(props.get("text", ""))}</div>'
    elif obj.object_type_id == "equation_stack":
        caption = props.get("caption")
        caption_html = f'<div class="caption">{_text(caption)}</div>' if caption else ""
        equations = "".join(f'<div class="equation">\\({_text(item)}\\)</div>' for item in props.get("equations", []))
        body = caption_html + equations
    elif obj.object_type_id == "answer_box":
        body = f'<div class="answer-label">Answer</div><div class="answer-text">{_text(props.get("text", ""))}</div>'
    elif obj.object_type_id == "number_line":
        body = _number_line(props)
    elif obj.object_type_id == "geometry_figure":
        body = _geometry(props)
    elif obj.object_type_id == "process_flow":
        orientation = "vertical" if props.get("orientation") == "vertical" else "horizontal"
        steps = []
        for index, step in enumerate(props.get("steps", [])):
            steps.append(f'<div class="flow-step">{_text(step)}</div>')
            if index < len(props.get("steps", [])) - 1:
                steps.append('<div class="flow-arrow">→</div>')
        body = f'<div class="process-flow {orientation}">{"".join(steps)}</div>'
    elif obj.object_type_id == "comparison_table":
        headers = "".join(f'<th>{_text(item)}</th>' for item in props.get("headers", []))
        rows = "".join('<tr>' + ''.join(f'<td>{_text(cell)}</td>' for cell in row) + '</tr>' for row in props.get("rows", []))
        body = f'<table><thead><tr>{headers}</tr></thead><tbody>{rows}</tbody></table>'
    else:
        body = '<div class="reserved">Scene assets are not enabled in this POC.</div>'

    return f'<section id="wb-{_text(obj.instance_id)}" class="{" ".join(classes)}" data-zone="{_text(obj.zone_id)}">{body}</section>'


def render_whiteboard_html(state: WhiteboardState, latest_patch: WhiteboardPatch | None = None) -> str:
    latest_patch = latest_patch or WhiteboardPatch()
    new_ids = {
        command.object.instance_id
        for command in latest_patch.commands
        if isinstance(command, UpsertCommand)
    }
    focused = set(state.focused_ids)
    zone_order = {"main": 0, "visual": 1, "summary": 2}
    objects = sorted(state.objects.values(), key=lambda item: (zone_order[item.zone_id], item.order, item.instance_id))
    content = "".join(_object_html(item, focused, new_ids) for item in objects)
    empty = '<div class="empty-board"><div class="empty-icon">✦</div><div>The board will build itself as the tutor explains.</div></div>'

    return f'''<!doctype html>
<html><head><meta charset="utf-8"/>
<script>window.MathJax={{tex:{{inlineMath:[["\\\\(","\\\\)"]]}},svg:{{fontCache:"global"}}}};</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
<style>
:root{{--ink:#183153;--muted:#667085;--paper:#fffdf7;--line:#d8d2c4;--accent:#6c63ff;--focus:#ffd166}}
*{{box-sizing:border-box}} body{{margin:0;background:#eef2f6;font-family:Inter,ui-sans-serif,system-ui;color:var(--ink)}}
.board{{min-height:640px;padding:22px;background-color:var(--paper);background-image:linear-gradient(#e8edf2 1px,transparent 1px),linear-gradient(90deg,#e8edf2 1px,transparent 1px);background-size:24px 24px;border:1px solid #d0d5dd;border-radius:18px;box-shadow:0 16px 40px rgba(24,49,83,.09);overflow:hidden}}
.board-header{{display:flex;justify-content:space-between;align-items:center;margin-bottom:16px;padding-bottom:10px;border-bottom:2px solid var(--ink)}}
.board-title{{font-weight:800;font-size:20px}} .revision{{font-size:12px;color:var(--muted)}}
.board-content{{display:grid;grid-template-columns:1fr;gap:14px}}
.board-object{{position:relative;background:rgba(255,255,255,.92);border:1px solid var(--line);border-radius:14px;padding:16px;box-shadow:0 4px 12px rgba(24,49,83,.06);transition:.25s ease}}
.board-object.focused{{border-color:#e2a900;box-shadow:0 0 0 4px rgba(255,209,102,.38),0 8px 18px rgba(24,49,83,.10)}}
.new-object{{animation:writeIn .48s ease-out both}} @keyframes writeIn{{from{{opacity:0;transform:translateY(10px);clip-path:inset(0 100% 0 0)}}to{{opacity:1;transform:none;clip-path:inset(0)}}}}
.note-style,.answer-label{{font-size:11px;letter-spacing:.09em;text-transform:uppercase;color:var(--accent);font-weight:800;margin-bottom:7px}}
.type-text_card{{font-family:"Segoe Print","Comic Sans MS",cursive;font-size:17px;line-height:1.55}}
.equation{{font-size:23px;padding:6px 0;border-bottom:1px dashed #e4dfd3}} .equation:last-child{{border-bottom:0}} .caption{{font-size:13px;color:var(--muted);margin-bottom:7px}}
.type-answer_box{{border:2px solid #36a269;background:#eefbf3}} .answer-text{{font-size:21px;font-weight:800}}
.diagram{{width:100%;max-height:235px}} .diagram line,.diagram polygon,.diagram path{{stroke:var(--ink);stroke-width:3;fill:none;stroke-linecap:round;stroke-linejoin:round}} .diagram circle{{fill:var(--accent);stroke:white;stroke-width:2}} .diagram text{{font-size:13px;text-anchor:middle;fill:var(--ink);stroke:none}} .diagram .marker-label{{font-weight:700;fill:var(--accent)}}
.process-flow{{display:flex;align-items:center;justify-content:center;gap:10px;flex-wrap:wrap}} .process-flow.vertical{{flex-direction:column}} .process-flow.vertical .flow-arrow{{transform:rotate(90deg)}}
.flow-step{{background:#eef0ff;border:1px solid #c9c6ff;border-radius:12px;padding:11px 14px;font-weight:650;text-align:center;max-width:190px}} .flow-arrow{{font-size:25px;color:var(--accent);font-weight:900}}
table{{width:100%;border-collapse:collapse;background:white}} th,td{{padding:9px 10px;border:1px solid #d8dee8;text-align:left}} th{{background:#eef0ff}}
.empty-board{{min-height:500px;display:flex;flex-direction:column;align-items:center;justify-content:center;color:var(--muted);text-align:center;gap:10px}} .empty-icon{{font-size:42px;color:var(--accent)}}
@media(max-width:620px){{.board{{padding:14px}}.equation{{font-size:19px}}.flow-arrow{{transform:rotate(90deg)}}}}
@media(prefers-reduced-motion:reduce){{.new-object{{animation:none}}*{{scroll-behavior:auto!important;transition:none!important}}}}
</style></head><body>
<main class="board"><header class="board-header"><div class="board-title">Live Whiteboard</div><div class="revision">revision {state.revision}</div></header>
<div class="board-content">{content or empty}</div></main>
</body></html>'''
