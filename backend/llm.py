"""Optional language / vision model for the chat and for sizing products from a photo.

Off unless an API key is set (WORLDCRAFT_LLM_API_KEY, or ANTHROPIC_API_KEY). Everything works without
it: the chat's built-in parser handles the usual commands, and product sizes come from what you type
or from typical sizes. With it:
  - chat sentences the parser doesn't understand ("make the room feel warmer", "put the lamp where it
    lights the bed") are planned by the model, which can only answer by calling the same checked edits;
  - a product photo with no size or name gets the model's estimate of what it is and how big it is.

Uses the Anthropic Messages API over plain HTTPS (no extra Python package).
"""
from __future__ import annotations

import base64
import json
import logging
import re
import urllib.request

from . import config

log = logging.getLogger("worldcraft.llm")

TOOLS = [
    {"name": "recolor", "description": "Paint objects one colour (their light and shade are kept), or give them back their own colours.",
     "input_schema": {"type": "object", "properties": {
         "objects": {"type": "array", "items": {"type": "string"}, "description": "object ids, e.g. obj_03"},
         "color": {"type": "string", "description": "#rrggbb, or 'original' for the scanned colours"}},
         "required": ["objects", "color"]}},
    {"name": "move_next_to", "description": "Move an object onto the floor (or the same surface) right beside another one.",
     "input_schema": {"type": "object", "properties": {"object": {"type": "string"}, "target": {"type": "string"}},
                      "required": ["object", "target"]}},
    {"name": "place_on", "description": "Stand an object on top of another (a table, cabinet, shelf…).",
     "input_schema": {"type": "object", "properties": {"object": {"type": "string"}, "target": {"type": "string"}},
                      "required": ["object", "target"]}},
    {"name": "move_to_center", "description": "Move an object to the free space nearest the middle of the room.",
     "input_schema": {"type": "object", "properties": {"object": {"type": "string"}}, "required": ["object"]}},
    {"name": "move_against_wall", "description": "Push an object back against the nearest wall.",
     "input_schema": {"type": "object", "properties": {"object": {"type": "string"}}, "required": ["object"]}},
    {"name": "nudge", "description": "Slide an object as seen from the user's camera.",
     "input_schema": {"type": "object", "properties": {
         "object": {"type": "string"}, "direction": {"type": "string", "enum": ["left", "right", "forward", "back"]},
         "meters": {"type": "number"}}, "required": ["object", "direction"]}},
    {"name": "rotate", "description": "Turn an object in place. Positive = right (clockwise seen from above).",
     "input_schema": {"type": "object", "properties": {"object": {"type": "string"}, "degrees": {"type": "number"}},
                      "required": ["object", "degrees"]}},
    {"name": "swap", "description": "Swap the places of two objects.",
     "input_schema": {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}, "required": ["a", "b"]}},
    {"name": "remove", "description": "Remove an object from the room (undo brings it back).",
     "input_schema": {"type": "object", "properties": {"object": {"type": "string"}}, "required": ["object"]}},
    {"name": "undo", "description": "Undo the last edits.",
     "input_schema": {"type": "object", "properties": {"steps": {"type": "integer"}}}},
    {"name": "reset_layout", "description": "Put every object back where it was scanned, in its own colours.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "open_add_furniture", "description": "The user wants new furniture: open the dialog to upload a product photo.",
     "input_schema": {"type": "object", "properties": {"kind": {"type": "string"}}}},
]


def available() -> bool:
    return bool(config.LLM_API_KEY) and config.LLM != "off"


def model_name() -> str:
    return config.LLM_MODEL


def _call(body: dict) -> dict:
    req = urllib.request.Request(config.LLM_URL, data=json.dumps(body).encode("utf-8"), method="POST", headers={
        "x-api-key": config.LLM_API_KEY, "anthropic-version": "2023-06-01", "content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=config.LLM_TIMEOUT) as r:
        return json.loads(r.read().decode("utf-8"))


def _scene_text(scene, selected):
    rel = {}
    for r in scene.get("relationships", []):
        if r["predicate"] in ("on", "against"):
            rel.setdefault(r["subject"], []).append(f"{r['predicate']} {r['object']}")
    rows = []
    for o in scene["objects"]:
        c = (o.get("appearance") or {}).get("color") or o.get("color")
        rows.append(f"- {o['id']}: {o.get('label') or o['shape_hint']}; size {o['size'][0]:.2f}×{o['size'][2]:.2f}×"
                    f"{o['size'][1]:.2f} m (w×d×h); at x={o['center'][0]:.2f} z={o['center'][2]:.2f}; colour {c}; "
                    + ", ".join(rel.get(o["id"], [])))
    r = scene.get("room") or {}
    return (f"Room {r.get('width')} × {r.get('depth')} × {r.get('height')} m. Selected: {selected or 'nothing'}.\n"
            + "\n".join(rows))


def plan(message: str, scene: dict, selected: str | None, camera: dict | None):
    """[(tool name, args)], reply text."""
    system = ("You edit a 3D scan of a real room for its owner. Do what they ask by calling the tools; every move "
              "is checked against walls and other furniture, so just pick the edit that best matches. Use object "
              "ids from the list. 'it'/'this' means the selected object. Colours must be #rrggbb. If the request "
              "can't be done with these tools (e.g. resizing, new walls), say so in one sentence. Keep replies short.")
    out = _call({"model": config.LLM_MODEL, "max_tokens": 600, "system": system, "tools": TOOLS,
                 "messages": [{"role": "user", "content": _scene_text(scene, selected) + "\n\nRequest: " + message}]})
    acts, texts = [], []
    for block in out.get("content", []):
        if block.get("type") == "tool_use":
            acts.append((block["name"], block.get("input") or {}))
        elif block.get("type") == "text":
            texts.append(block["text"])
    return acts, " ".join(texts).strip()


def estimate_product(jpeg: bytes, name: str | None):
    """{"label", "kind", "width_m", "depth_m", "height_m"} from a product photo, or None."""
    if not available():
        return None
    prompt = ("This is a furniture product photo" + (f" ('{name}')" if name else "") + ". Reply with JSON only: "
              '{"label": short name, "kind": one of chair, armchair, sofa, bed, table, coffee table, side table, '
              'desk, wardrobe, bookshelf, cabinet, tv unit, lamp, plant, stool, mirror, other, "width_m": number, '
              '"depth_m": number, "height_m": number} with typical real-world dimensions for this product.')
    out = _call({"model": config.LLM_MODEL, "max_tokens": 300, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(jpeg).decode()}},
        {"type": "text", "text": prompt}]}]})
    text = " ".join(b.get("text", "") for b in out.get("content", []) if b.get("type") == "text")
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    g = json.loads(m.group(0))
    for k in ("width_m", "depth_m", "height_m"):
        try:
            v = float(g.get(k))
            g[k] = v if 0.02 < v < 4 else None
        except (TypeError, ValueError):
            g[k] = None
    log.info("Vision estimate: %s", g)
    return g
