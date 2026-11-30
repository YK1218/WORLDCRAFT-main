"""Talk to the room: "make the bed navy", "put the kettle on the chowki", "move the chair next to the
wardrobe", "turn it 90°", "remove #16", "undo".

Every command becomes one of a few edits (recolour, move, turn, remove, undo, reset) and every move
goes through the same placement rules as dragging, so the chat can never put something through a
wall or into another object. Things are found by name ("the wardrobe", "almirah", "the red stool"),
by number ("#3"), or "it / this" (the selected object, else the one you talked about last).
Directions ("move it left 20 cm") are seen from where the viewer's camera is looking.

A built-in parser handles all of this offline and instantly. If WORLDCRAFT_LLM is set up (see llm.py),
sentences the parser doesn't understand go to the language model, which can only answer by calling
the same edits, so its changes are checked exactly like the parser's.
"""
from __future__ import annotations

import math
import re

import numpy as np

from . import appearance, objects as objmod, scene_edit
from .product import KINDS, _room_rect, kind_from_text

CTX: dict[str, dict] = {}   # per scan: the objects talked about last

SYN = {
    "wardrobe": {"almirah", "cupboard", "closet", "armoire"},
    "bed": {"cot"},
    "bookshelf": {"shelf", "bookcase", "book shelf", "books"},
    "chowki": {"stool", "red stool", "low table", "pooja table", "chauki"},
    "stool": {"chowki"},
    "drawers": {"drawer unit", "plastic drawer"},
    "cabinet": {"black drawers", "black cabinet", "drawer"},
    "box": {"plastic box", "container", "storage"},
    "jar": {"water can", "water bottle", "bottle", "can"},
    "rack": {"metal rack", "newspaper rack"},
    "suitcase": {"luggage", "trolley", "trolley bag", "bag"},
    "kettle": {"jug"},
    "lamp": {"light", "floor lamp"},
    "sofa": {"couch", "settee"},
    "armchair": {"chair"},
    "printer": set(),
    "desk": {"table"},
}
VERB_START = r"(?:make|paint|colou?r|change|turn|set|move|put|place|push|shift|slide|bring|rotate|spin|remove|delete|" \
             r"undo|reset|swap|add|get|throw|take|dye|recolou?r)"
DIRS = {"left": "left", "right": "right", "forward": "fwd", "forwards": "fwd", "ahead": "fwd", "away": "fwd",
        "further": "fwd", "farther": "fwd", "back": "back", "backward": "back", "backwards": "back",
        "closer": "back", "nearer": "back", "toward me": "back", "towards me": "back", "away from me": "fwd"}
NUMWORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
            "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "forty five": 45,
            "forty-five": 45, "forty": 40, "fifty": 50, "sixty": 60, "ninety": 90}
HELP = ("Try: “make the bed navy blue”, “paint this walnut”, “put the kettle on the chowki”, "
        "“move the chair next to the wardrobe”, “move it left 20 cm”, “turn the table 90°”, "
        "“swap the rack and the cabinet”, “remove #16”, “undo”, “reset”. "
        "To add furniture, press + Add furniture and drop in a product photo.")


def _name(scene, oid):
    o = next((x for x in scene["objects"] if x["id"] == oid), None)
    if o is None:
        return oid
    return f"#{scene_edit._num(oid)} {o.get('label') or o['shape_hint'].split(' (')[0]}"


def _names(scene, ids):
    ns = [_name(scene, i) for i in ids]
    return ns[0] if len(ns) == 1 else ", ".join(ns[:-1]) + " and " + ns[-1]


# ------------------------------------------------------------------ finding objects in a sentence

def _phrases(o):
    label = (o.get("label") or o["shape_hint"].split(" (")[0]).lower()
    main = re.sub(r"\(.*?\)", " ", label).strip()
    out = {main} | {p.strip() for p in re.findall(r"\((.*?)\)", label)}
    for p in list(out):
        words = p.split()
        if words:
            out.add(words[-1])
            if len(words) > 2:
                out.add(" ".join(words[-2:]))
    for p in list(out):
        out |= SYN.get(p, set())
    k = (o.get("product") or {}).get("kind")
    if k:
        out.add(k)
    for p in list(out):
        out.add(p[:-1] if p.endswith("s") and len(p) > 3 else p + "s")
    return {p for p in out if len(p) > 1 and p not in ("the", "s")}


def find_objects(text, scene, selected=None, last=None):
    """(ids, ambiguous, spans). ambiguous: [(phrase, [ids])] when a name fits several objects."""
    t = text.lower()
    ids, spans, ambiguous = [], [], []
    for m in re.finditer(r"(?:#|\bnumber\s+|\bobject\s+|\bitem\s+|\bno\.?\s*)(\d{1,3})\b", t):
        oid = f"obj_{int(m.group(1)):02d}"
        if any(o["id"] == oid for o in scene["objects"]):
            ids.append(oid)
            spans.append(m.span())
    if re.search(r"\b(everything|all (the )?(objects|furniture|things))\b", t):
        return [o["id"] for o in scene["objects"]], [], [(0, len(t))]
    hits = []
    for o in scene["objects"]:
        for p in _phrases(o):
            for m in re.finditer(r"(?<![a-z])" + re.escape(p) + r"(?![a-z])", t):
                hits.append((m.start(), m.end(), o["id"]))
    hits.sort(key=lambda h: -(h[1] - h[0]))
    taken = list(spans)
    groups: dict[tuple, list] = {}
    for s, e, oid in hits:
        if any(not (e <= a or s >= b) for a, b in taken if (a, b) not in groups):
            continue
        key = (s, e)
        if key in groups:
            if oid not in groups[key]:
                groups[key].append(oid)
            continue
        if any(not (e <= a or s >= b) for a, b in groups):
            continue
        groups[key] = [oid]
    for (s, e), cand in sorted(groups.items()):
        spans.append((s, e))
        if len(cand) == 1:
            ids.append(cand[0])
        elif re.search(r"\b(both|all|every)\b", t):
            ids += cand
        elif selected in cand:
            ids.append(selected)
        elif last and any(c in last for c in cand):
            ids += [c for c in cand if c in last][:1]
        else:
            ambiguous.append((t[s:e], cand))
    if not ids and not ambiguous and re.search(r"\b(it|this|that|these|those|them|selected|this one|that one|one)\b", t):
        if selected:
            ids = [selected]
        elif last:
            ids = list(last)
    out = []
    for i in ids:
        if i not in out:
            out.append(i)
    return out, ambiguous, spans


def _paint_color(rest, spans):
    """The colour to paint with: the last colour word that isn't describing an object
    ("paint the blue chair red" -> red; "turn the steel almirah 90°" -> none)."""
    found, t = [], rest
    for _ in range(5):
        c, sp = appearance.find_color(t)
        if c is None:
            break
        found.append((c, sp))
        t = t[:sp[0]] + " " * (sp[1] - sp[0]) + t[sp[1]:]
    keep = []
    for c, (a, b) in found:
        nxt = rest[b:b + 3]
        describes = any(0 <= s - b <= 2 for s, _ in spans) and nxt.strip() == ""
        if not describes:
            keep.append((a, c))
    return max(keep)[1] if keep else None


def _mask(text, spans):
    t = list(text)
    for a, b in spans:
        for k in range(a, min(b, len(t))):
            t[k] = " "
    return "".join(t)


def _distance(t):
    m = re.search(r"(\d+(?:\.\d+)?)\s*(cm|centimet\w*|mm|millimet\w*|m\b|met(?:er|re)s?\b|ft\b|feet|foot|in\b|inch\w*)", t)
    if not m:
        if re.search(r"\b(a (little )?bit|slightly|a little|a touch)\b", t):
            return 0.15
        if re.search(r"\b(a lot|far|much)\b", t):
            return 0.6
        return 0.3
    v, u = float(m.group(1)), m.group(2)
    if u.startswith("cm") or u.startswith("centi"):
        return v / 100
    if u.startswith("mm") or u.startswith("milli"):
        return v / 1000
    if u in ("ft", "feet", "foot"):
        return v * 0.3048
    if u.startswith("in"):
        return v * 0.0254
    return v


def _degrees(t):
    tt = t
    for w, n in NUMWORDS.items():
        tt = re.sub(rf"\b{w}\b", str(n), tt)
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:°|deg|degrees?)?", tt)
    if re.search(r"\b(around|round|180|half)\b", tt) and not m:
        deg = 180.0
    elif m and not re.search(r"\b(cm|mm|m|metres?|meters?)\b", tt[m.end():m.end() + 8]):
        deg = float(m.group(1))
    elif re.search(r"\bquarter\b", tt):
        deg = 90.0
    elif re.search(r"\b(a (little )?bit|slightly|a touch)\b", tt):
        deg = 15.0
    else:
        deg = 90.0
    if re.search(r"\b(left|anti-?clockwise|counter-?clockwise)\b", tt):
        deg = -abs(deg)
    return deg


# ------------------------------------------------------------------ edits

def _obj(scene, oid):
    return next(o for o in scene["objects"] if o["id"] == oid)


def _try(scene, oid, cands, note):
    """First valid (anchor, rotation) of the candidates; applies it. Returns (ok, reason)."""
    reason = None
    for anchor, rot in cands:
        moves = scene_edit.group_moves(scene, oid, anchor, rot)
        why = scene_edit.check(scene, moves)
        if not why:
            scene_edit.apply(scene, moves, note)
            return True, None
        reason = reason or next(iter(why.values()))
    return False, reason


def _extent(o, rot):
    fp = np.array(scene_edit.posed(o, [0.0, 0.0, 0.0], rot)["footprint"])
    return fp.min(0), fp.max(0)


def do_recolor(scene, ids, color):
    if color == "original":
        res = scene_edit.set_color(scene, ids, None, "recolor (chat)")
        return f"{_names(scene, ids)} back in {'its' if len(ids) == 1 else 'their'} own colours." if res["changed"] \
            else f"{_names(scene, ids)} already {'has its' if len(ids) == 1 else 'have their'} own colours."
    scene_edit.set_color(scene, ids, color, "recolor (chat)")
    return f"Painted {_names(scene, ids)} {appearance.describe(color)} ({color})."


def do_place_on(scene, oid, target):
    o, s = _obj(scene, oid), _obj(scene, target)
    if target == oid or target in scene_edit.riders(scene, oid):
        return False, f"{_name(scene, oid)} can't stand on itself or on something standing on it."
    rot = o["placement"].get("rotation_deg", 0.0)
    cx, cz = s["center"][0], s["center"][2]
    cands = []
    for r in (rot, rot + 90):
        for dx in (0, -0.1, 0.1, -0.2, 0.2):
            for dz in (0, -0.1, 0.1, -0.2, 0.2):
                cands.append(([cx + dx, s["top"], cz + dz], r))
    ok, why = _try(scene, oid, cands, "place on (chat)")
    return ok, (f"Put {_name(scene, oid)} on {_name(scene, target)}." if ok
                else f"Can't put {_name(scene, oid)} on {_name(scene, target)}: {why}.")


def do_next_to(scene, oid, target, camera=None):
    o, s = _obj(scene, oid), _obj(scene, target)
    rot = o["placement"].get("rotation_deg", 0.0)
    sf = np.array(s["footprint"])
    slo, shi = sf.min(0), sf.max(0)
    cur = np.array([o["placement"]["anchor"][0], o["placement"]["anchor"][2]])
    y = s["bottom"]
    gap = 0.03
    cands = []
    for r in (rot, rot + 90):
        lo, hi = _extent(o, r)
        for side in ("-x", "+x", "-z", "+z"):
            if side in ("-x", "+x"):
                x = slo[0] - gap - hi[0] if side == "-x" else shi[0] + gap - lo[0]
                for z in np.arange(slo[1] - hi[1] + 0.05, shi[1] - lo[1] - 0.05 + 1e-6, 0.05):
                    cands.append((x, z, r))
            else:
                z = slo[1] - gap - hi[1] if side == "-z" else shi[1] + gap - lo[1]
                for x in np.arange(slo[0] - hi[0] + 0.05, shi[0] - lo[0] - 0.05 + 1e-6, 0.05):
                    cands.append((x, z, r))
    sc = np.array([(s["center"][0]), s["center"][2]])
    cands.sort(key=lambda c: math.hypot(c[0] - cur[0], c[1] - cur[1]) + 0.5 * math.hypot(c[0] - sc[0], c[1] - sc[1])
               + (0.25 if c[2] != rot else 0))
    ok, why = _try(scene, oid, [([x, y, z], r) for x, z, r in cands[:600]], "next to (chat)")
    return ok, (f"Moved {_name(scene, oid)} next to {_name(scene, target)}." if ok
                else f"No free spot next to {_name(scene, target)} for {_name(scene, oid)} ({why}).")


def do_center(scene, oid):
    o = _obj(scene, oid)
    x0, x1, z0, z1, _ = _room_rect(scene)
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    rot = o["placement"].get("rotation_deg", 0.0)
    pts = sorted(((cx + dx, cz + dz) for dx in np.arange(-1.5, 1.51, 0.05) for dz in np.arange(-1.5, 1.51, 0.05)),
                 key=lambda p: math.hypot(p[0] - cx, p[1] - cz))
    ok, why = _try(scene, oid, [([x, 0.0, z], r) for x, z in pts[:900] for r in (rot, rot + 90)], "centre (chat)")
    return ok, (f"Moved {_name(scene, oid)} to the middle of the room." if ok
                else f"Couldn't find space in the middle for {_name(scene, oid)} ({why}).")


def do_against_wall(scene, oid):
    o = _obj(scene, oid)
    walls = objmod.walls_from_structure(scene.get("structure"))
    if not walls:
        return False, "This scan has no walls to push against."
    fp = np.array(o["footprint"])
    P3 = np.column_stack([fp[:, 0], np.zeros(len(fp)), fp[:, 1]])
    best = min(walls, key=lambda w: -objmod._wall_dist(P3, w).max())
    gapnow = -float(objmod._wall_dist(P3, best).max())
    step = gapnow - 0.02
    a = list(o["placement"]["anchor"])
    k = best["axis"]
    rot = o["placement"].get("rotation_deg", 0.0)
    cands = []
    for slide in (0, 0.1, -0.1, 0.2, -0.2, 0.3, -0.3):
        b = list(a)
        b[k] += best["sign"] * step
        b[2 - k] += slide
        cands.append((b, rot))
    ok, why = _try(scene, oid, cands, "against wall (chat)")
    return ok, (f"Pushed {_name(scene, oid)} against {best['id'].replace('_', ' ')}." if ok
                else f"Can't push {_name(scene, oid)} against the wall: {why}.")


def do_nudge(scene, oid, direction, dist, camera=None):
    o = _obj(scene, oid)
    f = np.array([0.0, -1.0])
    if camera and camera.get("forward"):
        fw = camera["forward"]
        v = np.array([fw[0], fw[2]], float)
        if np.linalg.norm(v) > 1e-6:
            f = v / np.linalg.norm(v)
    right = np.array([-f[1], f[0]])
    vec = {"left": -right, "right": right, "fwd": f, "back": -f}[direction]
    a = o["placement"]["anchor"]
    rot = o["placement"].get("rotation_deg", 0.0)
    for k in (1.0, 0.75, 0.5, 0.25):
        d = dist * k
        anchor = [a[0] + vec[0] * d, a[1], a[2] + vec[1] * d]
        moves = scene_edit.group_moves(scene, oid, anchor, rot)
        why = scene_edit.check(scene, moves)
        if not why:
            scene_edit.apply(scene, moves, "nudge (chat)")
            word = {"left": "left", "right": "right", "fwd": "away from you", "back": "towards you"}[direction]
            extra = "" if k == 1.0 else f" (only {d * 100:.0f} cm fit)"
            return True, f"Moved {_name(scene, oid)} {d * 100:.0f} cm {word}{extra}."
        reason = next(iter(why.values()))
    return False, f"Can't move {_name(scene, oid)} that way: {reason}."


def do_rotate(scene, oid, deg):
    o = _obj(scene, oid)
    rot = o["placement"].get("rotation_deg", 0.0) + deg
    ok, why = _try(scene, oid, [(o["placement"]["anchor"], rot)], "turn (chat)")
    return ok, (f"Turned {_name(scene, oid)} {abs(deg):.0f}° {'right' if deg > 0 else 'left'}." if ok
                else f"Can't turn {_name(scene, oid)} there: {why}. Move it into open space first.")


def do_swap(scene, a, b):
    oa, ob = _obj(scene, a), _obj(scene, b)
    pa, pb = oa["placement"], ob["placement"]
    ya, yb = oa["bottom"] - pa["anchor"][1], ob["bottom"] - pb["anchor"][1]
    ma = scene_edit.group_moves(scene, a, [pb["anchor"][0], pb["anchor"][1] + yb - ya, pb["anchor"][2]], pa.get("rotation_deg", 0))
    mb = scene_edit.group_moves(scene, b, [pa["anchor"][0], pa["anchor"][1] + ya - yb, pa["anchor"][2]], pb.get("rotation_deg", 0))
    moves = {m["id"]: m for m in ma + mb}
    first = None
    for rot_a in (0, 90):
        trial = list(moves.values())
        if rot_a:
            trial = [dict(m, rotation_deg=m["rotation_deg"] + 90) if m["id"] in (a, b) else m for m in trial]
        why = scene_edit.check(scene, trial)
        if not why:
            scene_edit.apply(scene, trial, "swap (chat)")
            return True, f"Swapped {_name(scene, a)} and {_name(scene, b)}."
        first = first or why
    k, v = next(iter(first.items()))
    return False, f"They don't fit in each other's places ({_name(scene, k)}: {v})."


# ------------------------------------------------------------------ one sentence

def _clauses(text):
    parts = re.split(r"\s*(?:;|\band then\b|\bthen\b|(?<=[a-z0-9°])\.\s+)\s*", text.strip())
    out = []
    for p in parts:
        sub = re.split(rf"\s+(?:and|,)\s+(?={VERB_START}\b)", p)
        out += [s for s in sub if s.strip()]
    return out


def handle(scene: dict, sid: str, message: str, selected: str | None = None, camera: dict | None = None,
           llm=None) -> dict:
    """Run one chat message on the scene (edits it in place). Returns {"reply", "changed", "focus",
    "open_upload", "source"}."""
    ctx = CTX.setdefault(sid, {"last": []})
    replies, changed, focus, upload, unknown = [], False, None, None, []
    for clause in _clauses(message):
        r = _clause(scene, clause, selected, camera, ctx)
        if r is None:
            unknown.append(clause)
            continue
        text, ch, fc, up = r
        replies.append(text)
        changed |= ch
        focus = fc or focus
        upload = up or upload
    source = "parser"
    if unknown and llm is not None and llm.available():
        try:
            acts, text = llm.plan(" ".join(unknown), scene, selected, camera)
            source = f"parser + {llm.model_name()}"
            for name, args in acts:
                r = run_tool(scene, name, args, camera, ctx)
                if r:
                    replies.append(r[0])
                    changed |= r[1]
                    focus = r[2] or focus
                    upload = r[3] or upload
            if text and not acts:
                replies.append(text)
            unknown = []
        except Exception as exc:  # network, key, quota …
            replies.append(f"(The language model couldn't be reached: {exc}.)")
    if unknown:
        replies.append(f"I didn't understand “{unknown[0]}”. " + HELP)
    return {"reply": " ".join(replies) or HELP, "changed": changed, "focus": focus, "open_upload": upload,
            "source": source}


def _remember(ctx, ids):
    if ids:
        ctx["last"] = list(ids)


def _clause(scene, c, selected, camera, ctx):
    t = c.lower().strip().rstrip("?!. ")
    t = t.replace("colour", "color")
    last = ctx.get("last")
    if re.match(r"^(undo|go back|revert|oops|undo that|undo it|take that back)\b", t):
        m = re.search(r"\b(\d+|two|three|four|five)\b", t)
        n = int(NUMWORDS.get(m.group(1), m.group(1))) if m else 1
        k = 0
        for _ in range(n):
            if not scene.get("edits"):
                break
            scene_edit.undo(scene)
            k += 1
        return (f"Undid the last {'change' if k == 1 else f'{k} changes'}." if k else "Nothing to undo."), k > 0, None, None
    if (re.search(r"\breset\b|\bput everything back\b|\bstart over\b|\brestore (the )?(room|layout)\b", t)
            and "color" not in t):
        n = len(scene.get("edits", []))
        scene_edit.reset(scene)
        ch = len(scene.get("edits", [])) > n
        return ("Everything is back where it was scanned, in its own colours." if ch else "Nothing to reset."), ch, None, None
    if re.match(r"^(help|what can you do|how does this work|commands|hi|hello|hey)\b", t):
        return HELP, False, None, None
    if re.search(r"\b(list|what('?s| is) (in )?(here|the room|there)|which (objects|things)|show (me )?(the )?objects)\b", t):
        rows = [_name(scene, o["id"]) + (f" ({o['appearance']['color']})" if o.get("appearance") else "")
                for o in scene["objects"]]
        return "In the room: " + "; ".join(rows) + ".", False, None, None
    if re.search(r"\b(add|insert|bring in|i want a|i need a|get me a|buy)\b", t) and not re.search(r"\b(to|on|next)\b.*#\d", t):
        k = kind_from_text(t)
        ids, _, _ = find_objects(t, scene)
        if not ids or k:
            return ("Drop a photo or screenshot of the " + (k or "product") + " into the dialog that just opened "
                    "(you can paste it with Ctrl+V). Add its size from the product page if you have it."), False, None, \
                {"kind": k or "auto"}
    ids, amb, spans = find_objects(t, scene, selected, last)
    if amb:
        p, cand = amb[0]
        return f"Which {p}: " + " or ".join(_name(scene, i) for i in cand) + "?", False, None, None

    # colour back to the scanned one ("reset the colour of the bed", "remove the colour")
    if re.search(r"\b(reset|restore|remove|undo|clear)\b.{0,12}\bcolor", t):
        if not ids:
            return "Which object? Click it first, or name it.", False, None, None
        msg = do_recolor(scene, ids, "original")
        _remember(ctx, ids)
        return msg, True, ids[0], None

    # remove
    if re.search(r"\b(remove|delete|get rid of|throw (out|away)|take (it )?out|discard)\b", t):
        if not ids:
            return "Remove what? Select it, or name it (“remove #16”).", False, None, None
        done, msgs = [], []
        for oid in ids:
            nm = _name(scene, oid)
            why = scene_edit.delete_object(scene, oid)
            (msgs.append(f"Can't remove {nm}: {why}") if why else done.append(nm))
        if done:
            msgs.insert(0, f"Removed {', '.join(done)} (say “undo” to bring {'it' if len(done) == 1 else 'them'} back).")
        ctx["last"] = []
        return " ".join(msgs), bool(done), None, None

    # colour
    rest = _mask(t, spans)
    color = _paint_color(rest, spans)
    rel = re.search(r"\b(darker|lighter|brighter|deeper|paler)\b", rest)
    paint_verb = re.search(r"\b(paint|color|make|change|turn|set|recolor|dye|switch|do)\b", t)
    if (color or rel) and (paint_verb or color) and not re.search(r"\b(move|put|place|push|shift|slide)\b", t):
        if not ids:
            return "Which object? Click it first, or name it (“make the bed navy”).", False, None, None
        if color is None:
            amt = 0.25 if rel.group(1) in ("lighter", "brighter", "paler") else -0.25
            msgs = []
            for oid in ids:
                o = _obj(scene, oid)
                base = appearance.current(o) or o.get("color") or "#888888"
                msgs.append(do_recolor(scene, [oid], appearance.shade(base, amt)))
            _remember(ctx, ids)
            return " ".join(msgs), True, ids[0], None
        msg = do_recolor(scene, ids, color)
        _remember(ctx, ids)
        return msg, True, ids[0], None

    # turn
    if re.search(r"\b(rotate|turn|spin)\b", t):
        if not ids:
            return "Turn what? Select it or name it.", False, None, None
        deg = _degrees(_mask(t, spans))
        msgs, ch = [], False
        for oid in ids:
            ok, m = do_rotate(scene, oid, deg)
            msgs.append(m)
            ch |= ok
        _remember(ctx, ids)
        return " ".join(msgs), ch, ids[0], None

    # swap
    if re.search(r"\b(swap|switch places|exchange|trade places)\b", t):
        if len(ids) != 2:
            return "Swap which two? e.g. “swap the rack and the cabinet”.", False, None, None
        ok, m = do_swap(scene, ids[0], ids[1])
        _remember(ctx, ids)
        return m, ok, ids[0], None

    # move
    if re.search(r"\b(move|put|place|push|shift|slide|bring|keep|set)\b", t) or re.search(r"\b(next to|beside|on top of|onto)\b", t):
        rel_m = re.search(r"\b(on top of|onto|next to|beside|besides|near|close to|by|alongside|adjacent to|in front of|on)\b", t)
        if rel_m is not None and not (rel_m.group(1) == "by" and re.search(r"\bby\s+\d", t)):
            before, after = t[:rel_m.start()], t[rel_m.end():]
            subj, amb1, _ = find_objects(before, scene, selected, last)
            targ, amb2, _ = find_objects(after, scene, None, None)
            if amb2:
                p, cand = amb2[0]
                return f"Which {p}: " + " or ".join(_name(scene, i) for i in cand) + "?", False, None, None
            if not subj:
                subj = [selected] if selected else list(last or [])
            subj = [s for s in subj if s not in targ]
            if subj and targ:
                oid, target = subj[0], targ[0]
                if rel_m.group(1) in ("on top of", "onto", "on"):
                    ok, m = do_place_on(scene, oid, target)
                else:
                    ok, m = do_next_to(scene, oid, target, camera)
                _remember(ctx, [oid])
                return m, ok, oid, None
            if subj and re.search(r"\b(middle|centre|center)\b", after):
                ok, m = do_center(scene, subj[0])
                _remember(ctx, subj[:1])
                return m, ok, subj[0], None
        if not ids:
            return "Move what? Select it, or name it (“move the chair left”).", False, None, None
        oid = ids[0]
        if re.search(r"\b(middle|centre|center)\b", t):
            ok, m = do_center(scene, oid)
        elif re.search(r"\bagainst (the |a )?wall\b|\bto the wall\b", t):
            ok, m = do_against_wall(scene, oid)
        else:
            dkey = None
            for w in sorted(DIRS, key=len, reverse=True):
                if re.search(rf"\b{w}\b", t):
                    dkey = DIRS[w]
                    break
            if dkey is None:
                return (f"Where should {_name(scene, oid)} go? e.g. “next to the bed”, “on the table”, "
                        "“left 30 cm”, “to the middle”, “against the wall”."), False, oid, None
            ok, m = do_nudge(scene, oid, dkey, _distance(t), camera)
        _remember(ctx, [oid])
        return m, ok, oid, None
    return None


# ------------------------------------------------------------------ the language model's tool calls

def run_tool(scene, name, args, camera, ctx):
    ids_in = args.get("objects") or ([args["object"]] if args.get("object") else [])
    known = {o["id"] for o in scene["objects"]}
    ids = [i for i in ids_in if i in known]
    try:
        if name == "recolor" and ids:
            c = str(args.get("color", "")).strip().lower()
            if c in ("original", "default", "none", ""):
                c = "original"
            elif not re.match(r"^#[0-9a-f]{6}$", c):
                c = appearance.find_color(c)[0] or "original"
            _remember(ctx, ids)
            return do_recolor(scene, ids, c), True, ids[0], None
        if name in ("move_next_to", "place_on") and ids and args.get("target") in known:
            fn = do_next_to if name == "move_next_to" else do_place_on
            ok, m = fn(scene, ids[0], args["target"]) if name == "place_on" else fn(scene, ids[0], args["target"], camera)
            _remember(ctx, ids[:1])
            return m, ok, ids[0], None
        if name == "move_to_center" and ids:
            ok, m = do_center(scene, ids[0])
            return m, ok, ids[0], None
        if name == "move_against_wall" and ids:
            ok, m = do_against_wall(scene, ids[0])
            return m, ok, ids[0], None
        if name == "nudge" and ids:
            d = {"left": "left", "right": "right", "forward": "fwd", "back": "back"}.get(args.get("direction"), "left")
            ok, m = do_nudge(scene, ids[0], d, float(args.get("meters", 0.3)), camera)
            return m, ok, ids[0], None
        if name == "rotate" and ids:
            ok, m = do_rotate(scene, ids[0], float(args.get("degrees", 90)))
            return m, ok, ids[0], None
        if name == "swap" and args.get("a") in known and args.get("b") in known:
            ok, m = do_swap(scene, args["a"], args["b"])
            return m, ok, args["a"], None
        if name == "remove" and ids:
            why = scene_edit.delete_object(scene, ids[0])
            return (f"Can't remove it: {why}" if why else "Removed it (say “undo” to bring it back)."), not why, None, None
        if name == "undo":
            n = int(args.get("steps", 1))
            for _ in range(n):
                scene_edit.undo(scene)
            return f"Undid {n} change{'s' if n > 1 else ''}.", True, None, None
        if name == "reset_layout":
            scene_edit.reset(scene)
            return "Everything is back where it was scanned.", True, None, None
        if name == "open_add_furniture":
            k = args.get("kind") if args.get("kind") in KINDS else "auto"
            return "Drop a photo or screenshot of it into the dialog.", False, None, {"kind": k}
        if name == "reply":
            return str(args.get("text", "")), False, None, None
    except Exception as exc:
        return f"That didn't work: {exc}", False, None, None
    return None
