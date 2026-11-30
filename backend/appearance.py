"""Object colours: names people use for colours, and repainting an object without losing its detail.

A recolour is stored per object in scene.json as {"appearance": {"color": "#rrggbb"}}. Nothing in the
object's model is overwritten: the viewer and the exports repaint on the fly, so "back to the
original colour" is always possible and every change can be undone.

Repainting keeps the object's own light and shade: every vertex (or simple shape) keeps its
brightness relative to the object's average, and only the colour changes. A recoloured sofa still
shows its folds and cushions; a table's legs stay darker than its top.
"""
from __future__ import annotations

import re

import numpy as np

# CSS colour names (all of them) plus the names people use for furniture and fabric.
CSS = {
    "aliceblue": "#f0f8ff", "antiquewhite": "#faebd7", "aqua": "#00ffff", "aquamarine": "#7fffd4", "azure": "#f0ffff",
    "beige": "#f5f5dc", "bisque": "#ffe4c4", "black": "#000000", "blanchedalmond": "#ffebcd", "blue": "#0000ff",
    "blueviolet": "#8a2be2", "brown": "#a52a2a", "burlywood": "#deb887", "cadetblue": "#5f9ea0", "chartreuse": "#7fff00",
    "chocolate": "#d2691e", "coral": "#ff7f50", "cornflowerblue": "#6495ed", "cornsilk": "#fff8dc", "crimson": "#dc143c",
    "cyan": "#00ffff", "darkblue": "#00008b", "darkcyan": "#008b8b", "darkgoldenrod": "#b8860b", "darkgray": "#a9a9a9",
    "darkgreen": "#006400", "darkgrey": "#a9a9a9", "darkkhaki": "#bdb76b", "darkmagenta": "#8b008b",
    "darkolivegreen": "#556b2f", "darkorange": "#ff8c00", "darkorchid": "#9932cc", "darkred": "#8b0000",
    "darksalmon": "#e9967a", "darkseagreen": "#8fbc8f", "darkslateblue": "#483d8b", "darkslategray": "#2f4f4f",
    "darkslategrey": "#2f4f4f", "darkturquoise": "#00ced1", "darkviolet": "#9400d3", "deeppink": "#ff1493",
    "deepskyblue": "#00bfff", "dimgray": "#696969", "dimgrey": "#696969", "dodgerblue": "#1e90ff",
    "firebrick": "#b22222", "floralwhite": "#fffaf0", "forestgreen": "#228b22", "fuchsia": "#ff00ff",
    "gainsboro": "#dcdcdc", "ghostwhite": "#f8f8ff", "gold": "#ffd700", "goldenrod": "#daa520", "gray": "#808080",
    "grey": "#808080", "green": "#008000", "greenyellow": "#adff2f", "honeydew": "#f0fff0", "hotpink": "#ff69b4",
    "indianred": "#cd5c5c", "indigo": "#4b0082", "ivory": "#fffff0", "khaki": "#f0e68c", "lavender": "#e6e6fa",
    "lavenderblush": "#fff0f5", "lawngreen": "#7cfc00", "lemonchiffon": "#fffacd", "lightblue": "#add8e6",
    "lightcoral": "#f08080", "lightcyan": "#e0ffff", "lightgoldenrodyellow": "#fafad2", "lightgray": "#d3d3d3",
    "lightgreen": "#90ee90", "lightgrey": "#d3d3d3", "lightpink": "#ffb6c1", "lightsalmon": "#ffa07a",
    "lightseagreen": "#20b2aa", "lightskyblue": "#87cefa", "lightslategray": "#778899", "lightslategrey": "#778899",
    "lightsteelblue": "#b0c4de", "lightyellow": "#ffffe0", "lime": "#00ff00", "limegreen": "#32cd32", "linen": "#faf0e6",
    "magenta": "#ff00ff", "maroon": "#800000", "mediumaquamarine": "#66cdaa", "mediumblue": "#0000cd",
    "mediumorchid": "#ba55d3", "mediumpurple": "#9370db", "mediumseagreen": "#3cb371", "mediumslateblue": "#7b68ee",
    "mediumspringgreen": "#00fa9a", "mediumturquoise": "#48d1cc", "mediumvioletred": "#c71585",
    "midnightblue": "#191970", "mintcream": "#f5fffa", "mistyrose": "#ffe4e1", "moccasin": "#ffe4b5",
    "navajowhite": "#ffdead", "navy": "#000080", "oldlace": "#fdf5e6", "olive": "#808000", "olivedrab": "#6b8e23",
    "orange": "#ffa500", "orangered": "#ff4500", "orchid": "#da70d6", "palegoldenrod": "#eee8aa", "palegreen": "#98fb98",
    "paleturquoise": "#afeeee", "palevioletred": "#db7093", "papayawhip": "#ffefd5", "peachpuff": "#ffdab9",
    "peru": "#cd853f", "pink": "#ffc0cb", "plum": "#dda0dd", "powderblue": "#b0e0e6", "purple": "#800080",
    "rebeccapurple": "#663399", "red": "#ff0000", "rosybrown": "#bc8f8f", "royalblue": "#4169e1",
    "saddlebrown": "#8b4513", "salmon": "#fa8072", "sandybrown": "#f4a460", "seagreen": "#2e8b57",
    "seashell": "#fff5ee", "sienna": "#a0522d", "silver": "#c0c0c0", "skyblue": "#87ceeb", "slateblue": "#6a5acd",
    "slategray": "#708090", "slategrey": "#708090", "snow": "#fffafa", "springgreen": "#00ff7f",
    "steelblue": "#4682b4", "tan": "#d2b48c", "teal": "#008080", "thistle": "#d8bfd8", "tomato": "#ff6347",
    "turquoise": "#40e0d0", "violet": "#ee82ee", "wheat": "#f5deb3", "white": "#ffffff", "whitesmoke": "#f5f5f5",
    "yellow": "#ffff00", "yellowgreen": "#9acd32",
}
# Interior / fabric / wood names (checked before the CSS list, so "navy" means a usable navy, not #000080).
DECOR = {
    "navy": "#1f2a44", "navyblue": "#1f2a44", "red": "#b3261e", "blue": "#2f5fb3", "green": "#3c7a46",
    "yellow": "#e3c13b", "orange": "#e07b2e", "purple": "#6b3f8f", "pink": "#e8a0b4", "brown": "#7a4e2d",
    "grey": "#8a8a8a", "gray": "#8a8a8a", "white": "#f2f1ec", "black": "#1c1c1e",
    "cream": "#f1e6cf", "offwhite": "#f2efe8", "charcoal": "#36454f", "graphite": "#474a51", "stone": "#b7ada1",
    "sand": "#c8b48a", "taupe": "#8b7d6b", "camel": "#c19a6b", "caramel": "#af6f2c", "espresso": "#3c2a21",
    "walnut": "#5c4033", "oak": "#b48a5a", "lightoak": "#cfa974", "teak": "#9b6a3c", "mahogany": "#6c2e1f",
    "cherry": "#7b3f2a", "rosewood": "#65000b", "ebony": "#2b2622", "pine": "#d9b77e", "birch": "#e3cfa6",
    "mustard": "#d4a017", "ochre": "#c77b30", "terracotta": "#c8644b", "rust": "#b7472a", "burgundy": "#800020",
    "wine": "#722f37", "emerald": "#2e8b57", "sage": "#9caf88", "mint": "#a8dcc0", "bottlegreen": "#0f4d32",
    "olivegreen": "#6b7b3a", "babyblue": "#a7c7e7", "lilac": "#c8a2c8", "mauve": "#b784a7", "blush": "#de98ab",
    "babypink": "#f4c2c2", "dustypink": "#d4a5a5", "dustyrose": "#c9888f", "peach": "#ffcba4", "copper": "#b87333",
    "brass": "#b5a642", "bronze": "#cd7f32", "gold": "#c9a227", "silver": "#c0c0c0", "skyblue": "#7fb5e0",
    "royalblue": "#3b5bb5", "teal": "#1f7a78", "turquoise": "#2fb3a8", "lavender": "#b9a7d9", "beige": "#d9c8a9",
    "khaki": "#bfae7a", "maroon": "#6e1f22", "coral": "#ef7f62", "indigo": "#3b2f7a", "plum": "#7d3c6b",
    "olive": "#6b6b2a", "lime": "#9acd32", "magenta": "#c2307a", "cyan": "#2bb3c9", "aqua": "#4fc3c9",
    "slate": "#5b6c8f", "slateblue": "#5b6c8f", "steel": "#6f8196", "ivory": "#f4efdf", "chocolate": "#5a3825",
}
RESET_WORDS = ("original", "default", "as scanned", "real colour", "real color", "its own colour", "its own color",
               "natural", "back to normal", "reset colour", "reset color", "no colour", "no color")
_HEX = re.compile(r"#([0-9a-f]{6}|[0-9a-f]{3})\b", re.I)
_RGB = re.compile(r"rgb\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})\s*\)", re.I)
MODIFIERS = {"dark": -0.35, "deep": -0.25, "darker": -0.35, "light": 0.40, "pale": 0.50, "lighter": 0.40,
             "bright": 0.12, "soft": 0.25, "muted": 0.0, "pastel": 0.55}


def to_rgb(hexs: str) -> np.ndarray:
    h = hexs.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float)


def to_hex(rgb) -> str:
    return "#{:02x}{:02x}{:02x}".format(*[int(round(float(np.clip(c, 0, 255)))) for c in rgb])


def shade(hexs: str, amount: float) -> str:
    """amount < 0 darkens towards black, > 0 lightens towards white."""
    c = to_rgb(hexs)
    c = c * (1 + amount) if amount < 0 else c + (255 - c) * amount
    return to_hex(c)


def find_color(text: str):
    """The colour named in a sentence: (hex, (start, end)) / ("original", span) / (None, None).
    Understands #hex, rgb(), CSS names, furniture names (walnut, oak, sage…), and
    dark / light / pale / deep in front of any of them."""
    t = text.lower()
    m = _HEX.search(t)
    if m:
        return to_hex(to_rgb(m.group(0))), m.span()
    m = _RGB.search(t)
    if m:
        return to_hex([int(g) for g in m.groups()]), m.span()
    for w in RESET_WORDS:
        k = t.find(w)
        if k >= 0:
            return "original", (k, k + len(w))
    words = [(mm.group(0), mm.start(), mm.end()) for mm in re.finditer(r"[a-z]+", t)]
    best = None
    for n in (3, 2, 1):
        for i in range(len(words) - n + 1):
            key = "".join(w for w, _, _ in words[i:i + n])
            if key.endswith("ish"):
                key = key[:-3]
            hexs = DECOR.get(key) or CSS.get(key)
            if hexs and (best is None or n > best[2]):
                best = (hexs, (words[i][1], words[i + n - 1][2]), n, i)
        if best:
            break
    if not best:
        return None, None
    hexs, span, _, i = best
    if i > 0 and words[i - 1][0] in MODIFIERS and (words[i - 1][0] + words[i][0]) not in CSS:
        hexs = shade(hexs, MODIFIERS[words[i - 1][0]])
        span = (words[i - 1][1], span[1])
    return hexs, span


def luma(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def repaint(colors: np.ndarray, target_hex: str, ref: float | None = None) -> np.ndarray:
    """colors: (N, 3+) 0..255. Same light and shade, new colour."""
    c = np.asarray(colors, float)
    rgb = c[:, :3]
    L = luma(rgb)
    ref = float(np.median(L)) if ref is None else ref
    ratio = np.clip(L / max(ref, 6.0), 0.25, 1.6)[:, None]
    out = np.clip(to_rgb(target_hex)[None] * ratio, 0, 255)
    if c.shape[1] > 3:
        out = np.column_stack([out, c[:, 3:]])
    return out


def part_color(part_hex: str, base_hex: str, target_hex: str) -> str:
    """A simple shape's new colour: the object's new colour at the part's brightness relative to the
    object's (legs stay darker than a table's top)."""
    ratio = float(np.clip(luma(to_rgb(part_hex)) / max(luma(to_rgb(base_hex)), 6.0), 0.35, 1.5))
    return to_hex(to_rgb(target_hex) * ratio)


def current(o: dict) -> str | None:
    return ((o.get("appearance") or {}).get("color")) or None


def describe(hexs: str) -> str:
    """Closest friendly name for a colour (for replies)."""
    c = to_rgb(hexs)
    best, bd = None, 1e9
    for name, h in DECOR.items():
        d = float(np.sum((to_rgb(h) - c) ** 2))
        if d < bd:
            best, bd = name, d
    pretty = {"offwhite": "off-white", "navyblue": "navy blue", "lightoak": "light oak", "bottlegreen": "bottle green",
              "olivegreen": "olive green", "babyblue": "baby blue", "babypink": "baby pink", "dustypink": "dusty pink",
              "dustyrose": "dusty rose", "skyblue": "sky blue", "royalblue": "royal blue", "slateblue": "slate blue"}
    return pretty.get(best, best)
