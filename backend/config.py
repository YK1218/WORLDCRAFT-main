"""Settings: from the .env file, environment variables, or run.py options (see .env.example)."""
import os
from pathlib import Path

from .envfile import load_env_file

ROOT = Path(__file__).resolve().parent.parent
ENV_LOADED = load_env_file(ROOT / ".env")
WEB_DIR = ROOT / "web"
SCANS_DIR = Path(os.getenv("WORLDCRAFT_SCANS", ROOT / "scans"))

# auto: Depth Anything 3 on a CUDA/ROCm GPU; CPU DA3-SMALL when only a CPU is available;
#       otherwise the mock engine.
# da3: always Depth Anything 3 (runs on CPU if there is no GPU, very slowly).
# mock: synthetic room, no model; for building and testing the UI on any laptop.
ENGINE = os.getenv("WORLDCRAFT_ENGINE", "auto").lower()

# DA3NESTED-GIANT-LARGE-1.1 gives metric scale (meters). Smaller, relative-scale options:
#   depth-anything/DA3-LARGE-1.1, depth-anything/DA3-BASE, depth-anything/DA3-SMALL
MODEL_ID = os.getenv("WORLDCRAFT_MODEL", "depth-anything/DA3NESTED-GIANT-LARGE-1.1")
MODEL_SET = "WORLDCRAFT_MODEL" in os.environ

# Optional second model that converts a relative-scale model's output to meters.
SCALE_MODEL = os.getenv("WORLDCRAFT_SCALE_MODEL", "")

# Used automatically on GPUs under 12 GB (e.g. RTX 4060 8 GB) unless WORLDCRAFT_MODEL is set.
SMALL_GPU_MODEL = "depth-anything/DA3-LARGE-1.1"
SMALL_GPU_SCALE_MODEL = "depth-anything/DA3METRIC-LARGE"

# A low-memory fallback for laptops without a supported accelerator. DA3-SMALL estimates
# multi-view depth and camera poses, but only in relative units. Keep CPU work deferred until
# the user presses Build so capture remains responsive on low-power laptop CPUs.
CPU_MODEL = os.getenv("WORLDCRAFT_CPU_MODEL", "depth-anything/DA3-SMALL")
CPU_RES = int(os.getenv("WORLDCRAFT_CPU_RES", "224"))
CPU_MAX_FRAMES = int(os.getenv("WORLDCRAFT_CPU_MAX_FRAMES", "18"))
CPU_DEFERRED = os.getenv("WORLDCRAFT_CPU_DEFERRED", "1").strip().lower() not in ("0", "false", "no", "off")


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


# Live map: every this many new keyframes, run the model on them plus CHUNK_OVERLAP recent
# frames and up to CHUNK_ANCHORS older frames that look the same way (for stitching).
PREVIEW_EVERY = _int("WORLDCRAFT_PREVIEW_EVERY", 4)
CHUNK_OVERLAP = _int("WORLDCRAFT_CHUNK_OVERLAP", 3)
CHUNK_ANCHORS = _int("WORLDCRAFT_CHUNK_ANCHORS", 2)
# A chunk that doesn't fit the map within this relative error is dropped as "tracking lost".
# Raise (e.g. 0.12) if you see many "Chunk rejected" lines on a steady scan; lower for a stricter map.
STITCH_TOL = float(os.getenv("WORLDCRAFT_STITCH_TOL", "0.08"))
PREVIEW_MAX_FRAMES = _int("WORLDCRAFT_PREVIEW_MAX_FRAMES", 16)   # unused since streaming; kept for old .env files
PREVIEW_RES = _int("WORLDCRAFT_PREVIEW_RES", 336)
PREVIEW_MAX_POINTS = _int("WORLDCRAFT_PREVIEW_MAX_POINTS", 150_000)

# Final model when you press "Build": every keyframe in the map is fused.
FINAL_MAX_FRAMES = _int("WORLDCRAFT_FINAL_MAX_FRAMES", 32)    # unused since streaming; kept for old .env files
FINAL_RES = _int("WORLDCRAFT_FINAL_RES", 504)                 # unused since streaming
FINAL_MAX_POINTS = _int("WORLDCRAFT_FINAL_MAX_POINTS", 1_000_000)

MIN_FRAMES = 3
MAX_KEYFRAMES = _int("WORLDCRAFT_MAX_KEYFRAMES", 240)

# Quick scan (stand in one spot, two sweeps, ~40 s). The phone picks the frames from its motion
# sensors; when you finish, all of them go through Depth Anything 3 together in one pass.
QUICK_MAX_FRAMES = _int("WORLDCRAFT_QUICK_MAX_FRAMES", 48)   # more are thinned evenly
QUICK_RES = _int("WORLDCRAFT_QUICK_RES", 336)                # one-pass input size; lower if out of memory
QUICK_LIVE = os.getenv("WORLDCRAFT_QUICK_LIVE", "1") != "0"  # 0 = no live preview while sweeping
QUICK_MESH_VOXEL = float(os.getenv("WORLDCRAFT_QUICK_MESH_VOXEL", "0.04"))  # meters; coarser = faster

# Object separation in the final model
OBJECT_VOXEL = float(os.getenv("WORLDCRAFT_OBJECT_VOXEL", "0.03"))          # meters
OBJECT_MIN_SIZE = float(os.getenv("WORLDCRAFT_OBJECT_MIN_SIZE", "0.08"))    # meters, smallest object kept

# SAM (Segment Anything) sharpens each object's outline in its photos and splits things that touch.
# auto = use it if transformers is installed (python -m pip install transformers); off = geometry only.
SAM = os.getenv("WORLDCRAFT_SAM", "auto").lower()
# facebook/sam-vit-base (0.4 GB, default) · facebook/sam-vit-large · facebook/sam-vit-huge (2.5 GB, 12 GB+ GPUs)
SAM_MODEL = os.getenv("WORLDCRAFT_SAM_MODEL", "facebook/sam-vit-base")

# Final build quality
# 1 = walk-around scans are also rebuilt in one pass at the end (consistent poses, no doubled objects)
FINAL_ONE_PASS = os.getenv("WORLDCRAFT_FINAL_ONE_PASS", "1") != "0"
# 1 = drop smeared edge pixels and depth the photos disagree about (moving people, glass) before meshing
DEPTH_FILTER = os.getenv("WORLDCRAFT_DEPTH_FILTER", "1") != "0"

# Masking people and glass in every photo before the model is built (CLIPSeg via transformers).
# auto = on for the real model when transformers is installed; off = never.
MASK = os.getenv("WORLDCRAFT_MASK", "auto").lower()
MASK_MODEL = os.getenv("WORLDCRAFT_MASK_MODEL", "CIDAS/clipseg-rd64-refined")
MASK_PROMPTS = [p.strip() for p in os.getenv("WORLDCRAFT_MASK_PROMPTS", "person,window,glass partition,mirror").split(",") if p.strip()]
MASK_THRESHOLD = float(os.getenv("WORLDCRAFT_MASK_THRESHOLD", "0.45"))

# Photo scans: uploaded photos are resized to this long side
PHOTO_MAX_SIDE = _int("WORLDCRAFT_PHOTO_MAX_SIDE", 1280)

# ---- Chat assistant and "add furniture from a photo" (see backend/llm.py) ----
# Optional language/vision model. Without a key the chat uses its built-in parser (colours, moves,
# turns, undo…) and product sizes come from what you type or typical sizes. With a key, sentences
# the parser doesn't understand go to the model, and product photos get a size estimate.
LLM = os.getenv("WORLDCRAFT_LLM", "auto").lower()            # auto = use it if a key is set; off = never
LLM_API_KEY = os.getenv("WORLDCRAFT_LLM_API_KEY", "") or os.getenv("ANTHROPIC_API_KEY", "")
LLM_MODEL = os.getenv("WORLDCRAFT_LLM_MODEL", "claude-haiku-5-5")
LLM_URL = os.getenv("WORLDCRAFT_LLM_URL", "https://api.anthropic.com/v1/messages")
LLM_TIMEOUT = float(os.getenv("WORLDCRAFT_LLM_TIMEOUT", "30"))
# Product photos: the 3D model's grid (cells across the longer side) and the largest upload accepted.
PRODUCT_CELLS = _int("WORLDCRAFT_PRODUCT_CELLS", 120)
PRODUCT_MAX_MB = float(os.getenv("WORLDCRAFT_PRODUCT_MAX_MB", "15"))
