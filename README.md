# WorldCraft Live

Scan a room with your phone and get an editable 3D scene: a solid mesh in real metres, the
room's walls and floor, and **every object separated out** (geometry + SAM) as its own model with a
photo of it. The room is then turned into **simple geometric shapes**: a floor slab, wall slabs, and
each object as a box, a cylinder, a table top on legs or a seat with a backrest. **Drag objects around the room**: a translucent copy follows your pointer, turns teal
where the object fits and red where it doesn't, and drops into place when you let go.

WorldCraft Live is the capture and room-generation stage of **WORLDCRAFT**: images and video →
editable 3D scenes with spatial relationships, geometric checks and natural-language editing. It
covers the WORLDCRAFT brief's §4 steps 2–3 (capture, reconstruct), §5.2 (reconstruction, observed vs
inferred geometry), §5.3 (AI-guided mobile scanning) and the §8 scene contract (`scene.json`).

The phone only captures. All the heavy lifting runs on your own computer's GPU with
**Depth Anything 3** (DA3). Frames never leave your network.

---

## Contents

1. [What it does](#what-it-does)
2. [How it works](#how-it-works)
3. [What you need](#what-you-need)
4. [Install and run](#install-and-run)
5. [Scanning a room](#scanning-a-room)
6. [What you get](#what-you-get)
7. [Rearranging the room](#rearranging-the-room)
   - [Colours](#colours)
   - [Talking to the room (chat)](#talking-to-the-room-chat)
   - [Adding furniture from a product photo](#adding-furniture-from-a-product-photo)
8. [Naming the objects with a vision model](#naming-the-objects-with-a-vision-model)
9. [Settings (.env)](#settings-env)
10. [HTTP and WebSocket API](#http-and-websocket-api)
11. [Code map](#code-map)
12. [Troubleshooting](#troubleshooting)
13. [Limits](#limits)
14. [Licences](#licences)

---

## What it does

**Two ways to scan**

| | **Quick scan** (default) | **Walk-around scan** |
|---|---|---|
| You | Stand still in the middle of the room or in a corner, and turn twice: phone tilted a little down, then a little up | Walk around the room following the arrow |
| Time | About 40 s from the middle, 15–20 s from a corner, plus 10–20 s to build | A few minutes |
| Photos | 36 (middle) or 18 (corner), taken automatically when the phone points the right way and is held steady | Every sharp frame that shows something new |
| Guidance | Instant, from the phone's motion sensors: an orange dot to keep in a circle, a two-row progress strip | Next-Best-View from the live 3D map: "Turn right 40°, tilt up: ceiling not scanned" |
| Reconstruction | All photos through DA3 together in **one pass** | DA3 on small overlapping chunks, stitched into one map as you go |
| Best for | Seeing what's in a room and where. Enough for a vision model to tell every object apart | More detail, and the backs of things hidden from a single spot |

**On the phone**

- Full-screen camera with the guide on top and a **fixed top-view map** in the bottom-right corner.
  Up on the map is always the direction you faced when you started. It never rotates with the phone.
- Quick scan: an aiming circle, an orange target dot, a progress strip with one cell per photo, a timer.
  The model builds itself when both rings are done.
- Walk-around: a live 3D coverage map (unscanned voxels in orange, one-angle surfaces in amber) and
  turn-by-turn guidance that follows the phone's compass between map updates.
- When the model is ready: the object boxes appear on the map, and a strip of object photos below.

**On the computer**

- `/viewer` lists every scan. It shows the mesh in a dollhouse view (ceiling cut away), numbered object
  boxes, a clickable object list with photos, the camera path, unscanned areas and the estimated floor.
  You can download every file.
- **Rearrange** in the viewer: press on any object and drag it to the floor, onto a table, a shelf or
  a stool. The translucent copy shows teal where the placement is valid and red with the reason where it
  isn't ("Bumps into #4", "Goes through the wall", "Too big to stand on #3", "Nothing to stand on here").
  Things standing on it move with it. Turn it with R or the ⟲/⟳ buttons. Every move is saved to
  `scene.json` as a new revision and can be undone.
- **Colours**: click an object and pick a colour (it keeps its own light and shade), or say it in the chat.
- **Chat**: "make the bed navy", "put the kettle on the chowki", "move the chair next to the wardrobe", "undo".
- **Add furniture from a photo**: drop in a product photo or a shop screenshot; it is cut out, turned into a 3D model at
  its real size and placed where it fits.
- `python run.py --engine mock` runs the whole app without a GPU on a simulated room, so you can work on
  the UI anywhere.

---

## How it works

### Quick scan

```
phone (sensors decide)                       backend (your GPU)
──────────────────────                       ──────────────────────────────────────────────────────────
heading + tilt from the motion sensor
  │ pointing at a missing direction,
  │ turning slower than 32°/s?
  ▼
take a photo ──{yaw, pitch, ring}+JPEG──▶  sharpness check (rejects only clearly blurred photos)
  ▲                                            │ saved as frames/NNNN.jpg + NNNN.json
  └──── accepted / "blurry, retaking" ◀────────┤
                                               │ every 4 photos (optional live preview)
                                               ▼
                                   DA3 chunk + stitch → preview cloud, room map for the corner map
both rings done → "build" ───────▶  ONE PASS: all photos through DA3 together (+ metric scale model)
                                               ▼
                                   room frame: floor y = 0, walls on the x/z axes, origin under you
                                               ▼
                                   TSDF fusion → mesh.glb (coarser 4 cm voxels: fast)
                                               ▼
                                   object separation → boxes, relationships, best photo per object
                                               ▼
                                   scene.json + objects/obj_NN.jpg + objects/sheet.jpg
```

One pass means DA3 sees every photo at once. Its camera poses come out globally consistent, so
nothing needs stitching and a full turn closes on itself. If the pass fails (out of GPU memory even
at the lowest resolution), the build falls back to the stitched live map.

The phone picks photo directions every 20° (middle) or 15° (corner) on two rings: −25° and +20°
of tilt. With a phone's ~65° field of view, the two rings cover the floor from about a metre in
front of you up to where the walls meet the ceiling. If you turn past a direction too fast, the guide
sends you back a little for it right away, so a missed photo never costs a whole extra turn.

### Walk-around scan

```
phone camera ──JPEG──▶ keyframe check: blurry? same view? → rejected, and the phone is told why
                          │ every 4 new keyframes
                          ▼
   DA3 on a chunk: 4 new + 3 recent + up to 2 "revisit" frames facing the same way
                          ▼
   robust Sim(3) stitch into the map (same pixels in the shared frames) → or "tracking lost"
                          ▼
   room frame fixed once the floor is found
                          ▼
   3D coverage grid (10 cm voxels, ray-cast): free / surface (+ viewing directions) / unknown
                          ▼
   Next-Best-View: 48 directions scored by the unscanned and one-angle voxels they'd see
                          ▼
   Build: every keyframe → TSDF mesh + objects + scene.json
```

### Getting a clean model instead of a blurry one

A raw fusion of depth photos looks smeared: objects are doubled, edges grow "skins" to the wall
behind them, and walls show vertical streaks. The final build does four things against that:

1. **One pass for every scan.** Walk-around scans are also rebuilt at the end with all keyframes (up to
   `WORLDCRAFT_QUICK_MAX_FRAMES`, thinned evenly) through Depth Anything 3 together. The camera poses
   come out consistent, so a chair isn't fused twice a few centimetres apart. If it doesn't fit in GPU
   memory, the stitched live map is used.
2. **Depth clean-up** (`backend/depth_filter.py`):
   - *Flying pixels*: at every depth jump (a chair's edge against the wall behind it) the in-between
     and far-side pixels are dropped. The object keeps its outline, and the smear between object and
     wall goes.
   - *Agreement between photos*: every pixel is projected into up to 4 neighbouring photos looking the
     same way. It stays if those that can check it (where it isn't hidden behind something else) see a
     surface at the same depth. If a neighbour looks *through* that spot, the pixel was a person
     walking past, a chair that moved, or a reflection, and it is dropped. In the simulated room with
     someone walking through it, this removes all five "ghost" objects the walker left without it.
3. **Sharper colours.** Each point of the mesh takes its colour mostly from the closest views (a view
   twice as close counts 8×), instead of averaging every slightly misaligned view.
4. **Smoother surfaces.** Floating crumbs are removed and the mesh gets a light Taubin smoothing, which
   flattens voxel steps and depth ripple without shrinking objects.

The terminal shows what the clean-up did, for example `Depth clean-up: 96.2% kept (…)`. It is also saved
in `scene.json` as `depth_filter`.

### Adapting to your room: people and glass masked out

Depth Anything 3 is **not** retrained on your photos. Fine-tuning it would need thousands of photos with
measured depth and a much bigger GPU, and 10 phone photos would only make it worse. What a lab's photos
actually show is *what* breaks a scan: people (sitting or walking) and windows / glass partitions that
reflect the room at night. Those are recognised and removed in every photo instead (`backend/masking.py`):

- **CLIPSeg** (a small text-prompted segmentation model via `transformers`, ~0.6 GB) looks for each
  prompt in every keyframe: by default `person, window, glass partition, mirror`.
- Wherever it is confident, that photo's depth becomes "no data", so people never fuse into chairs and
  no mirror-room appears behind the glass. The wall or floor behind a person is still filled in from
  the photos where they weren't in the way.
- It is tuned with settings, not training: add prompts for your room (`WORLDCRAFT_MASK_PROMPTS=person,window,glass partition,mirror,curtain,television`)
  or change how sure it must be (`WORLDCRAFT_MASK_THRESHOLD`, default 0.45). The viewer's Details show
  how much of each was masked.

### Building from photos you already took

Choose **Photos** on the start card, pick 10–40 photos (any phone camera app, JPEG / PNG), and press
**Build**. They are turned upright, resized to 1280 px, and go through exactly the same build: one
pass, masking, depth clean-up, SAM objects, shapes. The viewer then opens. For good results each photo
should overlap the next by about half, most should show some floor, and every wall should appear at least
once. The same thing from a script:

```bash
curl -X POST "http://localhost:8000/api/scans?mode=photos"                 # -> {"id": "…"}
curl -X POST --data-binary @IMG_0001.jpg -H "Content-Type: image/jpeg" http://localhost:8000/api/scans/<id>/photos
curl -X POST http://localhost:8000/api/scans/<id>/build                     # waits, returns the summary
```

### Object separation (both modes)

The goal isn't a detailed model. It's **one box per thing**, plus the photo that shows it best.

1. **Floor, ceiling and walls are taken out.** The floor is the RANSAC plane at y = 0. Each wall is the
   outermost dense vertical slab on each side of the wall-aligned room frame, fitted as a line, so a
   slightly skewed frame still works.
2. **What's left is voxelised (3 cm) and split into connected clusters.** Tiny holes are bridged;
   floor-to-ceiling thin slabs (leftover wall, partitions) are dropped.
3. **Things standing on other things are split off.** A cluster with a broad flat top (table, desk,
   shelf, bed) is split again: smaller clusters on that top become their own objects, "on" the one
   below. Parts that run along the whole top, like a sofa's backrest or a desk hutch, stay with it.
4. **Repairs for what a single spot can't see.** A flat patch floating in the air is the far part of a
   table top cut off by the shadow of something on it, so it is joined back. A small same-coloured piece
   next to a bigger cluster is joined to it. A large low object whose sides were never seen is extended
   to the floor and flagged as **inferred**.
5. **Each object gets** an oriented box, a shape hint ("flat top at 0.74 m (table, desk, counter…)",
   "seat-height surface", "tall", "small item"), its relationships, and its best views. Views are scored
   by how much of the object is visible (depth-tested, so things behind it don't count), its size in the
   frame and how central it is. The crop comes from the full-resolution photo.

### SAM: exact outlines, and splitting things that touch

Geometry finds *where* objects are. **SAM** (Segment Anything, through Hugging Face `transformers`)
decides *exactly which pixels* belong to each one:

1. Each object's best photos (up to 3) go to SAM with the object's box as the prompt. All boxes in the
   same photo share one image encoding.
2. Every mask is lifted back into 3D with that photo's depth. Points the mask covers join the object,
   which gives a cleaner outline without floor or wall. Points of other objects' boxes are never taken.
3. Points that the photos clearly show **outside** the mask (more views say "out" than "in") leave the
   object. If they form a sizeable piece of their own, that piece becomes a **new object**. That is
   how a box on a table, or a chair pushed under a desk, is split from what it touches when the
   geometry alone couldn't separate them.
4. Each object gets a cut-out photo on a transparent background (`objects/obj_NN_cut.png`).

Without `transformers` (or with `WORLDCRAFT_SAM=off`) everything still works on geometry alone. In the
simulated room a colour-based stand-in plays SAM's part, because its "photos" are renders.

### Simple shapes (blockout)

The scanned mesh is accurate but lumpy. For rearranging, the room is also rebuilt from clean geometric
figures (`backend/primitives.py`), and the viewer and scan page show this version by default:

| Part | Shape | How it is decided |
|---|---|---|
| Floor | one slab with the room's outline | from the walls found (else the extent of the scan), coloured like the floor |
| Walls | one slab per wall, floor to ceiling | from the fitted wall lines, coloured like that wall |
| **table** | top slab + legs | a dense flat layer near the top with almost nothing under it. Legs are vertical columns under the top; legs hidden from view are added in the free corners and marked `inferred` |
| **seat** | seat block + backrest | a broad level at 25–70 cm with a thin strip rising on one edge (chairs, sofas, benches) |
| **round** | cylinder | the sides fit a circle much better than the box outline (bins, pots, round stools) |
| **box** | one box | everything else (cabinets, boxes, beds), and any object whose sides were never seen |

Each part has the colour of the object's points inside it. The shapes live in the same frame as the
object's scanned model, so they move, turn and collide exactly the same way. The viewer has three
looks for the same scene:

| Look | Room | Objects | Best for |
|---|---|---|---|
| **Shapes** (default) | floor and wall slabs | boxes, cylinders, tables, seats | rearranging; telling objects apart at a glance |
| **Clean** | floor and wall slabs | the real scanned objects | seeing what each object really looks like, without the messy walls |
| **Scan** | everything as scanned | the real scanned objects | checking the raw reconstruction |

**Colour by object** gives every object its own clear colour (shapes fully coloured, scans tinted),
so each separate object stands out from its neighbours. `blockout.glb` holds the whole room as shapes in its
current layout (it is rewritten after every move) and opens in Blender, Unity or any glTF viewer.

### The editable model

After separation the room mesh is cut apart:

- `room_static.glb`: the room with every object removed. The floor where each object stood is filled
  flat with the colour of the floor around it (node `under_objects`, listed as inferred), so moving
  an object never leaves a hole.
- `objects/obj_NN.glb`: each object's own piece of the mesh, in its own coordinates around its
  **anchor** (the middle of its footprint, at its bottom). `objects/obj_NN.ply` holds the same object as
  points (used if there is no mesh).

On the built-in test room this finds all five objects from either spot, including the box on the
table ("on" the table), with sizes within a few centimetres. It still does so with simulated depth noise.

---

## What you need

| | |
|---|---|
| Computer | Windows 10/11 or Linux, Python **3.10–3.12** (DA3 needs `numpy<2`) |
| GPU | Optional. Supported NVIDIA/AMD GPUs are faster; CPU-only reconstruction is available with DA3-SMALL |
| Phone | Any recent Android or iPhone with Chrome or Safari, on the **same Wi-Fi** as the computer |

On a CPU-only laptop, capture stays on the phone and reconstruction runs on the laptop after you press
**Build**. CPU scans are slower, use up to 18 frames at 224 px, and DA3-SMALL produces relative scale
rather than guaranteed metres. The app skips live 3D previews while those frames are being captured.

The GPU's memory picks the model automatically:

| GPU memory | Models | Scale |
|---|---|---|
| under 12 GB (RTX 4060 / 4070 laptop, 3060 Ti…) | `DA3-LARGE-1.1` for shape + `DA3METRIC-LARGE` for scale | metres |
| 12 GB and up (RX 7600 XT 16 GB, 4070 Ti Super, 3090, 4090…) | `DA3NESTED-GIANT-LARGE-1.1` | metres |

The small-GPU pair works the way the Nested model does inside: an any-view model for shape and
camera poses, and the metric model to put it in metres.

---

## Install and run

All commands run in the project folder (the one with `run.py`).

### NVIDIA (Windows, PowerShell) — e.g. RTX 4060 laptop

```powershell
cd C:\path\to\worldcraft-live
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# PyTorch with CUDA (NOT the plain "pip install torch", which is CPU-only on Windows)
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
#   must print: 2.8.0+cu128 True

python -m pip install depth-anything-3 --no-deps
python -m pip install -r requirements-da3.txt
python -m pip install -r requirements.txt

python run.py
```

`requirements-da3.txt` includes `transformers` for SAM. The SAM weights (`facebook/sam-vit-base`,
about 0.4 GB) download automatically the first time a model is built. SAM runs on the same GPU,
next to Depth Anything 3.

The included `.env` is already set up for an 8 GB laptop GPU with HTTPS on. If your copy doesn't
have it, use the full command:

```powershell
python run.py --https --model depth-anything/DA3-LARGE-1.1 --scale-model depth-anything/DA3METRIC-LARGE
```

The first start downloads the model weights (a few GB) from Hugging Face. When the top bar on the
page shows a **green dot** with `DA3-LARGE-1.1 + DA3METRIC-LARGE · NVIDIA GeForce …`, it's ready.

> Laptops: keep it plugged in and set Windows power mode to **Best performance**. GPUs slow down a lot on battery.

A venv is optional. If you install into your normal Python instead, the same `python -m pip …`
commands work.

### AMD Radeon (ROCm, Windows 11 or Linux) — e.g. RX 7600 XT

PyTorch runs on AMD through ROCm, which it exposes as "cuda", so no code changes are needed. Only the
install differs.

1. Update the Radeon driver to **AMD Software 26.10.41.05 or newer** (the ROCm 10.1 driver).
2. Then:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1102]==2.14.0+rocm10.1.0" "torchvision[device-gfx1102]==0.29.0a0+rocm10.1.0"
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -m pip install depth-anything-3 --no-deps
python -m pip install -r requirements-da3.txt
python -m pip install -r requirements.txt
python run.py --https
```

`gfx1102` is the RX 7600 / 7600 XT. Use `device-gfx1100` for the 7900 series or `device-gfx1101` for
the 7800/7700. On Linux, activate with `source .venv/bin/activate`. `--no-deps` stops DA3 from
replacing your AMD PyTorch with an NVIDIA build.

### CPU-only laptop / unsupported integrated Radeon

Use this on laptops without an AMD/NVIDIA accelerator supported by PyTorch. It runs real DA3
reconstruction on the CPU, with reduced frame count and resolution. Expect the final build to take
minutes on lower-power laptop CPUs.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install depth-anything-3 --no-deps
python -m pip install -r requirements-da3-cpu.txt
python run.py --https --engine auto
```

The first start downloads `depth-anything/DA3-SMALL` from Hugging Face. Build after the phone
finishes capturing; reconstruction is deferred so the CPU stays responsive during capture.
To reduce memory use further, set `WORLDCRAFT_CPU_MAX_FRAMES=12` or `WORLDCRAFT_CPU_RES=196`.
The default CPU path disables optional SAM/CLIPSeg refinement unless you install and enable those
models separately.

### Simulated room (UI development only)

```bash
python -m pip install -r requirements.txt
python run.py --engine mock
```

Everything works the same, but the "model" is a ray-traced test room: a table with a box on it, a sofa,
a cabinet and a stool. A notice on the page says so.

### Connecting the phone

Phones only allow the camera on `https://` pages, so the server makes its own certificate
(`--https`, or `WORLDCRAFT_HTTPS=1` in `.env`). On start it prints two addresses:

```
  This computer:  https://localhost:8000
  Phone / LAN:    https://192.168.x.x:8000
```

1. Open the **Phone / LAN** address on the phone (same Wi-Fi).
2. Accept the certificate warning once: **Advanced → Proceed** (Chrome) or **Show details → visit this
   website** (Safari).
3. Allow the camera and, when asked, motion and orientation access. The quick scan's guidance needs the
   motion sensor.

If Windows asks whether Python may use the network, allow it on **private networks**.

Is your GPU in the cloud (Colab, a rented server)? Run `python run.py` there and expose it with a tunnel,
such as `cloudflared tunnel --url http://localhost:8000`, which gives you an https link for the phone.

---

## Scanning a room

### Quick scan

1. On the start card choose **Quick**, then **Middle of the room** (one full turn) or **In a corner**
   (a third of a turn; stand in the corner and face the middle of the room).
2. Press **Start quick scan**. Hold the phone upright at chest height, arm a little out in front of you.
3. **Ring 1:** tilt the phone a little down and turn slowly on the spot. Keep the **orange dot** inside
   the **white circle**. The circle turns teal and a photo is taken each time they line up; the strip at
   the top fills in.
4. **Ring 2:** when the first row of the strip is full, tilt a little up and turn again.
5. When both rows are full, the model builds itself. Expect roughly 10–20 s on an RTX 4060 (the simulated
   room takes about 6–8 s). You can press **Build now** at any time after 6 photos.

| On screen | Meaning |
|---|---|
| Orange dot + white circle | Where the next photo is. Turn and tilt until the dot is in the circle. At the edge of the screen it becomes an arrow |
| "Slow down" | Turning faster than ~75°/s. Photos are only taken below ~32°/s, so they stay sharp |
| "Back left a little: one photo was missed" | You passed a direction too fast. It's just behind you |
| Strip, bottom row / top row | Ring 1 (tilted down) / ring 2 (tilted up). Teal = taken, orange = next, white line = where you point |
| Timer | Time since the sweep started |

**Getting a clean scan of a busy room** (a lab, an office, a classroom):

- **Nobody walking around** while you scan. The clean-up removes people who move, but someone who
  stays still is scanned as part of a chair.
- **Daytime, or blinds closed.** Dark windows and glass partitions at night act as mirrors: the model
  sees the room reflected *behind* the glass. Glass and screens are always the weakest parts.
- **Light on.** Dim light means long exposures and soft photos.
- **Stand 1–2 m away from furniture.** Right next to a table you only see its top, and it becomes a
  plain box instead of a table on legs.
- **Long rooms:** do a walk-around scan, or two quick scans from opposite corners.
- **More detail on a 12 GB+ GPU:** `WORLDCRAFT_QUICK_RES=448` (it steps down by itself if it doesn't fit).

Tips: turn your whole body, not just your wrist. Make sure the room is evenly lit. Mirrors, glass and
blank white walls are hard for any depth model.

### Walk-around scan

Choose **Walk-around**. Start in a corner and follow the banner: "Turn right 40°", "tilt down: floor
not scanned", "only seen from one angle so far" or "Walk toward the orange area on the map". The
percentage only counts surfaces seen well, including floor and ceiling. Press **Build 3D model** when
it says the room looks complete. A red "tracking lost" banner means the last frames didn't fit the
map. Point the phone back at something already scanned and move slower.

### The map (bottom right)

It's a top view that stays still. Up (**▲ start**) is the direction you faced when you started.

| Colour | Meaning |
|---|---|
| Teal, solid | Wall or furniture seen |
| Teal, faint | Floor / open space seen |
| Orange | Not seen yet. In a quick scan, once both rings are done, this is what's hidden from where you stand (behind furniture) |
| Pale orange | Floor seen, ceiling above it not yet (walk-around) |
| Yellow | Seen from only one angle (walk-around) |
| Teal fan (quick scan) | Photo directions done: inner = ring 1, outer = ring 2. The orange arc is the next one |
| White dot + cone | You, and where the camera points now |
| White boxes with numbers | Objects, after the build |

---

## What you get

Everything for a scan is in `scans/<scan id>/`:

| File | Contents |
|---|---|
| `scene.json` | The scene contract (below): room, structure, objects, relationships, cameras, coverage, provenance |
| `mesh.glb` | Solid coloured mesh. Node `room_surface` = scanned; node `estimated_floor` = floor never seen, filled flat |
| `scene.glb` | Point cloud + camera frustums (opens in Blender or any glTF viewer) |
| `points.ply` | Full point cloud, up to 1M points |
| `objects/obj_NN.jpg` | Best photo crop of each object |
| `objects/sheet.jpg` | All crops (or cut-outs) on one numbered contact sheet |
| `objects/obj_NN_cut.png` | SAM cut-out of the object on a transparent background |
| `objects/obj_NN.glb` / `.ply` | The object's own movable model (mesh / points), around its anchor |
| `room_static.glb` | The room with the objects cut out, floor under them filled (`under_objects`) |
| `blockout.glb` | The room and every object as simple shapes, in the current layout |
| `segmented.glb` | The scanned room and every scanned object as its own named node (`obj_01`, …), in the current layout. Use this instead of `mesh.glb` in Blender or other glTF viewers |
| `frames/NNNN.jpg` (+ `.json`) | The photos used, with the phone's heading and tilt for quick scans |
| `capture.json` | Scan mode and spot |

### scene.json

Units are **metres**, `right-handed-y-up`. The floor is y = 0, and the origin is on the floor under the
first camera. −z is the direction the scan started facing, squared to the nearest wall.

```jsonc
{
  "scene_id": "20261031-213012-a1b2", "revision": "capture_009", "branch": "main",
  "units": "metres", "coordinate_system": "right-handed-y-up",
  "capture": { "mode": "quick", "spot": "middle", "reconstruction": "one pass" },
  "room": { "width": 4.22, "depth": 3.42, "height": 2.61, "units": "m", "floor_found": true },
  "structure": {
    "floor_y": 0.0, "ceiling_height": 2.61,
    "walls": [ { "id": "wall_+x", "axis": "x", "position": 1.80, "normal": [-1, 0, 0], "tilt_deg": -0.01 } ]
  },
  "objects": [
    {
      "id": "obj_04",
      "label": null, "label_source": null,                 // for a vision model to fill in
      "shape_hint": "flat top at 0.74 (table, desk, counter…)",
      "center": [-0.30, 0.39, -0.66], "size": [1.38, 0.78, 0.79], "yaw_deg": 0.0,
      "footprint": [[-0.99, -1.05], [0.39, -1.05], [0.39, -0.27], [-0.99, -0.27]],
      "bottom": 0.0, "top": 0.78, "color": "#865837", "points": 32999,
      "provenance": "observed",
      "inferred": ["bottom (extended to the floor; only the top was seen)"],
      "crop": "objects/obj_04.jpg",
      "views": [ { "kf": 17, "frame": "frames/0017.jpg", "frame_size": [960, 1280],
                   "bbox": [212, 540, 860, 1010], "visible": 0.83, "score": 0.71 } ]
    }
  ],
  "relationships": [
    { "subject": "obj_05", "predicate": "on", "object": "obj_04" },
    { "subject": "obj_04", "predicate": "on", "object": "floor" },
    { "subject": "obj_01", "predicate": "against", "object": "wall_+x" },
    { "subject": "obj_03", "predicate": "next_to", "object": "obj_06" }
  ],
  "constraints": [],
  "cameras": [ { "kf": 0, "position": [0.0, 1.45, -0.25], "forward": [0, -0.42, -0.91], "up": [0, 0.91, -0.42], "fov_y": 55.0 } ],
  "coverage": { "percent": 85, "surface_good": 4210, "frontier": 731 },
  "provenance": {
    "geometry_source": "depth_anything_3 multi-view depth, fused (TSDF)",
    "inferred": [ { "what": "floor", "area": 3.9, "mesh_node": "estimated_floor" },
                  { "what": "obj_04 bottom", "method": "extended to the floor; only its top was seen" } ]
  },
  "files": { "mesh": "mesh.glb", "points": "points.ply", "glb": "scene.glb", "objects_sheet": "objects/sheet.jpg" }
}
```

Movable-object fields (added by the build, updated by every move):

```jsonc
{
  "anchor": [-0.33, 0.0, -0.66],                 // footprint middle at the bottom, as scanned
  "placement": { "anchor": [0.4, 0.0, -0.2], "rotation_deg": 90 },   // where it is now
  "original": { "center": [...], "yaw_deg": 0, "footprint": [...], "bottom": 0, "top": 0.76 },
  "moved": true,
  "model": "objects/obj_04.glb", "model_kind": "mesh", "points_file": "objects/obj_04.ply",
  "segmentation": "sam", "sam_score": 0.93, "cutout": "objects/obj_04_cut.png",
  "form": "table",
  "primitives": [                                  // simple shapes, relative to the anchor (room axes)
    { "type": "box", "role": "top", "center": [0, 0.74, 0], "size": [1.38, 0.04, 0.79], "yaw_deg": 0, "color": "#8c5c3a" },
    { "type": "box", "role": "leg", "center": [-0.66, 0.36, -0.37], "size": [0.06, 0.72, 0.06], "yaw_deg": 0, "color": "#784e30" },
    { "type": "box", "role": "leg", "center": [0.66, 0.36, -0.37], "size": [0.06, 0.72, 0.06], "yaw_deg": 0, "color": "#784e30", "inferred": true }
  ]
}
```

`center`, `yaw_deg`, `footprint`, `bottom` and `top` always describe the object where it is **now**.
Cylinders are `{"type": "cylinder", "radius": r, "size": [2r, height, 2r], …}`. The top level adds
`"blockout": {"floor": {"polygon": [[x, z] ×4], "color"}, "walls": [{"id", "start", "end", "height",
"thickness", "outward", "color"}], "ceiling_height"}` and `"segmentation": {"method": "sam (sam-vit-base)", "refined": 6, "split": 1}`
and `"edits": [...]` (every move with the placement before it). `revision` becomes `edit_001`,
`edit_002`, … after moves.

Box convention: `size` is `[x, y, z]` in the object's own frame, and `yaw_deg` rotates it about +y
(three.js `rotation.y`, right-handed). `footprint` gives the same box's four floor corners as
`[x, z]`, so you don't need to apply the rotation yourself. Object numbers go clockwise from the start
direction, as seen from where you scanned.

Observed vs inferred: everything is `"provenance": "observed"` unless listed in `inferred`. Nothing is
silently made up.

---

## Rearranging the room

Open a built scan in the viewer (**Open & rearrange** on the phone after a build, or `/viewer` on the
computer).

| Do this | What happens |
|---|---|
| Press on an object and drag (mouse or finger) | A translucent copy follows. It lands on whatever is under the pointer: the floor, or the top of a table, shelf or stool. The original stays where it is until you let go |
| Copy is **teal** with "Place on the floor" / "Place on #4" | Let go and the object moves there (the server checks the same rules again before saving) |
| Copy is **red** with a reason | Let go and nothing changes; the reason is shown |
| Tap / click an object | Selects it; the card shows its size and what it stands on |
| **R** / **Shift+R**, or ⟲ 15° / ⟳ 15° | Turn the selected (or dragged) object by 15° |
| **Esc** | Cancel the drag / clear the selection |
| **Undo move** / **Reset layout** | Step back one move / put everything back where it was scanned |
| Drag on empty space | Orbit the camera as usual |

**Placement rules** (the same in `web/js/arrange.js` while you drag and in `backend/scene_edit.py` when
saving):

1. **Inside the room**: no corner of its footprint beyond a wall.
2. **Standing on something**: the floor, or the top of an object whose footprint holds its middle, at
   least two of its corners, and which isn't much smaller than it ("Too big to stand on #3", "Would hang
   off #3", "Nothing to stand on here").
3. **Not bumping into anything**: its box doesn't overlap another object's box ("Bumps into #4"). Resting
   on top of something is fine.

Objects standing on the one you move (relationship `on`) move and turn with it. After every move,
`relationships` (on / against / next to) are recomputed, so `scene.json` always describes the room as
it is now.

### Colours

Click an object: its card shows a row of colours, a picker for any colour, **Original** (back to the
scanned colours) and **Remove**. Repainting keeps the object's own light and shade (every vertex keeps
its brightness relative to the object's average), so a repainted sofa still shows its folds and a
table's legs stay darker than its top. It works in all three looks, in **Colour by object** and in the
downloads (`blockout.glb`, `segmented.glb`). The colour is saved per object in `scene.json` as
`"appearance": {"color": "#rrggbb"}`; the model files are never overwritten. **Undo** steps back
through colours, moves, added and removed furniture alike; **Reset layout** puts everything back where
it was scanned, in its own colours, and brings removed scanned objects back.

### Talking to the room (chat)

The bar under the 3D view takes plain sentences:

| Say | What happens |
|---|---|
| `make the bed navy blue`, `paint this walnut`, `#3 #c8a27c`, `make it darker` | Repaint (colour names, wood and fabric names, #hex, rgb(), "dark / light / pale …") |
| `reset the colour of the bed`, `back to the original colour` | Its scanned colours again |
| `put the kettle on the chowki` | Stand it on another object (same rules as dragging) |
| `move the chair next to the wardrobe`, `… to the middle`, `… against the wall` | Nearest free spot that fits |
| `move it left 20 cm`, `push the table away a bit` | Left / right / away / towards you, as seen from the camera |
| `turn the table 90°`, `turn it around`, `rotate it left 15` | Turn in place (right = clockwise, like R) |
| `swap the rack and the cabinet` | Swap places, if both fit |
| `remove #16`, `undo`, `undo 3`, `reset`, `what's in the room?` | |
| `make the chair emerald and then put the jar next to the bed` | Several steps in one message |
| `add a sofa` | Opens the add-furniture dialog |

Objects are found by name and common synonyms ("almirah", "cupboard" → wardrobe; "stool" → chowki), by
number (`#3`), or by `it / this` (the selected object, else the last one talked about). If a name fits
several ("the drawers"), it asks which one. Every move goes through the placement rules, so a request
that doesn't fit is refused with the reason ("Bumps into #2"). Everything said is one undoable edit
per step.

All of that runs offline in `backend/chat.py`. Optionally, set `WORLDCRAFT_LLM_API_KEY` (or
`ANTHROPIC_API_KEY`): sentences the parser doesn't understand ("make the corner feel cosier") then go to
Claude (`WORLDCRAFT_LLM_MODEL`, default `claude-haiku-5-5`), which can only answer by calling the same
checked edits (`backend/llm.py`).

### Adding furniture from a product photo

**+ Add furniture** opens a dialog: drop in a product photo or a screenshot from a shop's page (or paste
it with Ctrl+V), optionally give its name, kind and the size from the product page (W × D × H in cm),
and press **Add to room**.

```
photo ─▶ cut-out ──────────▶ outline polygon ─▶ 3D model ───────────────────▶ size ─────────────▶ placed
         transparent PNG       (scene.json         · round things (lamp, plant,   what you typed,    back to a wall,
         plain background      "product.            stool): the outline turned     else vision model, facing the room,
           → colour keying      silhouette")         around its middle             else typical size  door openings kept
         SAM (GPU) / GrabCut                        · everything else: front from  for its kind; the  clear; same rules
                                                      DA3 depth (GPU) or flat with  photo's proportions as dragging
                                                      rounded edges, flat back;      fill in the rest
                                                      legs as front + back pairs;
                                                      chair/sofa backrests set back
```

The result is an ordinary object (`objects/obj_NN.glb`, `obj_NN.jpg`, `obj_NN_cut.png`, simple shapes for
the Shapes look): drag it, turn it, repaint it, remove it, undo it. If it can't fit anywhere, nothing is
added and the dialog says why ("There's no free spot for a 1.80 × 0.90 m footprint"). It is listed as
`"provenance": "inferred"`: one photo shows one side, so the back and sides are a guess, and the size is
only as right as the numbers you gave (`product.size_source` says where each came from).

## Naming the objects with a vision model

Each object has a crop (`crop`), and its best one to three full photos with a box (`views[].bbox`). That
is everything a vision model needs: crops for "what is this?", and full frames with boxes when context
helps ("the lamp on the desk"). `objects/sheet.jpg` puts all of them on one numbered image for a
single request.

A minimal loop. Replace `ask_vision_model` with your model's API:

```python
import json, pathlib

scan = pathlib.Path("scans/20261031-213012-a1b2")
scene = json.loads((scan / "scene.json").read_text())

for obj in scene["objects"]:
    if not obj["crop"]:
        continue
    image = (scan / obj["crop"]).read_bytes()
    prompt = (f"This is one object in a room scan. Its size is {obj['size']} m (w, h, d) "
              f"and its shape suggests: {obj['shape_hint']}. Answer with one or two words: what is it?")
    obj["label"] = ask_vision_model(image, prompt).strip().lower()
    obj["label_source"] = "vision-model"

(scan / "scene.json").write_text(json.dumps(scene, indent=1))
```

The viewer shows `label` instead of the shape hint once it's filled in.

---

## Settings (.env)

`run.py` and the server read a `.env` file in the project folder. Priority: `run.py` options >
real environment variables > `.env` > defaults. The included `.env` is set up for an RTX 4060 laptop;
`.env.example` lists every option with presets for other GPUs. `.env` is in `.gitignore`.

**Server**

| Variable | Default | Meaning |
|---|---|---|
| `WORLDCRAFT_HOST` | `0.0.0.0` | `127.0.0.1` = this computer only |
| `WORLDCRAFT_PORT` | `8000` | |
| `WORLDCRAFT_HTTPS` | `0` | `1` = self-signed HTTPS, needed for phone cameras |
| `WORLDCRAFT_SCANS` | `./scans` | Where scans are saved |
| `HF_HOME` | `~/.cache/huggingface` | Where model weights are downloaded |

**Model**

| Variable | Default | Meaning |
|---|---|---|
| `WORLDCRAFT_ENGINE` | `auto` | `auto` = DA3 if a GPU is found, else the simulated room; `da3`; `mock` |
| `WORLDCRAFT_MODEL` | `depth-anything/DA3NESTED-GIANT-LARGE-1.1` | Hugging Face id. GPUs under 12 GB get `DA3-LARGE-1.1` unless you set this |
| `WORLDCRAFT_SCALE_MODEL` | (none) | Metric model that puts a relative model in metres, e.g. `depth-anything/DA3METRIC-LARGE` |

**Quick scan**

| Variable | Default | Meaning |
|---|---|---|
| `WORLDCRAFT_QUICK_MAX_FRAMES` | `48` | Most photos in the one-pass build (more are thinned evenly) |
| `WORLDCRAFT_QUICK_RES` | `336` | One-pass input size. Lower if out of memory (it also retries lower by itself); raise to 392–448 on 12 GB+ for more detail |
| `WORLDCRAFT_QUICK_LIVE` | `1` | `0` = no live preview while sweeping (the GPU is free until the build) |
| `WORLDCRAFT_QUICK_MESH_VOXEL` | `0.04` | Mesh detail in metres for quick scans. Coarser = faster |
| `WORLDCRAFT_FINAL_ONE_PASS` | `1` | `1` = walk-around scans are also rebuilt in one pass at the end (consistent poses, no doubled objects) |
| `WORLDCRAFT_MASK` | `auto` | `auto` = mask people / glass in every photo when `transformers` is installed (real model only); `off` |
| `WORLDCRAFT_MASK_PROMPTS` | `person,window,glass partition,mirror` | What to mask, comma-separated, in plain words |
| `WORLDCRAFT_MASK_THRESHOLD` | `0.45` | How sure the masker must be (lower = masks more) |
| `WORLDCRAFT_MASK_MODEL` | `CIDAS/clipseg-rd64-refined` | Hugging Face id of the CLIPSeg model |
| `WORLDCRAFT_PHOTO_MAX_SIDE` | `1280` | Uploaded photos are resized to this long side |
| `WORLDCRAFT_DEPTH_FILTER` | `1` | `1` = drop smeared edges and depth the photos disagree about (moving people, reflections) before meshing |

**Objects**

| Variable | Default | Meaning |
|---|---|---|
| `WORLDCRAFT_SAM` | `auto` | `auto` = use SAM when `transformers` is installed; `off` = geometry only |
| `WORLDCRAFT_SAM_MODEL` | `facebook/sam-vit-base` | Hugging Face id: `sam-vit-base` (0.4 GB), `sam-vit-large`, `sam-vit-huge` (2.5 GB, for 12 GB+ GPUs) |
| `WORLDCRAFT_OBJECT_VOXEL` | `0.03` | Voxel size for splitting objects, metres |
| `WORLDCRAFT_OBJECT_MIN_SIZE` | `0.08` | Smallest object kept, metres |

**Chat and added furniture**

| Variable | Default | Meaning |
|---|---|---|
| `WORLDCRAFT_LLM_API_KEY` | (none) | Anthropic API key (or `ANTHROPIC_API_KEY`). Without it the chat uses only its built-in parser |
| `WORLDCRAFT_LLM_MODEL` | `claude-haiku-5-5` | Model for the chat fallback and product size estimates |
| `WORLDCRAFT_LLM` | `auto` | `off` = never call the model, even with a key |
| `WORLDCRAFT_PRODUCT_CELLS` | `120` | Detail of an added product's 3D model (grid cells across its longer side) |
| `WORLDCRAFT_PRODUCT_MAX_MB` | `15` | Largest product photo accepted |

**Walk-around live map**

| Variable | Default | Meaning |
|---|---|---|
| `WORLDCRAFT_PREVIEW_EVERY` | `4` | New keyframes per chunk |
| `WORLDCRAFT_CHUNK_OVERLAP` | `3` | Recent map frames re-run with each chunk for stitching |
| `WORLDCRAFT_CHUNK_ANCHORS` | `2` | Older frames facing the same way, for loop closure |
| `WORLDCRAFT_PREVIEW_RES` | `336` | Model input size per chunk |
| `WORLDCRAFT_STITCH_TOL` | `0.08` | Max relative error for a chunk to join the map. Raise to `0.12` if steady scans keep saying "tracking lost" |
| `WORLDCRAFT_PREVIEW_MAX_POINTS` | `150000` | Points in the live preview |
| `WORLDCRAFT_FINAL_MAX_POINTS` | `1000000` | Points in `points.ply` |
| `WORLDCRAFT_MAX_KEYFRAMES` | `240` | Stop accepting keyframes after this many |

**Simulated room (testing)**

| Variable | Default | Meaning |
|---|---|---|
| `WORLDCRAFT_MOCK_NOISE` | `0.004` | Per-pixel depth noise |
| `WORLDCRAFT_MOCK_VIEW_BIAS` | `0` | Per-photo depth scale error, e.g. `0.015` |

`run.py` options: `--host`, `--port`, `--https / --no-https`, `--engine auto|da3|mock`, `--model`,
`--scale-model`.

---

## HTTP and WebSocket API

| Method | Path | |
|---|---|---|
| `GET` | `/` | Scan page |
| `GET` | `/viewer`, `/viewer?scan=<id>` | Viewer |
| `GET` | `/?scan=<id>` | Continue an earlier scan |
| `GET` | `/api/health` | Engine status, model, device, metric or not |
| `POST` | `/api/scans` | New scan → `{"id": …}` |
| `POST` | `/api/scans/<id>/moves` | `{"moves": [{"id": "obj_03", "anchor": [x, y, z], "rotation_deg": 90}], "check_only": false}` → checked with the placement rules; saved only if all are allowed. Returns `{"ok", "reasons": {id: why}, "objects", "relationships", "revision"}` |
| `POST` | `/api/scans?mode=photos` | New photo scan |
| `POST` | `/api/scans/<id>/photos` | One photo as the raw request body (JPEG / PNG / WebP) |
| `POST` | `/api/scans/<id>/build` | Build the model and wait for it; returns room, objects, timing |
| `POST` | `/api/scans/<id>/undo` | Undo the last edit (move, colour, added or removed object) |
| `POST` | `/api/scans/<id>/appearance` | `{"id": "obj_02", "color": "#1f2a44"}` (`null` = scanned colours) → repaint, undoable |
| `POST` | `/api/scans/<id>/remove` | `{"id": "obj_16"}` → remove (refused while something stands on it), undoable |
| `POST` | `/api/scans/<id>/chat` | `{"message": "…", "selected": "obj_02", "camera": {"forward": [x, y, z]}}` → `{"reply", "changed", "focus", "open_upload", "objects", "relationships", "revision"}` |
| `POST` | `/api/scans/<id>/products?name=&kind=&w=&d=&h=` | Product photo as the raw body; size in cm (all optional) → `{"product": {"id", "size_m", "placed", "mask", "relief", …}, "objects", …}`, or 422 with the reason |
| `POST` | `/api/scans/<id>/reset` | Every object back where it was scanned, in its own colours (removed scanned objects come back) |
| `GET` | `/api/scans` | All scans |
| `GET` | `/api/scans/<id>` | That scan's `scene.json` |
| `DELETE` | `/api/scans/<id>` | Delete a scan |
| `GET` | `/scans/<id>/<file>` | Any file of a scan |

**WebSocket** `/ws/scans/<id>`

Phone → server:

| Message | Meaning |
|---|---|
| `{"type": "start", "mode": "quick"\|"full", "spot": "middle"\|"corner"}` | Scan mode (sent once, new scans) |
| `{"type": "shot", "shot": n, "yaw": °, "pitch": °, "ring": r, "bin": b}` then a binary JPEG | Quick-scan photo with its sensor data |
| binary JPEG alone | Walk-around frame (the server decides whether to keep it) |
| `{"type": "build"}` | Build the final model |
| `{"type": "resume"}` | Keep scanning after a build |

Server → phone: `hello` (mode, keyframes, engine), `mode` (reply to `start`), `frame` (accepted, reason, keyframes, `shot`),
`recon_start` / `recon_done` (`kind`: `preview` or `final`, with the room, cameras, coverage map, guidance,
`heading_offset` and `spot_xz` for the quick-scan map, and on `final` the objects, relationships, structure
and file URLs), and `error`.

---

## Code map

```
run.py                   start the server (--https, --engine, --model); reads .env; makes the HTTPS cert
.env / .env.example      your settings / every option with GPU presets
requirements.txt         web server, geometry, mesh (any machine)
requirements-da3.txt     DA3's own dependencies without torch (use with: pip install depth-anything-3 --no-deps)

backend/
  server.py              FastAPI routes, WebSocket, scan sessions, preview + final build, scene.json
  engine.py              Depth Anything 3 wrapper (OOM retry at lower res, metric scale) + simulated engine
  streaming.py           chunked DA3 runs, Sim(3) stitching, revisit anchors, room frame, one-pass loading
  coverage3d.py          3D coverage grid, frontier, one-angle surfaces, Next-Best-View, top-view map
  depth_filter.py        flying-pixel removal and multi-photo agreement check before meshing
  masking.py             CLIPSeg masks (people, windows, glass, mirrors) -> no depth there
  objects.py             walls out, voxel clusters, items on surfaces, boxes, relationships, best views, crops
  segment_sam.py         SAM on each object's best photos: masks lifted to 3D, splits, cut-outs
  scene_edit.py          cuts the mesh into room + movable objects; placement rules, moves, undo, reset
  primitives.py          simple shapes: floor + wall slabs, objects as box / cylinder / table / seat; blockout.glb
  appearance.py          colour names (CSS + wood/fabric), repainting that keeps light and shade
  chat.py                plain-sentence edits: find objects by name, recolour / move / turn / remove / undo
  llm.py                 optional Claude for the chat and product sizes (WORLDCRAFT_LLM_API_KEY)
  product.py             product photo → cut-out → outline polygon → 3D model → real size → free spot
  keyframes.py           sharp + new-view keyframe picking (walk-around), sharpness check (quick)
  geometry.py            point cloud, floor RANSAC, wall alignment, PLY/GLB export
  mesh.py                TSDF fusion + marching cubes, estimated floor
  mock_scene.py          ray-traced test room with exact depth; quick-scan standing spots
  config.py, envfile.py  settings

web/
  index.html             scan page
  viewer.html            viewer
  js/capture.js          camera, both scan modes, guidance, minimaps, results
  js/sweep.js            quick-scan plan: photo directions, steadiness, next target, progress strip
  js/scene3d.js          shared three.js: point clouds, meshes, coverage, camera path, object boxes, cut-away
  js/viewer.js           saved scans, layers, object list
  js/arrange.js          drag & drop: translucent copy, landing on surfaces, live rule check, rotate, save
  css/app.css            styles
  vendor/three/          three.js 0.170 (bundled, works offline)
```

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| Model looks blurry, objects doubled or smeared | Build again with this version: one pass, depth clean-up and sharper colours are on by default. Look at it in the viewer's **Shapes** or **Clean** look, or open `segmented.glb` rather than `mesh.glb`. Scan with nobody walking around, lights on, and dark windows / glass out of view where you can |
| Top bar says **Simulated room · no GPU** / log says `No CUDA GPU found` | You have the CPU-only PyTorch. `python -m pip install --force-reinstall --no-deps torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128`, then check that `python -c "import torch; print(torch.cuda.is_available())"` prints `True` |
| `Model failed to load: No module named 'addict'` (or another module) | `python -m pip install addict`, or `python -m pip install -r requirements-da3.txt` |
| Terminal shows `Invalid HTTP request received` | The page and server disagree on http/https. Open the exact address the server printed, with `https://` if it started with `--https` |
| Phone: camera button does nothing / "camera only works on https" | Start with `--https` (or `WORLDCRAFT_HTTPS=1`) and open the `https://192.168…` address |
| Phone can't reach the server | Same Wi-Fi? Allow Python through the Windows firewall on private networks. Some guest/office networks block devices from seeing each other |
| Quick scan: "waiting for the motion sensor", then photos on a timer | The browser gave no orientation data. On iPhone, allow Motion & Orientation when asked (reload and press Start again). On Android Chrome, check Site settings → Motion sensors |
| Many "Blurry, hold steadier: retaking" | Turn slower, and add light. Dim rooms mean long exposures |
| `GPU out of memory` in the terminal | It retries at a lower resolution by itself. To avoid it, lower `WORLDCRAFT_QUICK_RES` / `WORLDCRAFT_PREVIEW_RES` to 280, or close other GPU apps |
| Walk-around: many `Chunk rejected` lines / "tracking lost" | Move slower, avoid blank walls; set `WORLDCRAFT_STITCH_TOL=0.12` |
| `.env` doesn't seem to be read | The terminal lists "Settings from .env: …" on start. If it doesn't, pass the options on the command line instead |
| A table shows as a plain box in Simple shapes | Its legs were hidden from where you scanned (only the top was seen), so the shape can't tell a table from a solid block. Scan from a little further away, or from a second spot |
| Two objects came out as one box | They touch (a chair pushed under a table). Make sure SAM is on: the viewer's Details show "separated by sam (…)", and the terminal shows `SAM (…): N objects refined`. Otherwise scan from a spot where there's a gap between them, or use the walk-around scan |
| Terminal: `SAM not available (…)` | `python -m pip install transformers`, then build again. Objects are still separated by geometry without it |
| Viewer: "This scan has no movable objects" / no dragging | The scan was built with an older version. Open it on the scan page (`/?scan=<id>`), press **Keep scanning**, then **Build** again |
| Red "Bumps into #N" although there seems to be room | Boxes are slightly larger than the objects (scan noise). Turn the object with R, or move it a little further away |

---

## Limits

- **A quick scan only sees what's visible from one spot.** The backs of furniture and anything behind
  a sofa stay orange on the map. The boxes are still right for what was seen, and objects whose sides
  were hidden are extended to the floor and marked inferred. For the backs, use a walk-around scan.
- **Touching objects can merge.** Separation is geometric: a chair tucked under a table, or books
  packed on a shelf, can come out as one box. A vision model looking at the crop will still see both.
- **Moving reveals what was never scanned.** The floor under a moved object is filled flat (and
  flagged as inferred), and the side of an object that faced the wall or floor is missing in its model.
- **Added furniture is built from one photo.** The outline and front are from the photo; the back and sides are a
  guess, and fine detail (open frames, spindles) becomes solid. Sizes are only as right as the numbers given or estimated.
- **Rules are box-based.** An object counts as its oriented box, so a chair can't be pushed partly under
  a table, and L-shaped furniture takes the space of its whole box.
- **Very flat things on surfaces** (a closed laptop, papers) stay part of the surface they lie on.
  They are in the surface's photo crop.
- **Walls must be roughly straight and square to each other** for the wall removal; anything else
  is left in as large objects.
- **One room at a time.** The coverage grid is 14 m × 14 m around the start point.
- **Relative-scale models** (`DA3-LARGE-1.1` or `DA3-BASE` without `--scale-model`) give correct shapes
  but not metres; sizes are then in "relative units" and the UI says so.
- Built and tested end to end on the simulated room. Real-room accuracy depends on Depth Anything 3,
  which is typically within a few percent on indoor scenes with good light.

---

## Licences

- This project's code: yours to use.
- **Depth Anything 3** weights have their own licences. `DA3NESTED-GIANT-LARGE-1.1` and
  `DA3-LARGE-1.1` are non-commercial (CC BY-NC 4.0) and `DA3-BASE` is Apache 2.0. Check each model card
  on Hugging Face before commercial use.
- three.js (bundled in `web/vendor/three`) is MIT-licensed.
