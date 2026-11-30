# WORLDCRAFT — Iteration N1: Engineering Specification & Upgrade Blueprint

## 1. Executive Summary & Objective

**WORLDCRAFT** converts raw mobile camera captures into structured, interactive 3D digital twins with semantic room decomposition, CAD-clean blockout primitives, and interactive collision/spatial rearrangement.

### Core Objective for Iteration N1
Significantly improve the **visual and geometric quality of the reconstructed mesh** (approaching LiDAR-like fidelity with razor-sharp planar surfaces, crisp 90° dihedral wall/floor intersections, and watertight geometry) while:
1. **Preserving 100% of existing features**:
   - Universal device capture (runs on any phone browser via WebRTC/motion sensors; no hardware LiDAR requirement).
   - Single 360° turnaround capture mode (~30–45s).
   - Real-time 3D web viewer (`/viewer`) with translucent drag-and-drop, collision highlighting (teal/red), and undo history.
   - SAM-based object instance segmentation and photo contact sheets.
   - `scene.json` contract compliance and `blockout.glb` exports.
   - Mock engine (`--engine mock`) for GPU-free development.
2. **Speed & Latency**: Keeping the end-to-end pipeline under 2–3 minutes on standard consumer GPUs (RTX 3060/4060+).

---

## 2. Comprehensive Inventory of Existing Features

| Subsystem | Existing Implementation | File Reference | Status to Maintain |
| :--- | :--- | :--- | :--- |
| **Mobile Capture** | Browser-based full-screen camera with gyroscope orientation tracking, orange target dot, automatic shutter trigger on steady aim, 2-tier circular scan (36 frames). | `web/scan.html`, `web/js/scan.js` | **Preserve exactly.** Must continue working on iOS Safari & Android Chrome with zero app installs. |
| **Depth Engine** | Depth Anything 3 (DA3) monocular/metric depth estimation. Support for `DA3NESTED-GIANT-LARGE-1.1`, `DA3-LARGE-1.1`, and `DA3-BASE`. | `backend/engine.py` | **Preserve & optimize.** Continue using DA3 depth priors as primary depth backbone. |
| **Surface Fusion** | Custom pure-numpy TSDF + Scikit-Image Marching Cubes. | `backend/mesh.py` | **Target for upgrade.** Currently produces noisy, blobby, organic surfaces with soft edges. |
| **Room Alignment** | Principal component / gravity alignment to Y-up, floor cut-off. | `backend/geometry.py` | **Target for upgrade.** Upgrade to Manhattan World RANSAC. |
| **Decomposition** | Voxel clustering (3cm grid) + Segment Anything (SAM) 2D crop masks + relationship discovery (`on`, `against_wall`). | `backend/objects.py`, `backend/segment_sam.py` | **Preserve & enhance.** Refine mask boundary projections into 3D. |
| **CAD Blockout** | Fits analytical primitives: floor/wall slabs, tables (slab + legs), seats (base + backrest), cylinders, oriented boxes. | `backend/primitives.py` | **Preserve & enhance.** Connect snapped room planes to primitive boundaries. |
| **Interactive Viewer** | Three.js web viewer with dollhouse view, drag-and-drop object rearrangement, real-time collision detection against walls/objects, revision history. | `web/viewer.html`, `web/js/viewer.js`, `backend/scene_edit.py` | **Preserve exactly.** Dual-layer visualization: toggle between textured scan and clean blockout. |

---

## 3. Critical Shortcomings in Current Mesh Generation

1. **Blobby / Wavy Dihedral Intersections:**
   - Where walls meet the floor or ceiling, Marching Cubes over standard TSDF creates beveled, rounded, or wavy transitions instead of crisp 90° right angles.
2. **Step Artifacts & Disconnected Triangles:**
   - Float quantization in standard numpy TSDF grids causes staircase steps along planar walls.
3. **Floating Outliers & Non-Manifold Geometry:**
   - Depth noise at occlusion boundaries creates "flying ghost geometry" around table edges and chair legs.
4. **Over-smoothed Object Details:**
   - Marching Cubes smooths sharp furniture corners, turning boxy desks and monitors into rounded blobs.

---

## 4. Technical Architecture: Iteration N1 Upgrades

```
                ┌─────────────────────────────────────────────────────────┐
                │          ANY SMARTPHONE (Web Browser Client)             │
                │   One 360° Turn (36 photos + IMU Heading / Tilt)        │
                └────────────────────────────┬────────────────────────────┘
                                             │ HTTP / WebSocket Multipart
                                             ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                               WORLDCRAFT BACKEND (GPU)                                  │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 1. MULTI-VIEW METRIC DEPTH INFERENCE                                                   │
│    - Depth Anything 3 (DA3) metric depth & confidence estimation                       │
│    - Bilateral edge-preserving depth filter (guided by RGB gradients)                  │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 2. DUAL-STREAM GEOMETRY GENERATION (The Core Upgrade)                                  │
│                                                                                        │
│   STREAM A: High-Fidelity Visual Mesh              STREAM B: Manhattan Blockout CAD    │
│   ───────────────────────────────────              ─────────────────────────────────   │
│   • Screened Poisson Surface Reconstruct           • Manhattan Frame Alignment         │
│     (with normal guidance from RGB-D)                (RANSAC dominant normal axes)     │
│   • Planar Bilateral Mesh Smoothing                • RANSAC Plane Extraction:          │
│   • Texture projection & UV atlas packing            Floor, Ceiling & 4 Orthogonal     │
│   • OUTPUT: `mesh.glb` (Watertight,                • Intersect planes for exact 90°    │
│     clean architectural shell)                       corners & crisp boundaries        │
│                                                    • OUTPUT: `blockout.glb`            │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 3. SEMANTIC SEGMENTATION & PRIMITIVE FITTING                                           │
│    - SAM / FastSAM instance mask refinement on keyframes                               │
│    - 3D convex hull / Oriented Bounding Box (OBB) optimization                         │
│    - Spatial relationship graph builder (Parent-Child, On-Top, Against-Wall)           │
│    - OUTPUT: `scene.json` (Contract version 1.1)                                       │
└────────────────────────────────────────────┬───────────────────────────────────────────┘
                                             │
                                             ▼
                ┌─────────────────────────────────────────────────────────┐
                │             THREE.JS INTERACTIVE WEB VIEWER             │
                │  - Toggle between High-Fidelity Mesh & CAD Blockout     │
                │  - Real-time Drag-and-Drop with Instant Collision Flags │
                │  - Natural Language Scene Mutation via Vision-Language  │
                └─────────────────────────────────────────────────────────┘
```

---

## 5. Detailed Step-by-Step Implementation Tasks for Claude

### Task 1: Edge-Preserving Depth Filter (`backend/depth_filter.py`)
- **Problem**: Raw depth maps from DA3 have fuzzy edges around object silhouettes, causing marching cubes to stretch triangles across foreground/background gaps.
- **Solution**: Implement a joint bilateral depth filter / cross-bilateral filter using the RGB image as a guide.
- **Requirements**:
  - Detect high RGB color gradients (object boundaries).
  - Snap depth gradients along these boundaries to prevent interpolation across depth discontinuities.
  - Reject points where confidence drops below the 35th percentile in non-textured regions.

### Task 2: Manhattan World Plane Detector (`backend/geometry.py` & `backend/floor_walls.py`)
- **Problem**: Walls are currently identified as loose bounding bands, leading to uneven wall models.
- **Solution**:
  - Implement RANSAC plane detection to find the 3 primary mutually orthogonal directions (Manhattan World assumption):
    $$\vec{n}_{\text{floor}} \perp \vec{n}_{\text{wall\_1}} \perp \vec{n}_{\text{wall\_2}}$$
  - Rotate the entire coordinate system so the floor normal aligns with $(0, 1, 0)$ and the primary wall aligns with $(0, 0, 1)$.
  - Fit infinite plane equations for each detected wall ($Ax + By + Cz + D = 0$).
  - Calculate the **exact line of intersection** between walls and floors to define zero-tolerance right-angle corners.

### Task 3: High-Fidelity Surface Reconstructor (`backend/mesh.py`)
- **Problem**: Pure voxel grid Marching Cubes produces faceted, stepped surfaces.
- **Solution**:
  - Introduce an upgraded reconstruction path using **Screened Poisson Surface Reconstruction** (via `open3d` or `pydeform`/`scipy` surface meshing) or an optimized GPU TSDF with planar normal regularization.
  - Implement **Planar Laplasian Smoothing**:
    - Identify vertices belonging to detected room planes (walls, ceiling, floor).
    - Constrain vertex smoothing strictly within their respective 2D planes, preserving sharp edges between intersecting planes.
  - Output an optimized, indexed `mesh.glb` with clean normals.

### Task 4: Upgraded Primitive Fitting & Leg Geometry (`backend/primitives.py`)
- **Problem**: Table legs or chair legs are frequently missed if partially occluded, causing tables to collapse into solid boxes.
- **Solution**:
  - When a flat elevated horizontal slab is detected at typical desk/table height ($0.65\text{m} - 0.85\text{m}$), inspect the lower volume:
    - If vertical point density exists at corner regions, fit clean cylindrical/rectangular leg primitives.
    - If occlusion prevented scanning the legs, synthesize 4 symmetric leg primitives marked with `"inferred": true` in `scene.json`.
  - Ensure all primitive geometries share an explicit snapped floor plane reference ($y = 0$).

### Task 5: Dual-Layer Viewer Controls (`web/js/viewer.js`)
- **Problem**: Users need to see both the photorealistic scanned environment and the clean, editable CAD blockout.
- **Solution**:
  - Add a dedicated layer toggle in the top bar:
    - **Realistic Scan View**: Displays `mesh.glb` with photographic texture projection.
    - **Clean Blockout View**: Displays `blockout.glb` with color-coded semantic primitives (tables, seats, walls, floor).
    - **Hybrid Wireframe Mode**: Displays clean CAD wireframe outlines superimposed over the photorealistic mesh.
  - Preserve drag-and-drop mechanics seamlessly across all view modes.

---

## 6. Verification & Quality Acceptance Criteria

1. **Planar Accuracy**: Wall and floor surfaces in `blockout.glb` must be mathematically flat (zero surface waviness or triangle ripples).
2. **Right-Angle Integrity**: The angle between detected walls and the floor must measure $90.0^\circ \pm 0.5^\circ$.
3. **Universal Compatibility**:
   - Web scanning UI must load and capture correctly on standard mobile browsers (Chrome Android, Safari iOS) without WebGL extensions that require hardware LiDAR.
4. **Execution Time**:
   - 36-frame quick scan processing must complete in $< 120\text{ seconds}$ on an RTX 3060/4060 class GPU.
5. **Contract Compatibility**:
   - `scene.json` schema must remain backwards-compatible with existing downstream agents and natural-language modification tools.

---

## 7. Developer Instructions for Working on this Codebase

- Always run `python run.py --engine mock` to test backend and UI changes locally without requiring heavy GPU depth weights.
- Keep dependencies lean. Core geometry processing should prioritize standard high-performance Python libraries (`numpy`, `scipy`, `trimesh`, `open3d` or `scikit-image`).
- Maintain clean separation between the capture engine (`web/`), the reconstruction server (`backend/`), and the 3D client viewer (`web/viewer.html`).
