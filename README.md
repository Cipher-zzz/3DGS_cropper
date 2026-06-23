# 3DGS Cropping Tool

**Easily crop 3D Gaussian Splatting scenes — just like CloudCompare's segment (scissors) tool, but for 3DGS.**

3D Gaussian Splatting reconstructions often come with parts you don't want: a ceiling that blocks the bird's-eye view, floaters, or noisy gaussians scattered around the scene. Point-cloud editors like CloudCompare can't edit 3DGS files without destroying the gaussian attributes, and most 3DGS editors are heavyweight. This tool fills the gap: it shows your gaussians as a point cloud, lets you draw a polygon over any viewpoint, and cuts the scene with it — **keeping every gaussian attribute intact**, so the cropped files render as proper 3DGS scenes.

![3DGS Cropping Tool — selecting the ceiling of a scanned building with a polygon](tool_screenshot.png)

*Selecting a building's ceiling: draw a polygon (red) over the current view and the gaussians projecting inside it are highlighted (orange). You can then delete them, keep only them, or save either part as a new .ply.*

## Features

- **CloudCompare-style polygon segmentation** — orbit to any viewpoint, freeze the camera, draw a 2D polygon, and select every gaussian whose projection falls inside it (an infinite prism through the scene)
- **Lossless cropping** — all gaussian attributes (`f_dc_*`, `f_rest_*`, opacity, scale, rotation, normals) and PLY header comments are preserved; saved files are valid 3DGS scenes
- **Split a scene into parts** — e.g. save the ceiling as one .ply and the rest of the building as another
- **Noise removal** — statistical outlier detection selects floaters for review before you delete them
- **View presets** (Top / Bottom / Front / Back / Left / Right) with configurable up axis, plus free orbit/pan/zoom
- **20-level undo**
- **Drag & drop** a .ply onto the window to load it (Windows), with a progress bar — loading never freezes the UI
- Handles large scenes (tested with ~4 million gaussians)

## Installation

Requires Python ≥ 3.9.

```bash
pip install numpy open3d plyfile
```

## Quick start

```bash
python gs_cropper.py your_scene.ply
```

or just run `python gs_cropper.py` and **drag & drop** your .ply into the
window (Windows) — or use the **Open...** button. A progress bar in the
panel shows loading progress for large files.

### Controls

| Input | Action |
|---|---|
| Left drag | Rotate |
| Ctrl/middle drag | Pan |
| Mouse wheel | Zoom |
| **P** or *Start polygon* | Enter polygon mode (camera freezes) |
| Left click | Add polygon vertex |
| Right click / Enter | Close polygon and compute selection |
| Backspace | Remove last polygon vertex |
| Esc | Cancel polygon / selection |

### Workflow

1. **Find your viewpoint.** Use the mouse or the view preset buttons. Set **Up axis** to match your scene (most COLMAP-trained 3DGS scenes are `-Y` up; scanner exports are often `+Z` up — if "Top" doesn't look like a top view, try another axis).
2. **Draw a polygon.** Press **P**, click around the region you want, right-click to close. The selected gaussians are highlighted in orange and the count is shown in the panel.
3. **Act on the selection:**
   - **Delete selected** — remove those gaussians from the scene
   - **Keep only selected** — remove everything else
   - **Save selected as... / Save unselected as...** — write either part to a new .ply without changing what's in the viewer
   - **Undo** if a cut went wrong
4. **Save as...** (File section) writes whatever currently remains in the viewer.

### Example: cut off a ceiling and keep both parts

1. Click **Front** (or **Left/Right**) for a side elevation.
2. Press **P**, draw a polygon around the ceiling, right-click to close.
3. **Save selected as...** → `scene_ceiling.ply`
4. **Delete selected**, then **Save as...** → `scene_main.ply`

### Removing noise and floaters

- **Scattered floaters:** click **Find outliers (select them)**. Points whose mean distance to their *k* nearest neighbors exceeds `std ratio` standard deviations of the average are selected and highlighted. Review the highlight, then **Delete selected** — or press Esc and retry with a larger *std ratio* if it grabbed too much. Larger *Neighbors* / smaller *Std ratio* = more aggressive.
- **Noise clumps:** orbit until the noise is clear of the main body, polygon-select it, delete. Repeat from a different angle if needed.

## Good to know

- Selection is view-dependent and includes **all depths** under the polygon (points behind the camera are never selected). To isolate a region that overlaps something else in one view, make successive cuts from different angles.
- The viewer shows gaussian centers as points colored by their base color (SH DC term); it is a fast editing proxy, not a splatted render. Verify results in your usual 3DGS viewer.
- Files are loaded fully into RAM; ~4M gaussians ≈ a few hundred MB.
- If your PLY stores bounds metadata as header comments (`minx`, `maxx`, ...), they are recomputed for each saved subset; all other comments are kept verbatim.

## Development

```bash
python gs_cropper.py --selftest              # headless logic tests (no window)
python gs_cropper.py scene.ply --smoketest   # drives the GUI end-to-end and verifies the split
```

## Acknowledgements

Built with [Open3D](http://www.open3d.org/) for visualization and [plyfile](https://github.com/dranjan/python-plyfile) for lossless PLY I/O. Interaction design inspired by [CloudCompare](https://www.cloudcompare.org/)'s segment tool.
