"""
3DGS Cropping Tool
==================
CloudCompare-style "segment" tool for 3D Gaussian Splatting PLY files.

The gaussians are displayed as a point cloud (colored from the SH DC term).
Orbit/pan/zoom freely or use the view preset buttons, then draw a 2D polygon
on top of the current view. Every gaussian whose screen projection falls
inside the polygon is selected (an infinite prism through the scene, like
CloudCompare's scissors tool). You can then delete the selection, keep only
the selection, or save either part as a new 3DGS PLY with all original
gaussian attributes preserved.

Usage:
    python gs_cropper.py [scene.ply]

Controls:
    Mouse drag        rotate            (Open3D default navigation)
    P / button        start polygon selection (camera freezes)
    Left click        add polygon vertex
    Right click/Enter close polygon and compute selection
    Backspace         remove last polygon vertex
    Esc               cancel polygon / selection
"""

import os
import sys
import threading
import time

import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering
from plyfile import PlyData, PlyElement

SH_C0 = 0.28209479177387814
HIGHLIGHT_COLOR = (1.0, 0.25, 0.0)
WINDOW_TITLE = "3DGS Cropping Tool"


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

_PLY_SCALAR_TYPES = {
    "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "<i2", "int16": "<i2", "ushort": "<u2", "uint16": "<u2",
    "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4",
}


def _read_gs_ply_fast(path, progress_cb):
    """Chunked reader for the common 3DGS layout (binary_little_endian, a
    single 'vertex' element, scalar properties only) with real progress
    reporting. Raises ValueError for anything else."""
    with open(path, "rb") as fh:
        line = fh.readline().strip()
        if line != b"ply":
            raise ValueError("not a ply file")
        comments = []
        elements = []  # (name, count, [(prop_name, np_type), ...])
        while True:
            raw = fh.readline()
            if not raw:
                raise ValueError("unexpected end of header")
            line = raw.decode("ascii", "replace").strip()
            if line == "end_header":
                break
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "format":
                if parts[1] != "binary_little_endian":
                    raise ValueError(f"unsupported format {parts[1]}")
            elif parts[0] == "comment":
                comments.append(line[len("comment "):])
            elif parts[0] == "element":
                elements.append((parts[1], int(parts[2]), []))
            elif parts[0] == "property":
                if parts[1] == "list" or not elements:
                    raise ValueError("list properties not supported here")
                elements[-1][2].append((parts[-1], _PLY_SCALAR_TYPES[parts[1]]))
        if len(elements) != 1 or elements[0][0] != "vertex":
            raise ValueError("expected a single vertex element")
        _, count, props = elements[0]
        dtype = np.dtype(props)
        data = np.empty(count, dtype=dtype)
        chunk = max(count // 100, 65536)
        done = 0
        while done < count:
            n = min(chunk, count - done)
            got = np.fromfile(fh, dtype=dtype, count=n)
            if len(got) != n:
                raise ValueError("file truncated")
            data[done:done + n] = got
            done += n
            progress_cb(done / count)
    return data, comments


class GaussianModel:
    """A 3DGS PLY loaded as a structured numpy array, all attributes kept."""

    def __init__(self, path, progress_cb=None):
        cb = progress_cb or (lambda frac: None)
        self.path = path
        try:
            self.data, self.comments = _read_gs_ply_fast(path, cb)
        except ValueError:
            # uncommon layout (ascii, big endian, list props, extra elements):
            # let plyfile handle it, without granular progress
            ply = PlyData.read(path, mmap=False)
            self.data = np.array(ply["vertex"].data)
            self.comments = list(ply.comments)
            cb(1.0)
        names = self.data.dtype.names
        self.xyz = np.stack(
            [self.data["x"], self.data["y"], self.data["z"]], axis=1
        ).astype(np.float64)
        self.rgb = self._compute_colors(names)

    def _compute_colors(self, names):
        if {"f_dc_0", "f_dc_1", "f_dc_2"} <= set(names):
            rgb = 0.5 + SH_C0 * np.stack(
                [self.data["f_dc_0"], self.data["f_dc_1"], self.data["f_dc_2"]],
                axis=1,
            ).astype(np.float64)
        elif {"red", "green", "blue"} <= set(names):
            rgb = np.stack(
                [self.data["red"], self.data["green"], self.data["blue"]], axis=1
            ).astype(np.float64) / 255.0
        else:
            rgb = np.full((len(self.data), 3), 0.7)
        return np.clip(rgb, 0.0, 1.0)

    def save(self, path, indices):
        sub = self.data[np.sort(indices)]
        comments = self._updated_bounds_comments(sub)
        el = PlyElement.describe(sub, "vertex")
        PlyData([el], text=False, byte_order="<", comments=comments).write(path)

    def _updated_bounds_comments(self, sub):
        """Refresh minx/maxx/... metadata comments (if present) for the subset."""
        bounds = {
            "minx": sub["x"].min(), "miny": sub["y"].min(), "minz": sub["z"].min(),
            "maxx": sub["x"].max(), "maxy": sub["y"].max(), "maxz": sub["z"].max(),
        }
        out = []
        for c in self.comments:
            parts = c.split()
            if len(parts) == 2 and parts[0] in bounds:
                out.append(f"{parts[0]} {bounds[parts[0]]:.7f}")
            else:
                out.append(c)
        return out


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def points_in_polygon(px, py, poly):
    """Vectorized even-odd point-in-polygon test. poly: (N,2) array."""
    inside = np.zeros(len(px), dtype=bool)
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        crosses = (yi > py) != (yj > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_at = (xj - xi) * (py - yi) / (yj - yi + 1e-300) + xi
        inside ^= crosses & (px < x_at)
        j = i
    return inside


def project_to_screen(xyz, view, proj, width, height):
    """Project world points to widget pixel coords. Returns (sx, sy, in_front)."""
    vp = proj @ view
    h = np.empty((len(xyz), 4))
    h[:, :3] = xyz
    h[:, 3] = 1.0
    clip = h @ vp.T
    w = clip[:, 3]
    in_front = w > 1e-12
    w_safe = np.where(in_front, w, 1.0)
    sx = (clip[:, 0] / w_safe * 0.5 + 0.5) * width
    sy = (1.0 - (clip[:, 1] / w_safe * 0.5 + 0.5)) * height
    return sx, sy, in_front


# ---------------------------------------------------------------------------
# GUI application
# ---------------------------------------------------------------------------

class CropApp:
    MODE_IDLE = 0
    MODE_DRAWING = 1
    MODE_SELECTED = 2

    def __init__(self, ply_path=None):
        self.model = None
        self.active_idx = None          # indices into model.data currently alive
        self.sel_mask = None            # bool mask over active_idx
        self.undo_stack = []
        self.mode = self.MODE_IDLE
        self.poly_pts = []              # widget-local (x, y) pixels
        self._busy = False

        app = gui.Application.instance
        app.initialize()
        self.window = app.create_window(WINDOW_TITLE, 1500, 950)
        self.em = self.window.theme.font_size
        self._drop_hwnd = None

        self.scene_widget = gui.SceneWidget()
        self.scene_widget.scene = rendering.Open3DScene(self.window.renderer)
        self.scene_widget.scene.set_background([0.12, 0.12, 0.12, 1.0])
        self.scene_widget.set_on_mouse(self._on_mouse)
        self.scene_widget.set_on_key(self._on_key)
        self.window.add_child(self.scene_widget)

        self.mat = rendering.MaterialRecord()
        self.mat.shader = "defaultUnlit"
        self.mat.point_size = 2.0

        self.line_mat = rendering.MaterialRecord()
        self.line_mat.shader = "unlitLine"
        self.line_mat.line_width = 3.0

        self._build_panel()
        self.window.set_on_layout(self._on_layout)
        self._enable_drag_drop()

        if ply_path:
            self._load(ply_path)

    # ------------------------------------------------------------------ drag & drop

    def _enable_drag_drop(self):
        """Accept .ply files dropped onto the window (Windows only).
        Open3D's GUI has no drop API, so hook the native window directly."""
        if sys.platform != "win32":
            return
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        shell32 = ctypes.windll.shell32
        comctl32 = ctypes.windll.comctl32
        app = gui.Application.instance

        LRESULT = ctypes.c_ssize_t
        SUBCLASSPROC = ctypes.WINFUNCTYPE(
            LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM,
            wintypes.LPARAM, ctypes.c_size_t, ctypes.c_size_t,
        )
        comctl32.DefSubclassProc.restype = LRESULT
        comctl32.DefSubclassProc.argtypes = [
            wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
        ]
        comctl32.SetWindowSubclass.argtypes = [
            wintypes.HWND, SUBCLASSPROC, ctypes.c_size_t, ctypes.c_size_t,
        ]
        shell32.DragQueryFileW.argtypes = [
            ctypes.c_void_p, wintypes.UINT, ctypes.c_wchar_p, wintypes.UINT,
        ]
        shell32.DragAcceptFiles.argtypes = [wintypes.HWND, wintypes.BOOL]
        shell32.DragFinish.argtypes = [ctypes.c_void_p]
        WM_DROPFILES = 0x0233

        def find_hwnd():
            pid = os.getpid()
            found = []
            ENUMPROC = ctypes.WINFUNCTYPE(
                wintypes.BOOL, wintypes.HWND, wintypes.LPARAM
            )

            def cb(hwnd, _):
                wpid = wintypes.DWORD()
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(wpid))
                if wpid.value == pid and user32.IsWindowVisible(hwnd):
                    n = user32.GetWindowTextLengthW(hwnd)
                    buf = ctypes.create_unicode_buffer(n + 1)
                    user32.GetWindowTextW(hwnd, buf, n + 1)
                    if WINDOW_TITLE in buf.value:
                        found.append(hwnd)
                return True

            user32.EnumWindows(ENUMPROC(cb), 0)
            return found[0] if found else None

        def handle_drop(hdrop):
            paths = []
            count = shell32.DragQueryFileW(hdrop, 0xFFFFFFFF, None, 0)
            for i in range(count):
                n = shell32.DragQueryFileW(hdrop, i, None, 0)
                buf = ctypes.create_unicode_buffer(n + 1)
                shell32.DragQueryFileW(hdrop, i, buf, n + 1)
                paths.append(buf.value)
            shell32.DragFinish(hdrop)
            ply = next((p for p in paths if p.lower().endswith(".ply")), None)
            if ply is None:
                app.post_to_main_thread(
                    self.window,
                    lambda: self._set_status("Only .ply files can be loaded."),
                )
            else:
                app.post_to_main_thread(self.window, lambda: self._load(ply))

        def subclass_proc(hwnd, msg, wparam, lparam, uid, ref):
            if msg == WM_DROPFILES:
                try:
                    handle_drop(wparam)
                except Exception as e:
                    print(f"drop failed: {e}")
                return 0
            return comctl32.DefSubclassProc(hwnd, msg, wparam, lparam)

        proc = SUBCLASSPROC(subclass_proc)
        self._drop_refs = (proc,)  # must outlive the window or the proc crashes

        def install(attempt=0):
            hwnd = find_hwnd()
            if hwnd is None:
                if attempt < 20:  # native window may not exist yet; retry
                    threading.Timer(
                        0.5,
                        lambda: app.post_to_main_thread(
                            self.window, lambda: install(attempt + 1)
                        ),
                    ).start()
                return
            try:
                MSGFLT_ALLOW = 1
                user32.ChangeWindowMessageFilterEx(
                    hwnd, WM_DROPFILES, MSGFLT_ALLOW, None
                )
                user32.ChangeWindowMessageFilterEx(hwnd, 0x0049, MSGFLT_ALLOW, None)
            except Exception:
                pass  # only needed when running elevated
            shell32.DragAcceptFiles(hwnd, True)
            comctl32.SetWindowSubclass(hwnd, proc, 1, 0)
            self._drop_hwnd = hwnd

        app.post_to_main_thread(self.window, install)

    def _simulate_drop(self, path):
        """Send ourselves a WM_DROPFILES for `path` (smoke test only)."""
        import ctypes
        import struct
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        user32 = ctypes.windll.user32
        kernel32.GlobalAlloc.restype = ctypes.c_void_p
        kernel32.GlobalLock.restype = ctypes.c_void_p
        kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
        kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
        user32.SendMessageW.argtypes = [
            wintypes.HWND, wintypes.UINT, ctypes.c_void_p, wintypes.LPARAM,
        ]
        wide = (os.path.abspath(path) + "\0\0").encode("utf-16-le")
        header = struct.pack("<IiiII", 20, 0, 0, 0, 1)  # DROPFILES, fWide=1
        payload = header + wide
        GHND = 0x0042
        h = kernel32.GlobalAlloc(GHND, len(payload))
        p = kernel32.GlobalLock(h)
        ctypes.memmove(p, payload, len(payload))
        kernel32.GlobalUnlock(h)
        user32.SendMessageW(self._drop_hwnd, 0x0233, h, 0)

    # ------------------------------------------------------------------ smoke test

    def run_smoketest(self):
        """Drive the GUI programmatically: front view -> polygon over the upper
        half -> delete -> save. Exercises the real camera-matrix path."""
        app = gui.Application.instance

        def wait_until_loaded():
            while self.model is None or self._busy:
                time.sleep(0.5)
            time.sleep(1.0)  # let the first frame render
            app.post_to_main_thread(self.window, step2)

        def step2():
            f = self.scene_widget.frame
            print(f"[smoke] frame {f.width}x{f.height}")
            self._set_view("Front")

            def step3():
                cam = self.scene_widget.scene.camera
                view = np.asarray(cam.get_view_matrix(), dtype=np.float64)
                proj = np.asarray(cam.get_projection_matrix(), dtype=np.float64)
                print("[smoke] view:\n", np.round(view, 3))
                print("[smoke] proj:\n", np.round(proj, 3))
                sx, sy, fr = project_to_screen(
                    self.model.xyz[self.active_idx], view, proj, f.width, f.height
                )
                print(f"[smoke] in_front: {fr.mean():.3f}")
                print(f"[smoke] sx pct: {np.percentile(sx[fr], [1, 50, 99])}")
                print(f"[smoke] sy pct: {np.percentile(sy[fr], [1, 50, 99])}")
                self.mode = self.MODE_DRAWING
                # rectangle from top of viewport down to the median projected y:
                # should select close to half the points
                y_mid = float(np.median(sy[fr]))
                self.poly_pts = [
                    (-10.0, -10.0),
                    (f.width + 10.0, -10.0),
                    (f.width + 10.0, y_mid),
                    (-10.0, y_mid),
                ]
                self._update_overlay()
                self._close_polygon()
                n_sel = int(self.sel_mask.sum())
                n_total = len(self.active_idx)
                frac = n_sel / n_total
                print(f"[smoke] selected {n_sel:,} of {n_total:,} ({frac:.1%})")
                assert 0.3 < frac < 0.7, "expected roughly half the points"
                sel_idx = self.active_idx[self.sel_mask]
                self._apply_selection(keep_inside=False)
                assert len(self.active_idx) == n_total - n_sel
                out_sel = os.path.join(
                    os.path.dirname(os.path.abspath(self.model.path)),
                    "_smoke_selected.ply",
                )
                out_rest = out_sel.replace("_selected", "_rest")
                self.model.save(out_sel, sel_idx)
                self.model.save(out_rest, self.active_idx)
                a = PlyData.read(out_sel, mmap=False)["vertex"].count
                b = PlyData.read(out_rest, mmap=False)["vertex"].count
                print(f"[smoke] saved {a:,} + {b:,} = {a + b:,} (orig {len(self.model.data):,})")
                assert a + b == len(self.model.data)
                self._undo()
                assert len(self.active_idx) == n_total
                print("[smoke] crop pipeline OK")
                if sys.platform == "win32" and self._drop_hwnd:
                    path = self.model.path
                    self.model = None  # prove the drop actually reloads
                    self._simulate_drop(path)

                    def wait_drop():
                        t0 = time.time()
                        while self.model is None or self._busy:
                            time.sleep(0.2)
                            assert time.time() - t0 < 120, "drop load timed out"

                        def check():
                            assert len(self.active_idx) == n_total
                            print("[smoke] drag-drop reload OK")
                            app.quit()

                        app.post_to_main_thread(self.window, check)

                    threading.Thread(target=wait_drop, daemon=True).start()
                else:
                    print("[smoke] drag-drop skipped (no hwnd)")
                    app.post_to_main_thread(self.window, app.quit)

            threading.Timer(
                1.0, lambda: app.post_to_main_thread(self.window, step3)
            ).start()

        threading.Thread(target=wait_until_loaded, daemon=True).start()

    # ------------------------------------------------------------------ UI

    def _build_panel(self):
        em = self.em
        self.panel = gui.ScrollableVert(
            0.4 * em, gui.Margins(0.7 * em, 0.7 * em, 0.7 * em, 0.7 * em)
        )

        # --- file ---
        self.panel.add_child(gui.Label("File"))
        h = gui.Horiz(0.4 * em)
        b_open = gui.Button("Open...")
        b_open.set_on_clicked(self._on_open)
        b_save = gui.Button("Save as...")
        b_save.set_on_clicked(lambda: self._save_dialog(self._all_active, "scene"))
        h.add_child(b_open)
        h.add_child(b_save)
        self.panel.add_child(h)

        # --- views ---
        self.panel.add_fixed(0.5 * em)
        self.panel.add_child(gui.Label("Views"))
        up_row = gui.Horiz(0.4 * em)
        up_row.add_child(gui.Label("Up axis:"))
        self.up_combo = gui.Combobox()
        for item in ("+Z", "-Z", "+Y", "-Y"):
            self.up_combo.add_item(item)
        up_row.add_child(self.up_combo)
        self.panel.add_child(up_row)
        for row in (("Top", "Bottom"), ("Front", "Back"), ("Left", "Right")):
            h = gui.Horiz(0.4 * em)
            for name in row:
                b = gui.Button(name)
                b.set_on_clicked(lambda n=name: self._set_view(n))
                h.add_child(b)
            self.panel.add_child(h)
        b_fit = gui.Button("Fit / reset view")
        b_fit.set_on_clicked(self._fit_view)
        self.panel.add_child(b_fit)

        size_row = gui.Horiz(0.4 * em)
        size_row.add_child(gui.Label("Point size:"))
        slider = gui.Slider(gui.Slider.INT)
        slider.set_limits(1, 8)
        slider.int_value = 2
        slider.set_on_value_changed(self._on_point_size)
        size_row.add_child(slider)
        self.panel.add_child(size_row)

        # --- polygon selection ---
        self.panel.add_fixed(0.5 * em)
        self.panel.add_child(gui.Label("Polygon selection"))
        self.b_poly = gui.Button("Start polygon (P)")
        self.b_poly.set_on_clicked(self._toggle_polygon_mode)
        self.panel.add_child(self.b_poly)
        h = gui.Horiz(0.4 * em)
        self.b_close = gui.Button("Close polygon")
        self.b_close.set_on_clicked(self._close_polygon)
        self.b_cancel = gui.Button("Cancel (Esc)")
        self.b_cancel.set_on_clicked(self._cancel_selection)
        h.add_child(self.b_close)
        h.add_child(self.b_cancel)
        self.panel.add_child(h)

        self.panel.add_fixed(0.3 * em)
        self.panel.add_child(gui.Label("With selection:"))
        self.b_del_in = gui.Button("Delete selected")
        self.b_del_in.set_on_clicked(lambda: self._apply_selection(keep_inside=False))
        self.b_keep_in = gui.Button("Keep only selected")
        self.b_keep_in.set_on_clicked(lambda: self._apply_selection(keep_inside=True))
        self.b_save_in = gui.Button("Save selected as...")
        self.b_save_in.set_on_clicked(
            lambda: self._save_dialog(self._selected_indices, "selection")
        )
        self.b_save_out = gui.Button("Save unselected as...")
        self.b_save_out.set_on_clicked(
            lambda: self._save_dialog(self._unselected_indices, "rest")
        )
        for b in (self.b_del_in, self.b_keep_in, self.b_save_in, self.b_save_out):
            self.panel.add_child(b)

        self.b_undo = gui.Button("Undo")
        self.b_undo.set_on_clicked(self._undo)
        self.panel.add_child(self.b_undo)

        # --- noise removal ---
        self.panel.add_fixed(0.5 * em)
        self.panel.add_child(gui.Label("Noise (statistical outliers)"))
        h = gui.Horiz(0.4 * em)
        h.add_child(gui.Label("Neighbors:"))
        self.ne_neighbors = gui.NumberEdit(gui.NumberEdit.INT)
        self.ne_neighbors.int_value = 20
        h.add_child(self.ne_neighbors)
        self.panel.add_child(h)
        h = gui.Horiz(0.4 * em)
        h.add_child(gui.Label("Std ratio:"))
        self.ne_std = gui.NumberEdit(gui.NumberEdit.DOUBLE)
        self.ne_std.double_value = 2.0
        h.add_child(self.ne_std)
        self.panel.add_child(h)
        self.b_outliers = gui.Button("Find outliers (select them)")
        self.b_outliers.set_on_clicked(self._find_outliers)
        self.panel.add_child(self.b_outliers)

        # --- status ---
        self.panel.add_fixed(0.5 * em)
        self.status = gui.Label(
            "Open a 3DGS .ply file to begin\n(or drag & drop one here)."
        )
        self.panel.add_child(self.status)
        self.progress = gui.ProgressBar()
        self.progress.visible = False
        self.panel.add_child(self.progress)

        self.window.add_child(self.panel)
        self._update_buttons()

    def _on_layout(self, ctx):
        r = self.window.content_rect
        panel_w = int(15 * self.em)
        self.scene_widget.frame = gui.Rect(r.x, r.y, r.width - panel_w, r.height)
        self.panel.frame = gui.Rect(
            r.x + r.width - panel_w, r.y, panel_w, r.height
        )

    def _set_status(self, text):
        self.status.text = text
        self.window.set_needs_layout()

    def _update_buttons(self):
        drawing = self.mode == self.MODE_DRAWING
        selected = self.mode == self.MODE_SELECTED
        self.b_poly.text = "Finish drawing (P)" if drawing else "Start polygon (P)"
        self.b_close.enabled = drawing and len(self.poly_pts) >= 3
        self.b_cancel.enabled = drawing or selected
        for b in (self.b_del_in, self.b_keep_in, self.b_save_in, self.b_save_out):
            b.enabled = selected and not self._busy
        self.b_undo.enabled = len(self.undo_stack) > 0 and not self._busy
        self.b_outliers.enabled = (
            self.model is not None and not self._busy and not drawing
        )

    # ------------------------------------------------------------------ load / save

    def _on_open(self):
        dlg = gui.FileDialog(gui.FileDialog.OPEN, "Open 3DGS PLY", self.window.theme)
        dlg.add_filter(".ply", "PLY files (.ply)")
        dlg.set_on_cancel(self.window.close_dialog)

        def on_done(path):
            self.window.close_dialog()
            self._load(path)

        dlg.set_on_done(on_done)
        self.window.show_dialog(dlg)

    def _load(self, path):
        if self._busy:
            return
        self._busy = True
        size_mb = os.path.getsize(path) / 1e6
        self._set_status(f"Loading {os.path.basename(path)} ({size_mb:,.0f} MB) ...")
        self.progress.value = 0.0
        self.progress.visible = True
        self.window.set_needs_layout()
        self._update_buttons()
        app = gui.Application.instance
        last_shown = [0.0]

        def report(frac):
            if frac - last_shown[0] < 0.02 and frac < 1.0:
                return
            last_shown[0] = frac

            def update():
                self.progress.value = frac

            app.post_to_main_thread(self.window, update)

        def work():
            t0 = time.perf_counter()
            try:
                model = GaussianModel(path, progress_cb=report)
            except Exception as e:
                def fail():
                    self._busy = False
                    self.progress.visible = False
                    self._set_status(f"Failed to load:\n{e}")
                    self._update_buttons()

                app.post_to_main_thread(self.window, fail)
                return
            dt = time.perf_counter() - t0

            def done():
                self.model = model
                self.active_idx = np.arange(len(model.data))
                self.undo_stack = []
                self.sel_mask = None
                self.mode = self.MODE_IDLE
                self.poly_pts = []
                self._remove_overlay()
                self._rebuild_cloud()
                self._fit_view()
                self._busy = False
                self.progress.visible = False
                self._set_status(
                    f"{os.path.basename(path)}\n"
                    f"{len(self.active_idx):,} gaussians (loaded in {dt:.1f}s)"
                )
                self._update_buttons()

            app.post_to_main_thread(self.window, done)

        threading.Thread(target=work, daemon=True).start()

    def _all_active(self):
        return self.model.data, self.active_idx

    def _selected_indices(self):
        return self.model.data, self.active_idx[self.sel_mask]

    def _unselected_indices(self):
        return self.model.data, self.active_idx[~self.sel_mask]

    def _save_dialog(self, index_getter, default_stem):
        if self.model is None or self._busy:
            return
        dlg = gui.FileDialog(gui.FileDialog.SAVE, "Save as PLY", self.window.theme)
        dlg.add_filter(".ply", "PLY files (.ply)")
        base = os.path.splitext(self.model.path)[0]
        dlg.set_path(f"{base}_{default_stem}.ply")
        dlg.set_on_cancel(self.window.close_dialog)

        def on_done(path):
            self.window.close_dialog()
            if not path.lower().endswith(".ply"):
                path += ".ply"
            _, idx = index_getter()
            if len(idx) == 0:
                self._set_status("Nothing to save (0 points).")
                return
            self._set_status(f"Saving {len(idx):,} gaussians ...")

            def work():
                self.model.save(path, idx)
                gui.Application.instance.post_to_main_thread(
                    self.window,
                    lambda: self._set_status(
                        f"Saved {len(idx):,} gaussians to\n{os.path.basename(path)}"
                    ),
                )

            threading.Thread(target=work, daemon=True).start()

        dlg.set_on_done(on_done)
        self.window.show_dialog(dlg)

    # ------------------------------------------------------------------ rendering

    def _rebuild_cloud(self):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(self.model.xyz[self.active_idx])
        cols = self.model.rgb[self.active_idx]
        if self.sel_mask is not None and self.sel_mask.any():
            cols = cols.copy()
            cols[self.sel_mask] = HIGHLIGHT_COLOR
        pcd.colors = o3d.utility.Vector3dVector(cols)
        scene = self.scene_widget.scene
        if scene.has_geometry("cloud"):
            scene.remove_geometry("cloud")
        scene.add_geometry("cloud", pcd, self.mat)
        self._bbox = pcd.get_axis_aligned_bounding_box()

    def _on_point_size(self, value):
        self.mat.point_size = float(int(value))
        self.scene_widget.scene.update_material(self.mat)

    # ------------------------------------------------------------------ camera

    def _up_vector(self):
        return {
            "+Z": np.array([0.0, 0.0, 1.0]),
            "-Z": np.array([0.0, 0.0, -1.0]),
            "+Y": np.array([0.0, 1.0, 0.0]),
            "-Y": np.array([0.0, -1.0, 0.0]),
        }[self.up_combo.selected_text]

    def _fit_view(self):
        if self.model is None:
            return
        self.scene_widget.setup_camera(60.0, self._bbox, self._bbox.get_center())
        self._widen_far_plane()

    def _widen_far_plane(self):
        f = self.scene_widget.frame
        aspect = max(f.width, 1) / max(f.height, 1)
        diag = float(np.linalg.norm(self._bbox.get_extent())) or 1.0
        self.scene_widget.scene.camera.set_projection(
            60.0, aspect, diag * 1e-3, diag * 50.0,
            rendering.Camera.FovType.Vertical,
        )

    def _set_view(self, name):
        if self.model is None:
            return
        u = self._up_vector()
        # pick a horizontal reference axis not parallel to up
        f0 = np.array([0.0, -1.0, 0.0])
        if abs(np.dot(u, f0)) > 0.9:
            f0 = np.array([0.0, 0.0, -1.0])
        r0 = np.cross(f0, u)
        r0 /= np.linalg.norm(r0)
        f0 = np.cross(u, r0)
        directions = {
            "Top": (u, f0),
            "Bottom": (-u, -f0),
            "Front": (f0, u),
            "Back": (-f0, u),
            "Left": (-r0, u),
            "Right": (r0, u),
        }
        d, cam_up = directions[name]
        center = self._bbox.get_center()
        dist = float(np.linalg.norm(self._bbox.get_extent())) * 0.9
        eye = center + d * dist
        self._widen_far_plane()
        self.scene_widget.scene.camera.look_at(center, eye, cam_up)
        self.scene_widget.force_redraw()

    # ------------------------------------------------------------------ polygon overlay

    def _screen_to_world(self, pts2d):
        cam = self.scene_widget.scene.camera
        view = np.asarray(cam.get_view_matrix(), dtype=np.float64)
        proj = np.asarray(cam.get_projection_matrix(), dtype=np.float64)
        vp = proj @ view
        inv = np.linalg.inv(vp)
        f = self.scene_widget.frame
        R = view[:3, :3]
        t = view[:3, 3]
        eye = -R.T @ t
        fwd = -view[2, :3]
        fwd = fwd / np.linalg.norm(fwd)
        diag = float(np.linalg.norm(self._bbox.get_extent())) or 1.0
        # find a depth in front of the camera that is inside the clip volume
        z_ndc = None
        d = diag * 0.01
        for _ in range(20):
            p = np.append(eye + fwd * d, 1.0)
            clip = vp @ p
            if clip[3] > 1e-9:
                z = clip[2] / clip[3]
                if -0.999 < z < 0.999:
                    z_ndc = z
                    break
            d *= 2.0
        if z_ndc is None:
            z_ndc = 0.5
        out = []
        for x, y in pts2d:
            ndc = np.array(
                [2.0 * x / max(f.width, 1) - 1.0,
                 1.0 - 2.0 * y / max(f.height, 1),
                 z_ndc, 1.0]
            )
            w = inv @ ndc
            out.append(w[:3] / w[3])
        return np.array(out)

    def _update_overlay(self, cursor=None):
        pts = list(self.poly_pts)
        if cursor is not None:
            pts.append(cursor)
        scene = self.scene_widget.scene
        if len(pts) < 2:
            self._remove_overlay()
            return
        world = self._screen_to_world(pts)
        lines = [[i, i + 1] for i in range(len(world) - 1)]
        if len(pts) >= 3:
            lines.append([len(world) - 1, 0])
        ls = o3d.geometry.LineSet()
        ls.points = o3d.utility.Vector3dVector(world)
        ls.lines = o3d.utility.Vector2iVector(lines)
        ls.paint_uniform_color([1.0, 0.1, 0.1])
        if scene.has_geometry("poly"):
            scene.remove_geometry("poly")
        scene.add_geometry("poly", ls, self.line_mat)
        self.scene_widget.force_redraw()

    def _remove_overlay(self):
        scene = self.scene_widget.scene
        if scene.has_geometry("poly"):
            scene.remove_geometry("poly")
            self.scene_widget.force_redraw()

    # ------------------------------------------------------------------ selection logic

    def _toggle_polygon_mode(self):
        if self.mode == self.MODE_DRAWING:
            self._close_polygon()
        else:
            if self.model is None or self._busy:
                return
            self._clear_selection()
            self.mode = self.MODE_DRAWING
            self.poly_pts = []
            self._set_status(
                "Drawing polygon (camera frozen).\n"
                "Left click: add vertex\n"
                "Right click / Enter: close\n"
                "Backspace: undo vertex\nEsc: cancel"
            )
            self._update_buttons()

    def _close_polygon(self):
        if self.mode != self.MODE_DRAWING or len(self.poly_pts) < 3:
            return
        cam = self.scene_widget.scene.camera
        view = np.asarray(cam.get_view_matrix(), dtype=np.float64)
        proj = np.asarray(cam.get_projection_matrix(), dtype=np.float64)
        f = self.scene_widget.frame
        pts = self.model.xyz[self.active_idx]
        sx, sy, in_front = project_to_screen(pts, view, proj, f.width, f.height)
        poly = np.array(self.poly_pts, dtype=np.float64)
        self.sel_mask = points_in_polygon(sx, sy, poly) & in_front
        n = int(self.sel_mask.sum())
        self.mode = self.MODE_SELECTED
        self._update_overlay()
        self._rebuild_cloud()
        self._set_status(
            f"Selected {n:,} / {len(self.active_idx):,} gaussians.\n"
            "Delete, keep, or save them - or Esc to cancel."
        )
        self._update_buttons()

    def _cancel_selection(self):
        self._clear_selection()
        self._set_status(f"{len(self.active_idx):,} gaussians")
        self._update_buttons()

    def _clear_selection(self):
        had_sel = self.sel_mask is not None and self.sel_mask.any()
        self.mode = self.MODE_IDLE
        self.poly_pts = []
        self.sel_mask = None
        self._remove_overlay()
        if had_sel:
            self._rebuild_cloud()

    def _apply_selection(self, keep_inside):
        if self.mode != self.MODE_SELECTED or self.sel_mask is None:
            return
        self.undo_stack.append(self.active_idx)
        if len(self.undo_stack) > 20:
            self.undo_stack.pop(0)
        mask = self.sel_mask if keep_inside else ~self.sel_mask
        self.active_idx = self.active_idx[mask]
        self.mode = self.MODE_IDLE
        self.poly_pts = []
        self.sel_mask = None
        self._remove_overlay()
        self._rebuild_cloud()
        verb = "Kept" if keep_inside else "Remaining:"
        self._set_status(f"{verb} {len(self.active_idx):,} gaussians")
        self._update_buttons()

    def _undo(self):
        if not self.undo_stack:
            return
        self._clear_selection()
        self.active_idx = self.undo_stack.pop()
        self._rebuild_cloud()
        self._set_status(f"Undo: {len(self.active_idx):,} gaussians")
        self._update_buttons()

    # ------------------------------------------------------------------ outliers

    def _find_outliers(self):
        if self.model is None or self._busy:
            return
        self._busy = True
        self._clear_selection()
        nb = max(int(self.ne_neighbors.int_value), 1)
        std = max(float(self.ne_std.double_value), 0.01)
        self._set_status(
            f"Finding outliers ({nb} neighbors, std {std:g}) ...\n"
            "This can take a while on large scenes."
        )
        self._update_buttons()
        pts = self.model.xyz[self.active_idx]

        def work():
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pts)
            _, kept = pcd.remove_statistical_outlier(
                nb_neighbors=nb, std_ratio=std
            )
            mask = np.ones(len(pts), dtype=bool)
            mask[np.asarray(kept)] = False  # outliers = NOT kept

            def done():
                self._busy = False
                n = int(mask.sum())
                if n == 0:
                    self._set_status("No outliers found with these settings.")
                else:
                    self.sel_mask = mask
                    self.mode = self.MODE_SELECTED
                    self._rebuild_cloud()
                    self._set_status(
                        f"Selected {n:,} outliers (highlighted).\n"
                        "Delete, save, or Esc to cancel."
                    )
                self._update_buttons()

            gui.Application.instance.post_to_main_thread(self.window, done)

        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------------ input events

    def _on_mouse(self, event):
        if self.mode != self.MODE_DRAWING:
            return gui.Widget.EventCallbackResult.IGNORED
        # camera is frozen while drawing: consume everything
        if event.type == gui.MouseEvent.Type.BUTTON_DOWN:
            x = event.x - self.scene_widget.frame.x
            y = event.y - self.scene_widget.frame.y
            if event.is_button_down(gui.MouseButton.LEFT):
                self.poly_pts.append((float(x), float(y)))
                self._update_overlay()
                self._set_status(
                    f"Polygon: {len(self.poly_pts)} vertices.\n"
                    "Right click / Enter to close."
                )
                self._update_buttons()
            elif event.is_button_down(gui.MouseButton.RIGHT):
                if len(self.poly_pts) >= 3:
                    self._close_polygon()
        elif event.type == gui.MouseEvent.Type.MOVE and self.poly_pts:
            x = event.x - self.scene_widget.frame.x
            y = event.y - self.scene_widget.frame.y
            self._update_overlay(cursor=(float(x), float(y)))
        return gui.Widget.EventCallbackResult.CONSUMED

    def _on_key(self, event):
        if event.type != gui.KeyEvent.Type.DOWN:
            return gui.Widget.EventCallbackResult.IGNORED
        if event.key == gui.KeyName.P:
            self._toggle_polygon_mode()
            return gui.Widget.EventCallbackResult.CONSUMED
        if self.mode == self.MODE_DRAWING:
            if event.key == gui.KeyName.ENTER:
                self._close_polygon()
                return gui.Widget.EventCallbackResult.CONSUMED
            if event.key == gui.KeyName.BACKSPACE:
                if self.poly_pts:
                    self.poly_pts.pop()
                    self._update_overlay()
                    self._update_buttons()
                return gui.Widget.EventCallbackResult.CONSUMED
            if event.key == gui.KeyName.ESCAPE:
                self._cancel_selection()
                return gui.Widget.EventCallbackResult.CONSUMED
        elif self.mode == self.MODE_SELECTED:
            if event.key == gui.KeyName.ESCAPE:
                self._cancel_selection()
                return gui.Widget.EventCallbackResult.CONSUMED
        return gui.Widget.EventCallbackResult.IGNORED


# ---------------------------------------------------------------------------
# Self-test (headless logic check, no GUI)
# ---------------------------------------------------------------------------

def selftest():
    # point-in-polygon
    poly = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=float)
    px = np.array([5.0, 15.0, -1.0, 9.9, 5.0])
    py = np.array([5.0, 5.0, 5.0, 9.9, 10.5])
    got = points_in_polygon(px, py, poly)
    assert list(got) == [True, False, False, True, False], got

    # projection round trip with a simple look-at camera
    eye = np.array([0.0, 0.0, 10.0])
    view = np.eye(4)
    view[:3, 3] = -eye  # camera at +10z looking down -z
    fov, aspect, near, far = np.deg2rad(60), 1.0, 0.1, 100.0
    fy = 1.0 / np.tan(fov / 2)
    proj = np.array([
        [fy / aspect, 0, 0, 0],
        [0, fy, 0, 0],
        [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)],
        [0, 0, -1, 0],
    ])
    pts = np.array([[0, 0, 0], [0, 0, 20]])  # origin in front, one behind cam
    sx, sy, front = project_to_screen(pts, view, proj, 100, 100)
    assert front[0] and not front[1]
    assert abs(sx[0] - 50) < 1e-6 and abs(sy[0] - 50) < 1e-6

    # PLY save round-trip preserving all 3DGS attributes
    import tempfile
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2",
             "opacity", "scale_0", "scale_1", "scale_2",
             "rot_0", "rot_1", "rot_2", "rot_3"]
    dtype = np.dtype([(n, "<f4") for n in names])
    rng = np.random.default_rng(0)
    arr = np.zeros(100, dtype=dtype)
    for n in names:
        arr[n] = rng.normal(size=100).astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "src.ply")
        el = PlyElement.describe(arr, "vertex")
        PlyData([el], text=False, byte_order="<",
                comments=["minx 0.0", "source test"]).write(src)
        m = GaussianModel(src)
        assert len(m.data) == 100 and m.data.dtype == dtype
        keep = np.arange(0, 100, 3)
        dst = os.path.join(td, "dst.ply")
        m.save(dst, keep)
        m2 = PlyData.read(dst, mmap=False)
        assert len(m2["vertex"].data) == len(keep)
        assert m2["vertex"].data.dtype == dtype
        for n in names:
            assert np.array_equal(m2["vertex"].data[n], arr[keep][n]), n
        assert any(c.startswith("minx") for c in m2.comments)
        assert "source test" in m2.comments
    print("selftest OK")


def main():
    if "--selftest" in sys.argv:
        selftest()
        return
    path = next((a for a in sys.argv[1:] if not a.startswith("-")), None)
    if path and not os.path.isfile(path):
        print(f"File not found: {path}")
        sys.exit(1)
    app = CropApp(path)
    if "--smoketest" in sys.argv:
        app.run_smoketest()
    gui.Application.instance.run()


if __name__ == "__main__":
    main()
