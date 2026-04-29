#!/usr/bin/env python3
"""
Laser Ablation Simulator
========================
Tkinter UI with Matplotlib visualisation.

Dependencies: numpy, matplotlib, (optionally scipy for faster FFT convolution)
Install:  pip install numpy matplotlib scipy
"""

import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 – registers the 3-D projection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

try:
    from scipy.signal import fftconvolve as _scipy_fftconv
    _HAVE_SCIPY = True
except ImportError:
    _HAVE_SCIPY = False


# ──────────────────────────────────────────────────────────────────────────────

class LaserSimulator:
    """Interactive laser ablation depth-map simulator."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Laser Ablation Simulator")
        self.root.resizable(True, True)

        self.box_x: int = 100
        self.box_y: int = 20
        self.box_z: int = 1000
        self.depth_map = np.zeros((self.box_y, self.box_x), dtype=np.float64)

        self._build_controls()
        self._build_canvas()
        self._init_plot()

    # ─── UI construction ──────────────────────────────────────────────────────

    def _build_controls(self) -> None:
        ctrl = tk.Frame(self.root, padx=10, pady=10, bd=2, relief=tk.GROOVE)
        ctrl.pack(side=tk.LEFT, fill=tk.Y, padx=(6, 3), pady=6)

        # Mutable row counter shared by nested helpers
        row = [0]

        def next_row() -> int:
            r = row[0]; row[0] += 1; return r

        def sep() -> None:
            ttk.Separator(ctrl, orient="horizontal").grid(
                row=next_row(), column=0, columnspan=3, sticky=tk.EW, pady=5)

        def lbl_entry(text: str, var) -> None:
            r = next_row()
            tk.Label(ctrl, text=text, anchor=tk.W).grid(
                row=r, column=0, sticky=tk.W, pady=2)
            tk.Entry(ctrl, textvariable=var, width=10).grid(
                row=r, column=1, padx=4, sticky=tk.W)

        # ── Box dimensions ────────────────────────────────────────────
        box_dim_lf = tk.LabelFrame(ctrl, text="Box Dimensions (px)", padx=6, pady=4)
        box_dim_lf.grid(row=next_row(), column=0, columnspan=3, sticky=tk.EW, pady=3)

        bd_row = [0]
        def bdlbl(text: str, var) -> None:
            r = bd_row[0]; bd_row[0] += 1
            tk.Label(box_dim_lf, text=text, anchor=tk.W).grid(
                row=r, column=0, sticky=tk.W, pady=2)
            tk.Entry(box_dim_lf, textvariable=var, width=8).grid(
                row=r, column=1, padx=4, sticky=tk.W)

        self.box_x_var = tk.IntVar(value=100)
        bdlbl("X (width):", self.box_x_var)
        self.box_y_var = tk.IntVar(value=20)
        bdlbl("Y (height):", self.box_y_var)
        self.box_z_var = tk.IntVar(value=1000)
        bdlbl("Z (depth):", self.box_z_var)

        tk.Button(box_dim_lf, text="Apply", width=6,
                  command=self._apply_box_size).grid(
            row=bd_row[0], column=0, columnspan=2, pady=(4, 0))
        sep()

        # ── Laser / pulse parameters ──────────────────────────────────────────
        self.depth_var = tk.DoubleVar(value=1.0)
        lbl_entry("Removal Depth / Pulse (µm):", self.depth_var)

        self.spot_size_var = tk.DoubleVar(value=50.0)
        lbl_entry("Spot Size - Diameter (px):", self.spot_size_var)

        self.passes_var = tk.IntVar(value=1)
        lbl_entry("Number of Passes:", self.passes_var)

        self.laser_x_var = tk.DoubleVar(value=0.0)
        lbl_entry("Laser X Center (px):", self.laser_x_var)

        self.laser_y_var = tk.DoubleVar(value=-25.0)
        lbl_entry("Laser Y Center (px):", self.laser_y_var)

        sep()

        # ── Mode selector ─────────────────────────────────────────────────────
        self.mode_var = tk.StringVar(value="rectangle")
        mode_lf = tk.LabelFrame(ctrl, text="Firing Mode", padx=6, pady=4)
        mode_lf.grid(row=next_row(), column=0, columnspan=3, sticky=tk.EW, pady=3)
        tk.Radiobutton(mode_lf, text="Single Shot", variable=self.mode_var,
                       value="single", command=self._toggle_mode).pack(anchor=tk.W)
        tk.Radiobutton(mode_lf, text="Line Mode", variable=self.mode_var,
                       value="line", command=self._toggle_mode).pack(anchor=tk.W)
        tk.Radiobutton(mode_lf, text="Rectangle Mode", variable=self.mode_var,
                       value="rectangle", command=self._toggle_mode).pack(anchor=tk.W)

        # ── Line parameters (shown only in line mode) ─────────────────────────
        self._line_lf = tk.LabelFrame(ctrl, text="Line Parameters",
                                       padx=6, pady=4)
        self._line_lf.grid(row=next_row(), column=0, columnspan=3,
                            sticky=tk.EW, pady=3)

        line_row = [0]

        def llbl(text: str, var) -> None:
            r3 = line_row[0]; line_row[0] += 1
            tk.Label(self._line_lf, text=text, anchor=tk.W).grid(
                row=r3, column=0, sticky=tk.W, pady=2)
            tk.Entry(self._line_lf, textvariable=var, width=10).grid(
                row=r3, column=1, padx=4, sticky=tk.W)

        self.line_length_var = tk.DoubleVar(value=200.0)
        llbl("X Length (px):", self.line_length_var)

        self.line_pitch_var = tk.DoubleVar(value=20.0)
        llbl("Pitch (px):", self.line_pitch_var)

        # ── Rectangle parameters (shown only in rectangle mode) ───────────────
        self._rect_lf = tk.LabelFrame(ctrl, text="Rectangle Parameters",
                                       padx=6, pady=4)
        self._rect_lf.grid(row=next_row(), column=0, columnspan=3,
                            sticky=tk.EW, pady=3)

        rect_row = [0]

        def rlbl(text: str, var) -> None:
            r2 = rect_row[0]; rect_row[0] += 1
            tk.Label(self._rect_lf, text=text, anchor=tk.W).grid(
                row=r2, column=0, sticky=tk.W, pady=2)
            tk.Entry(self._rect_lf, textvariable=var, width=10).grid(
                row=r2, column=1, padx=4, sticky=tk.W)

        self.rect_x_var  = tk.DoubleVar(value=100.0)
        rlbl("Rectangle X Size (px):", self.rect_x_var)

        self.rect_y_var  = tk.DoubleVar(value=10.0)
        rlbl("Rectangle Y Size (px):", self.rect_y_var)

        self.x_pitch_var = tk.DoubleVar(value=5.0)
        rlbl("X Pitch (px):", self.x_pitch_var)

        self.y_pitch_var = tk.DoubleVar(value=5.0)
        rlbl("Y Pitch (px):", self.y_pitch_var)

        self._toggle_mode()
        sep()

        # ── Action buttons ────────────────────────────────────────────────────
        btn_row = tk.Frame(ctrl)
        btn_row.grid(row=next_row(), column=0, columnspan=3, pady=6)
        tk.Button(btn_row, text="  FIRE  ", bg="#cc2222", fg="white",
                  font=("Arial", 12, "bold"), relief=tk.RAISED,
                  command=self._fire).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_row, text="Reset", width=8,
                  command=self._reset).pack(side=tk.LEFT, padx=5)

        # ── Status labels ─────────────────────────────────────────────────────
        self._status_var = tk.StringVar(value="Ready — press FIRE to begin.")
        tk.Label(ctrl, textvariable=self._status_var, wraplength=255,
                 justify=tk.LEFT, fg="#1a5276").grid(
            row=next_row(), column=0, columnspan=3, pady=(4, 2))

        self._depth_info_var = tk.StringVar(value="Max depth: 0.00 µm")
        tk.Label(ctrl, textvariable=self._depth_info_var, fg="#1a5276").grid(
            row=next_row(), column=0, columnspan=3)

    def _build_canvas(self) -> None:
        viz = tk.Frame(self.root)
        viz.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(3, 6), pady=6)

        self._fig = Figure(figsize=(7, 7), dpi=95)
        self._ax  = self._fig.add_subplot(111, projection="3d")
        self._fig.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.04)

        self._mpl_canvas = FigureCanvasTkAgg(self._fig, master=viz)
        self._mpl_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(self._mpl_canvas, viz)
        toolbar.update()

    def _z_floor(self) -> float:
        """Z floor is the physical box depth (negative, going down)."""
        return -float(self.box_z)

    def _init_plot(self) -> None:
        """Create / recreate the 3-D box view (called on startup and box resize)."""
        ax = self._ax
        ax.clear()
        bx, by, zf = self.box_x, self.box_y, self._z_floor()
        self._draw_box_walls(bx, by, zf)
        self._draw_surface()
        ax.set_xlim(0, bx)
        ax.set_ylim(0, by)
        ax.set_zlim(zf, 0)
        ax.set_xlabel("X (px)")
        ax.set_ylabel("Y (px)")
        ax.set_zlabel("Depth (µm)")
        ax.set_title("Material – 3-D View", fontsize=11)
        ax.set_box_aspect([bx, by, abs(zf)])
        ax.view_init(elev=25, azim=-55)
        self._mpl_canvas.draw()

    def _draw_box_walls(self, bx: int, by: int, z_floor: float) -> None:
        """Draw the four side walls and floor of the box."""
        verts = [
            # floor
            [(0, 0, z_floor), (bx, 0, z_floor), (bx, by, z_floor), (0, by, z_floor)],
            # front wall  (y = 0)
            [(0, 0, 0), (bx, 0, 0), (bx, 0, z_floor), (0, 0, z_floor)],
            # back wall   (y = by)
            [(0, by, 0), (bx, by, 0), (bx, by, z_floor), (0, by, z_floor)],
            # left wall   (x = 0)
            [(0, 0, 0), (0, by, 0), (0, by, z_floor), (0, 0, z_floor)],
            # right wall  (x = bx)
            [(bx, 0, 0), (bx, by, 0), (bx, by, z_floor), (bx, 0, z_floor)],
        ]
        poly = Poly3DCollection(
            verts, alpha=0.15, facecolor="steelblue",
            edgecolor="dimgray", linewidth=0.5,
        )
        self._ax.add_collection3d(poly)

    def _draw_surface(self) -> None:
        """Plot the current depth map as a 3-D surface."""
        ax = self._ax
        bx, by = self.box_x, self.box_y
        # Always render at TARGET_PTS resolution per axis (downsample large,
        # keep full resolution for small boxes so fidelity is always consistent)
        TARGET_PTS = 400
        ix = np.round(np.linspace(0, by - 1, min(TARGET_PTS, by))).astype(int)
        iy = np.round(np.linspace(0, bx - 1, min(TARGET_PTS, bx))).astype(int)
        dm = self.depth_map[np.ix_(ix, iy)]
        rows, cols = dm.shape
        X = np.linspace(0, bx, cols)
        Y = np.linspace(0, by, rows)
        Xg, Yg = np.meshgrid(X, Y)
        Zg = -dm  # ablation is downward
        vmax = max(float(self.depth_map.max()), 1e-9)
        self._surf = ax.plot_surface(
            Xg, Yg, Zg,
            cmap="inferno",
            linewidth=0,
            antialiased=False,
            vmin=-vmax,
            vmax=0.0,
        )

    # ─── UI helpers ───────────────────────────────────────────────────────────

    def _toggle_mode(self) -> None:
        mode = self.mode_var.get()
        if mode == "rectangle":
            self._rect_lf.grid()
        else:
            self._rect_lf.grid_remove()
        if mode == "line":
            self._line_lf.grid()
        else:
            self._line_lf.grid_remove()

    def _apply_box_size(self) -> None:
        try:
            nx = int(self.box_x_var.get())
            ny = int(self.box_y_var.get())
            nz = int(self.box_z_var.get())
            if nx < 10 or ny < 10 or nz < 1:
                raise ValueError("too small")
        except (tk.TclError, ValueError):
            messagebox.showerror("Input Error",
                "X and Y must be integers ≥ 10; Z must be ≥ 1.")
            return
        self.box_x = nx
        self.box_y = ny
        self.box_z = nz
        self.depth_map = np.zeros((ny, nx), dtype=np.float64)
        self._init_plot()
        self._depth_info_var.set("Max depth: 0.00 µm")
        self._status_var.set(f"Box resized to {nx}×{ny}×{nz} px.")

    # ─── simulation core ──────────────────────────────────────────────────────

    @staticmethod
    def _make_disk_kernel(radius: float) -> np.ndarray:
        """Boolean circular kernel with the given radius."""
        r = int(np.ceil(radius))
        ax = np.arange(-r, r + 1)
        xx, yy = np.meshgrid(ax, ax)
        return ((xx ** 2 + yy ** 2) <= radius ** 2).astype(np.float64)

    def _add_single_pulse(self, cx: float, cy: float,
                           depth: float, radius: float) -> None:
        """Add a single cylindrical removal at (cx, cy)."""
        r   = int(np.ceil(radius))
        icx = int(round(cx))
        icy = int(round(cy))
        ix0 = max(0, icx - r);  ix1 = min(self.box_x, icx + r + 1)
        iy0 = max(0, icy - r);  iy1 = min(self.box_y, icy + r + 1)
        if ix0 >= ix1 or iy0 >= iy1:
            return
        xs = np.arange(ix0, ix1)
        ys = np.arange(iy0, iy1)
        xx, yy = np.meshgrid(xs, ys)
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
        self.depth_map[iy0:iy1, ix0:ix1][mask] += depth

    def _apply_conv_pulses(
        self,
        centers_x: np.ndarray, centers_y: np.ndarray,
        depth: float, radius: float, passes: int,
    ) -> int:
        """
        Convolve a set of pulse centres with the disk kernel and add to depth_map.
        Pulse centres may lie outside [0, box_size) — only the part of each
        kernel that overlaps the box is applied, so edge/off-edge behaviour is
        physically correct.
        """
        kernel = self._make_disk_kernel(radius)
        margin = int(np.ceil(radius))
        bx     = self.box_x
        by     = self.box_y

        # Discard centres whose kernel cannot reach the box at all
        in_range = (
            (centers_x >= -margin) & (centers_x < bx + margin) &
            (centers_y >= -margin) & (centers_y < by + margin)
        )
        cx_arr = np.round(centers_x[in_range]).astype(int)
        cy_arr = np.round(centers_y[in_range]).astype(int)
        if len(cx_arr) == 0:
            return 0

        # Build a padded pulse map so off-edge centres land in valid cells
        pw = bx + 2 * margin
        ph = by + 2 * margin
        pulse_map = np.zeros((ph, pw), dtype=np.float64)
        ix = cx_arr + margin
        iy = cy_arr + margin
        valid = (ix >= 0) & (ix < pw) & (iy >= 0) & (iy < ph)
        np.add.at(pulse_map, (iy[valid], ix[valid]), 1.0)

        if _HAVE_SCIPY:
            removal = _scipy_fftconv(pulse_map, kernel, mode="same")
        else:
            sh = (ph + kernel.shape[0] - 1, pw + kernel.shape[1] - 1)
            fp   = np.fft.rfft2(pulse_map, s=sh)
            fk   = np.fft.rfft2(kernel,    s=sh)
            full = np.fft.irfft2(fp * fk,  s=sh)
            kh, kw = kernel.shape[0] // 2, kernel.shape[1] // 2
            removal = full[kh: kh + ph, kw: kw + pw]

        removal_box = removal[margin: margin + by, margin: margin + bx]
        self.depth_map += np.round(np.clip(removal_box, 0.0, None)) * depth * passes
        return int(pulse_map.sum()) * passes

    def _add_rectangle(
        self,
        cx: float, cy: float,
        rx: float, ry: float,
        xp: float, yp: float,
        depth: float, radius: float,
        passes: int,
    ) -> int:
        """Fire a rectangular grid of pulses. Returns total pulses fired."""
        xs = np.arange(cx, cx + rx + xp * 0.001, xp)
        ys = np.arange(cy, cy + ry + yp * 0.001, yp)
        Xs, Ys = np.meshgrid(xs, ys)
        return self._apply_conv_pulses(Xs.ravel(), Ys.ravel(), depth, radius, passes)

    def _add_line(
        self,
        cx: float, cy: float,
        length: float, pitch: float,
        depth: float, radius: float,
        passes: int,
    ) -> int:
        """Fire a horizontal line of pulses. Returns total pulses fired."""
        xs = np.arange(cx, cx + length + pitch * 0.001, pitch)
        ys = np.full_like(xs, cy)
        return self._apply_conv_pulses(xs, ys, depth, radius, passes)

    # ─── button callbacks ─────────────────────────────────────────────────────

    def _fire(self) -> None:
        try:
            depth  = float(self.depth_var.get())
            spot   = float(self.spot_size_var.get())
            passes = int(self.passes_var.get())
            cx     = float(self.laser_x_var.get())
            cy     = float(self.laser_y_var.get())
        except (tk.TclError, ValueError):
            messagebox.showerror("Input Error", "Check all numeric input fields.")
            return

        if depth <= 0 or spot <= 0 or passes < 1:
            messagebox.showerror(
                "Input Error",
                "Depth and spot size must be > 0.\nNumber of passes must be ≥ 1.",
            )
            return

        radius = spot / 2.0

        if self.mode_var.get() == "single":
            self._add_single_pulse(cx, cy, depth, radius)
            self._status_var.set(
                f"Single shot fired at ({cx:.1f}, {cy:.1f}) px.\n"
                f"Depth/pulse: {depth} µm  |  spot Ø: {spot} px."
            )

        elif self.mode_var.get() == "line":  # line mode
            try:
                length = float(self.line_length_var.get())
                pitch  = float(self.line_pitch_var.get())
            except (tk.TclError, ValueError):
                messagebox.showerror("Input Error", "Check line parameter fields.")
                return

            if length <= 0 or pitch <= 0:
                messagebox.showerror(
                    "Input Error",
                    "X Length and Pitch must both be > 0.",
                )
                return

            n = self._add_line(cx, cy, length, pitch, depth, radius, passes)
            self._status_var.set(
                f"Line fired: {n} total pulses, {passes} pass(es).\n"
                f"Origin ({cx:.0f}, {cy:.0f}) px  |  "
                f"length {length:.0f} px  |  pitch {pitch:.0f} px."
            )

        else:  # rectangle mode
            try:
                rx = float(self.rect_x_var.get())
                ry = float(self.rect_y_var.get())
                xp = float(self.x_pitch_var.get())
                yp = float(self.y_pitch_var.get())
            except (tk.TclError, ValueError):
                messagebox.showerror("Input Error", "Check rectangle parameter fields.")
                return

            if any(v <= 0 for v in (rx, ry, xp, yp)):
                messagebox.showerror(
                    "Input Error",
                    "Rectangle size and pitch values must all be > 0.",
                )
                return

            n = self._add_rectangle(cx, cy, rx, ry, xp, yp, depth, radius, passes)
            self._status_var.set(
                f"Rectangle fired: {n} total pulses, {passes} pass(es).\n"
                f"Origin ({cx:.0f}, {cy:.0f}) px  |  "
                f"size {rx:.0f}×{ry:.0f} px  |  pitch {xp:.0f}×{yp:.0f} px."
            )

        self._depth_info_var.set(f"Max depth: {self.depth_map.max():.4f} µm")
        self._refresh_plot()

    def _reset(self) -> None:
        self.depth_map[:] = 0.0
        self._depth_info_var.set("Max depth: 0.00 µm")
        self._status_var.set("Surface cleared — ready.")
        self._refresh_plot()

    # ─── display update ───────────────────────────────────────────────────────

    def _refresh_plot(self) -> None:
        ax = self._ax
        elev, azim = ax.elev, ax.azim
        # Save current zoom limits; fall back to full box if never set
        bx, by, zf = self.box_x, self.box_y, self._z_floor()
        try:
            xlim = ax.get_xlim()
            ylim = ax.get_ylim()
            zlim = ax.get_zlim()
            # Detect if the axes have been zoomed (limits differ from full box)
            default_xlim = (0.0, float(bx))
            default_ylim = (0.0, float(by))
            zoomed = (
                abs(xlim[0] - default_xlim[0]) > 0.5 or
                abs(xlim[1] - default_xlim[1]) > 0.5 or
                abs(ylim[0] - default_ylim[0]) > 0.5 or
                abs(ylim[1] - default_ylim[1]) > 0.5
            )
        except Exception:
            zoomed = False
            xlim = (0, bx)
            ylim = (0, by)
            zlim = (zf, 0)
        ax.clear()
        self._draw_box_walls(bx, by, zf)
        self._draw_surface()
        ax.set_xlabel("X (px)")
        ax.set_ylabel("Y (px)")
        ax.set_zlabel("Depth (µm)")
        ax.set_title("Material – 3-D View", fontsize=11)
        ax.set_box_aspect([bx, by, abs(zf)])
        ax.view_init(elev=elev, azim=azim)
        if zoomed:
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            ax.set_zlim(zlim)
        else:
            ax.set_xlim(0, bx)
            ax.set_ylim(0, by)
            ax.set_zlim(zf, 0)
        self._mpl_canvas.draw_idle()


# ─── entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    root = tk.Tk()
    app = LaserSimulator(root)
    root.mainloop()
