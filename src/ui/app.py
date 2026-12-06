"""Interfaz gráfica (Tkinter + Matplotlib) del Optimizador Logístico de Red.

Pestañas: 1) datos, 2) mínimos cuadrados, 3) red y métodos iterativos,
4) integración y escenarios, 5) exportación. Los cálculos largos corren en un
hilo de trabajo con barra de progreso para que la ventana nunca se congele.
"""

from __future__ import annotations

import gc
import queue
import threading
import time
import tkinter as tk
from dataclasses import replace
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import matplotlib
import numpy as np

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from ..dataio.export import export_daily, export_flows, export_potentials, export_rows  # noqa: E402
from ..dataio.loader import DataValidationError, load_case  # noqa: E402
from ..models import (  # noqa: E402
    CongestionModel, DemandModel, LogisticsOptimizer, NetworkError, QuadConfig, Scenario, SolverConfig,
    SolverError,
)
from ..models.profiles import group_records, select_congestion_harmonics, select_demand_degree  # noqa: E402
from ..numerics.iterative_solvers import conjugate_gradient, gauss_seidel, jacobi, sor  # noqa: E402
from . import plotting as P  # noqa: E402

APP_VERSION = "1.0"
DEFAULT_DATA = Path(__file__).resolve().parents[2] / "data" / "arequipa"
SOLVER_NAMES = {"Jacobi": "jacobi", "Gauss-Seidel": "gauss-seidel", "SOR": "sor", "Gradiente conjugado": "cg"}
QUAD_NAMES = {"Trapecio compuesto": "trapecio", "Simpson 1/3": "simpson", "Simpson 3/8": "simpson38",
              "Romberg": "romberg", "Gauss-Legendre": "gauss-legendre"}
LS_NAMES = {"QR de Householder": "qr", "Ecuaciones normales (Cholesky)": "normal"}
NONE = "(ninguno)"
EXPECTED = (ValueError, NetworkError, DataValidationError, SolverError)


class App(tk.Tk):
    def __init__(self, data_dir=None):
        super().__init__()
        self.title(f"Optimizador Logístico de Red · MC + Sistemas iterativos + Integración · v{APP_VERSION}")
        self.geometry("1366x860")
        self.minsize(1150, 720)
        matplotlib.rcParams.update(P.RC)
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TLabelframe.Label", font=("DejaVu Sans", 9, "bold"))
        style.configure("Accent.TButton", font=("DejaVu Sans", 9, "bold"))
        self.data_dir = Path(data_dir) if data_dir else DEFAULT_DATA
        self.case = self.dm = self.cm = self.opt = None
        self.last_sol = self.last_daily = None
        self.tables = {}
        self.busy = False
        self.max_block = 0.0
        self._buttons = []
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=6, pady=(6, 0))
        bar = ttk.Frame(self, padding=(8, 3))
        bar.pack(fill="x", side="bottom")
        self.status = tk.StringVar(value="Cargue un caso para comenzar.")
        ttk.Label(bar, textvariable=self.status, anchor="w").pack(side="left", fill="x", expand=True)
        self.progress = ttk.Progressbar(bar, length=220, mode="determinate")
        self.progress.pack(side="right")
        self._build_data_tab()
        self._build_fit_tab()
        self._build_network_tab()
        self._build_integration_tab()
        self._build_export_tab()

    # ------------------------------------------------------------------ utilidades
    def _figure(self, parent, size=(6, 4)):
        fig = Figure(figsize=size, dpi=96, constrained_layout=True)
        canvas = FigureCanvasTkAgg(fig, master=parent)
        NavigationToolbar2Tk(canvas, parent, pack_toolbar=True).update()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        return fig, canvas

    def _button(self, parent, text, command, accent=False, **pack):
        b = ttk.Button(parent, text=text, command=command, style="Accent.TButton" if accent else "TButton")
        b.pack(fill="x", **({"pady": 2} | pack))
        self._buttons.append(b)
        return b

    def _error(self, exc):
        if isinstance(exc, EXPECTED):
            messagebox.showerror("Datos o parámetros inválidos", str(exc), parent=self)
        else:
            messagebox.showerror("Error inesperado", f"{type(exc).__name__}: {exc}", parent=self)
        self.status.set(f"Error: {str(exc).splitlines()[0] if str(exc) else type(exc).__name__}")

    def _guard(self, fn):
        try:
            fn()
        except Exception as exc:  # la GUI nunca debe cerrarse por una excepción
            self._error(exc)

    def _run_async(self, label, work, done, determinate=False):
        """Ejecuta ``work(progreso)`` en un hilo y luego ``done(resultado)`` en el hilo de la GUI."""
        if self.busy:
            messagebox.showinfo("Cálculo en curso", "Espere a que termine el cálculo actual.", parent=self)
            return
        self.busy = True
        for b in self._buttons:
            b.state(["disabled"])
        self.status.set(f"{label}…")
        if determinate:
            self.progress.configure(mode="determinate", maximum=1.0, value=0.0)
        else:
            self.progress.configure(mode="indeterminate")
            self.progress.start(12)
        # Los objetos de Tk solo pueden destruirse en el hilo de la GUI: se recoge la basura
        # pendiente aquí y se pausa el recolector cíclico mientras trabaja el hilo secundario.
        gc.collect()
        gc.disable()
        q = queue.Queue()

        def progress(i, n):
            q.put(("progress", i / max(n, 1)))

        def target():
            try:
                q.put(("ok", work(progress)))
            except Exception as exc:
                q.put(("error", exc))

        threading.Thread(target=target, daemon=True).start()
        self.after(40, self._poll, q, done, time.perf_counter())

    def _poll(self, q, done, t_last):
        now = time.perf_counter()
        self.max_block = max(self.max_block, now - t_last - 0.04)
        try:
            while True:
                kind, payload = q.get_nowait()
                if kind == "progress":
                    self.progress.configure(value=payload)
                else:
                    self._finish()
                    if kind == "ok":
                        self._guard(lambda: done(payload))
                    else:
                        self._error(payload)
                    return
        except queue.Empty:
            pass
        self.after(40, self._poll, q, done, time.perf_counter())

    def _finish(self):
        gc.enable()
        gc.collect()
        self.progress.stop()
        self.progress.configure(mode="determinate", value=0.0)
        for b in self._buttons:
            b.state(["!disabled"])
        self.busy = False

    def wait_idle(self, timeout=600.0):
        """Procesa eventos hasta que termine el cálculo en curso (lo usan las pruebas de la GUI)."""
        t0 = time.perf_counter()
        while self.busy and time.perf_counter() - t0 < timeout:
            self.update()
            time.sleep(0.02)
        self.update()

    def _need_models(self):
        if self.opt is None:
            raise ValueError("Primero cargue un caso y ajuste los modelos (pestañas 1 y 2).")

    @staticmethod
    def _float(var, name):
        try:
            return float(str(var.get()).replace(",", "."))
        except ValueError:
            raise ValueError(f"'{name}' debe ser un número (se recibió '{var.get()}').") from None

    @staticmethod
    def _int(var, name):
        try:
            return int(str(var.get()))
        except ValueError:
            raise ValueError(f"'{name}' debe ser un entero (se recibió '{var.get()}').") from None

    @staticmethod
    def _set_text(widget, lines):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", "\n".join(lines))
        widget.configure(state="disabled")

    def _kpi_box(self, parent, height):
        t = tk.Text(parent, width=40, height=height, font=("DejaVu Sans Mono", 9), relief="flat",
                    background="#f9f9f9", wrap="word", state="disabled")
        t.pack(fill="both", expand=True, pady=(6, 0))
        return t

    @staticmethod
    def _hhmm(h):
        h = round(h * 4) / 4
        return f"{int(h):02d}:{int(round((h - int(h)) * 60)):02d} h"

    # ------------------------------------------------------------------ pestaña 1: datos
    def _build_data_tab(self):
        tab = ttk.Frame(self.nb, padding=8)
        self.nb.add(tab, text="1. Datos")
        left = ttk.Frame(tab, width=360)
        left.pack(side="left", fill="y", padx=(0, 8))
        self._button(left, "Cargar caso de ejemplo (Arequipa)", lambda: self._guard(lambda: self.load(self.data_dir)),
                     accent=True)
        self._button(left, "Abrir carpeta con CSV…", self._ask_folder)
        box = ttk.LabelFrame(left, text="Resumen del caso", padding=6)
        box.pack(fill="both", expand=True, pady=(8, 0))
        self.summary = tk.Text(box, width=46, height=30, wrap="word", font=("DejaVu Sans Mono", 9), relief="flat",
                               background="#f9f9f9", state="disabled")
        self.summary.pack(fill="both", expand=True)
        right = ttk.Frame(tab)
        right.pack(side="left", fill="both", expand=True)
        self.fig_map, self.can_map = self._figure(right, (7, 6))

    def _ask_folder(self):
        folder = filedialog.askdirectory(title="Carpeta con nodos.csv, arcos.csv, demanda y congestión")
        if folder:
            self._guard(lambda: self.load(folder))

    def _reset_results(self):
        self.dm = self.cm = self.opt = None
        self.last_sol = self.last_daily = None
        self.tables = {}
        for fig, can in ((self.fig_fit, self.can_fit), (self.fig_flow, self.can_flow), (self.fig_conv, self.can_conv),
                         (self.fig_int, self.can_int)):
            fig.clear()
            can.draw_idle()
        for item in self.fit_table.get_children():
            self.fit_table.delete(item)
        for w in (self.kpi_net, self.kpi_int):
            self._set_text(w, [])

    def load(self, folder):
        case = load_case(folder)
        self.case = case
        self._reset_results()
        net = case.network()
        md, mc = case.missing_fraction()
        t0, t1 = case.horizon
        lines = [
            f"Carpeta: {Path(folder).name}",
            f"Nodos: {len(net.nodes)} (depósitos {len(net.depots)}, zonas {net.n_unknowns})",
            f"Arcos: {len(net.arcs)} (urbanos {sum(a.road_type == 'urbana' for a in net.arcs)}, "
            f"periféricos {sum(a.road_type == 'periferica' for a in net.arcs)})",
            f"κ = {net.kappa:g} S/(t·km); horizonte {t0:g}–{t1:g} h",
            "",
            f"Registros de demanda: {len(case.demand_records)} ({100 * md:.1f} % faltantes)",
            f"Registros de congestión: {len(case.congestion_records)} ({100 * mc:.1f} % faltantes)",
            "",
            "id   arco      L[km] Q[t/h] tipo",
        ] + [f"{a.id:<4} {a.u:>3}–{a.v:<3}  {a.length:5.1f} {a.capacity:5.1f}  {a.road_type}" for a in net.arcs]
        self._set_text(self.summary, lines)
        self.fig_map.clear()
        ax = self.fig_map.add_subplot(111)
        P.draw_network(ax, net, title="Red logística (coordenadas aproximadas en km)")
        self.can_map.draw()
        zones = [n.id for n in net.nodes if n.kind == "zona"]
        self.zone_combo["values"] = zones
        self.zone_combo.set(zones[0])
        self.arc_combo["values"] = [NONE] + [a.id for a in net.arcs]
        self.arc_combo.set(NONE)
        self.dep_combo["values"] = [NONE] + zones
        self.dep_combo.set(NONE)
        self.t0_var.set(f"{t0:g}")
        self.t1_var.set(f"{t1:g}")
        self.status.set(f"Caso cargado: {len(net.nodes)} nodos, {len(net.arcs)} arcos. Siga con la pestaña 2.")

    # ------------------------------------------------------------------ pestaña 2: mínimos cuadrados
    def _build_fit_tab(self):
        tab = ttk.Frame(self.nb, padding=8)
        self.nb.add(tab, text="2. Mínimos cuadrados")
        left = ttk.Frame(tab)
        left.pack(side="left", fill="y", padx=(0, 8))
        box = ttk.LabelFrame(left, text="Modelos", padding=6)
        box.pack(fill="x")
        self.deg_var = tk.StringVar(value="8")
        self.harm_var = tk.StringVar(value="9")
        self.ls_var = tk.StringVar(value="QR de Householder")
        ttk.Label(box, text="Grado del polinomio de demanda").grid(row=0, column=0, sticky="w")
        ttk.Spinbox(box, from_=1, to=12, textvariable=self.deg_var, width=6).grid(row=0, column=1, padx=4)
        ttk.Label(box, text="Armónicos de congestión").grid(row=1, column=0, sticky="w")
        ttk.Spinbox(box, from_=1, to=12, textvariable=self.harm_var, width=6).grid(row=1, column=1, padx=4)
        ttk.Label(box, text="Algoritmo").grid(row=2, column=0, sticky="w")
        ttk.Combobox(box, textvariable=self.ls_var, values=list(LS_NAMES), state="readonly",
                     width=28).grid(row=3, column=0, columnspan=2, sticky="we", pady=2)
        inner = ttk.Frame(box)
        inner.grid(row=4, column=0, columnspan=2, sticky="we", pady=(6, 0))
        self._button(inner, "Ajustar modelos", lambda: self._guard(self.fit_models), accent=True)
        self._button(inner, "Selección automática (validación cruzada)", lambda: self._guard(self.auto_select))
        ttk.Label(left, text="Zona a visualizar").pack(anchor="w", pady=(10, 0))
        self.zone_combo = ttk.Combobox(left, state="readonly", width=10)
        self.zone_combo.pack(anchor="w")
        self.zone_combo.bind("<<ComboboxSelected>>", lambda e: self._guard(self.plot_fits))
        cols = ("serie", "n", "falt", "rmse", "r2", "cond")
        self.fit_table = ttk.Treeview(left, columns=cols, show="headings", height=20)
        for c, w, h in zip(cols, (78, 50, 45, 70, 58, 66), ("Serie", "n", "Falt.", "RMSE", "R²", "κ(A)")):
            self.fit_table.heading(c, text=h)
            self.fit_table.column(c, width=w, anchor="e")
        self.fit_table.pack(fill="both", expand=True, pady=(10, 0))
        right = ttk.Frame(tab)
        right.pack(side="left", fill="both", expand=True)
        self.fig_fit, self.can_fit = self._figure(right, (7, 6))

    def fit_models(self):
        if self.case is None:
            raise ValueError("Primero cargue un caso en la pestaña 1.")
        deg = self._int(self.deg_var, "Grado")
        harm = self._int(self.harm_var, "Armónicos")
        if not 1 <= deg <= 12 or not 1 <= harm <= 12:
            raise ValueError("El grado y los armónicos deben estar entre 1 y 12.")
        method = LS_NAMES[self.ls_var.get()]
        t0, t1 = self.case.horizon
        zones = [n.id for n in self.case.nodes if n.kind == "zona"]
        self.dm = DemandModel.from_records(self.case.demand_records, deg, t0, t1, method, zones=zones)
        self.cm = CongestionModel.from_records(self.case.congestion_records, harm, method=method)
        self.opt = LogisticsOptimizer(self.case.network(), self.dm, self.cm)
        self.last_sol = self.last_daily = None
        self.tables = {}
        for item in self.fit_table.get_children():
            self.fit_table.delete(item)
        for z, f in self.dm.fits.items():
            self.fit_table.insert("", "end", values=(z, f.n_obs, f.n_missing, f"{f.rmse:.4f}", f"{f.r2:.3f}",
                                                     f"{f.cond_A:.1e}"))
        for k, f in self.cm.fits.items():
            self.fit_table.insert("", "end", values=(P.ROAD_LABELS[k], f.n_obs, f.n_missing, f"{f.rmse:.4f}",
                                                     f"{f.r2:.3f}", f"{f.cond_A:.1e}"))
        self.plot_fits()
        self.status.set(f"Modelos ajustados con {self.ls_var.get()}: demanda grado {deg}, congestión K = {harm}.")

    def auto_select(self):
        if self.case is None:
            raise ValueError("Primero cargue un caso en la pestaña 1.")
        method = LS_NAMES[self.ls_var.get()]
        t0, t1 = self.case.horizon
        recs_d, recs_c = self.case.demand_records, self.case.congestion_records

        def work(progress):
            g, rows_g = select_demand_degree(recs_d, range(1, 11), t0, t1, method)
            progress(1, 2)
            k, rows_k = select_congestion_harmonics(recs_c, range(1, 13), method=method)
            progress(2, 2)
            return g, rows_g, k, rows_k

        def done(res):
            g, rows_g, k, rows_k = res
            self.tables["seleccion_grado"] = rows_g
            self.tables["seleccion_armonicos"] = rows_k
            self.deg_var.set(str(g))
            self.harm_var.set(str(k))
            self.fit_models()
            self._show_selection(g, rows_g, k, rows_k)
            self.status.set(f"Validación cruzada: grado {g} para la demanda y K = {k} para la congestión.")

        self._run_async("Validación cruzada de grados y armónicos", work, done, determinate=True)

    def _show_selection(self, g, rows_g, k, rows_k):
        win = tk.Toplevel(self)
        win.title("Selección de modelo por validación cruzada")
        win.geometry("820x340")
        fig = Figure(figsize=(8, 3.2), dpi=96, constrained_layout=True)
        ax1 = P.style_axes(fig.add_subplot(121))
        ax1.plot([r["grado"] for r in rows_g], [100 * r["cv"] for r in rows_g], color=P.SERIES[0], marker="o", ms=4)
        ax1.axvline(g, color=P.AXIS, lw=1)
        ax1.set_title(f"Demanda: grado elegido = {g}", loc="left")
        ax1.set_xlabel("Grado del polinomio")
        ax1.set_ylabel("RMSE de validación / media [%]")
        ax2 = P.style_axes(fig.add_subplot(122))
        ax2.plot([r["K"] for r in rows_k], [r["cv"] for r in rows_k], color=P.SERIES[1], marker="o", ms=4)
        ax2.axvline(k, color=P.AXIS, lw=1)
        ax2.set_title(f"Congestión: armónicos elegidos = {k}", loc="left")
        ax2.set_xlabel("Armónicos K")
        ax2.set_ylabel("RMSE de validación")
        FigureCanvasTkAgg(fig, master=win).get_tk_widget().pack(fill="both", expand=True)
        self.sel_window = win

    def plot_fits(self):
        if self.dm is None:
            return
        z = self.zone_combo.get()
        dg = group_records(self.case.demand_records, 2)
        t, y = dg[z]
        self.fig_fit.clear()
        ax1 = P.style_axes(self.fig_fit.add_subplot(211))
        ax1.scatter(t, y, s=6, color=P.SERIES[0], alpha=0.18, linewidths=0)
        hs = np.unique(t)
        ax1.scatter(hs, [np.nanmean(y[t == h]) for h in hs], s=18, color=P.INK, zorder=4)
        tt = np.linspace(self.dm.t_min, self.dm.t_max, 300)
        ax1.plot(tt, [self.dm.rate(z, s) for s in tt], color=P.SERIES[1], lw=2)
        handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=P.SERIES[0], markersize=6,
                          label="Registros históricos"),
                   Line2D([0], [0], marker="o", color="w", markerfacecolor=P.INK, markersize=6, label="Media por franja"),
                   Line2D([0], [0], color=P.SERIES[1], lw=2, label="Ajuste por mínimos cuadrados")]
        ax1.legend(handles=handles, loc="upper right")
        name = self.case.network().node_by_id[z].name
        f = self.dm.fits[z]
        ax1.set_title(f"Demanda de {name}: d(t) [t/h]   R² = {f.r2:.3f}, κ(A) = {f.cond_A:.0f}", loc="left")
        ax1.set_xlabel("Hora del día")
        ax2 = P.style_axes(self.fig_fit.add_subplot(212))
        cg = group_records(self.case.congestion_records, 2)
        tt = np.linspace(0, 24, 400)
        for k, (tc, yc) in cg.items():
            col = P.ROAD_COLORS[k]
            ax2.scatter(tc, yc, s=4, color=col, alpha=0.12, linewidths=0)
            ax2.plot(tt, [self.cm.factor(k, s) for s in tt], color=col, lw=2,
                     label=f"Vía {P.ROAD_LABELS[k].lower()} (R² = {self.cm.fits[k].r2:.3f})")
        ax2.set_title("Índice de congestión g(t) = tiempo real / tiempo a flujo libre", loc="left")
        ax2.set_xlabel("Hora del día")
        ax2.set_xlim(0, 24)
        ax2.set_xticks(range(0, 25, 2))
        ax2.legend(loc="upper left")
        self.can_fit.draw()

    # ------------------------------------------------------------------ pestaña 3: red
    def _build_network_tab(self):
        tab = ttk.Frame(self.nb, padding=8)
        self.nb.add(tab, text="3. Red (sistemas iterativos)")
        left = ttk.Frame(tab)
        left.pack(side="left", fill="y", padx=(0, 8))
        box = ttk.LabelFrame(left, text="Método iterativo", padding=6)
        box.pack(fill="x")
        self.solver_var = tk.StringVar(value="SOR")
        self.omega_var = tk.StringVar(value="auto")
        self.tol_var = tk.StringVar(value="1e-10")
        self.maxit_var = tk.StringVar(value="20000")
        self.compare_var = tk.BooleanVar(value=False)
        ttk.Combobox(box, textvariable=self.solver_var, values=list(SOLVER_NAMES), state="readonly",
                     width=24).grid(row=0, column=0, columnspan=2, sticky="we")
        ttk.Label(box, text="ω (SOR; 'auto' = ω*)").grid(row=1, column=0, sticky="w", pady=2)
        ttk.Entry(box, textvariable=self.omega_var, width=10).grid(row=1, column=1, sticky="w")
        ttk.Label(box, text="Tolerancia").grid(row=2, column=0, sticky="w", pady=2)
        ttk.Entry(box, textvariable=self.tol_var, width=10).grid(row=2, column=1, sticky="w")
        ttk.Label(box, text="Máx. iteraciones").grid(row=3, column=0, sticky="w")
        ttk.Entry(box, textvariable=self.maxit_var, width=10).grid(row=3, column=1, sticky="w")
        ttk.Checkbutton(box, text="Comparar los cuatro métodos", variable=self.compare_var).grid(
            row=4, column=0, columnspan=2, sticky="w", pady=(4, 0))
        hb = ttk.LabelFrame(left, text="Instante", padding=6)
        hb.pack(fill="x", pady=(8, 0))
        self.hour_var = tk.DoubleVar(value=18.25)
        self.hour_lbl = ttk.Label(hb, text="18:15 h")
        self.hour_lbl.pack(anchor="w")
        ttk.Scale(hb, from_=6, to=20, variable=self.hour_var, orient="horizontal", length=220,
                  command=lambda v: self.hour_lbl.config(text=self._hhmm(float(v)))).pack(fill="x")
        self._button(left, "Resolver flujo óptimo", lambda: self._guard(self.solve_instant), accent=True, pady=(8, 2))
        self._button(left, "Barrido de ω para SOR", lambda: self._guard(self.omega_scan))
        self.kpi_net = self._kpi_box(left, 20)
        right = ttk.PanedWindow(tab, orient="horizontal")
        right.pack(side="left", fill="both", expand=True)
        f1 = ttk.Frame(right)
        f2 = ttk.Frame(right)
        right.add(f1, weight=3)
        right.add(f2, weight=2)
        self.fig_flow, self.can_flow = self._figure(f1, (6.2, 5.6))
        self.fig_conv, self.can_conv = self._figure(f2, (4.2, 5.6))

    def _solver_config(self):
        method = SOLVER_NAMES[self.solver_var.get()]
        om = self.omega_var.get().strip().lower()
        omega = None if om in ("", "auto") else self._float(self.omega_var, "ω")
        cfg = SolverConfig(method=method, omega=omega, tol=self._float(self.tol_var, "Tolerancia"),
                           max_iter=self._int(self.maxit_var, "Máx. iteraciones"))
        cfg.validate()
        return cfg

    def solve_instant(self):
        self._need_models()
        cfg = self._solver_config()
        self.opt.solver = cfg
        t = round(self.hour_var.get() * 4) / 4
        rho, w_star = self.opt.omega_at(t)
        omega = cfg.omega if cfg.omega is not None else w_star
        sol = self.opt.solve_at(t, omega=omega if cfg.method == "sor" else None)
        self.last_sol = sol
        net = self.opt.base
        self.fig_flow.clear()
        ax = self.fig_flow.add_subplot(111)
        pot = dict(zip(sol.unknowns, sol.potentials))
        P.draw_network(ax, net, flows=sol.flows, potentials=pot, colorbar_fig=self.fig_flow, label_potentials=True,
                       title=f"Flujo óptimo a las {self._hhmm(t)} (rótulo: costo marginal p en S/ por t)")
        self.can_flow.draw()
        histories = {sol.solver.method: sol.solver}
        if self.compare_var.get():
            A = net.assemble(sol.resistances)
            b = sol.demand
            kw = dict(tol=cfg.tol, max_iter=cfg.max_iter)
            histories = {"Jacobi": jacobi(A, b, **kw), "Gauss-Seidel": gauss_seidel(A, b, **kw),
                         "SOR": sor(A, b, omega=omega, **kw), "Gradiente conjugado": conjugate_gradient(A, b, **kw)}
        self.fig_conv.clear()
        ax2 = P.style_axes(self.fig_conv.add_subplot(111))
        for name, res in histories.items():
            ax2.semilogy(range(len(res.residuals)), np.maximum(res.residuals, 1e-17),
                         color=P.METHOD_COLORS.get(name, P.SERIES[0]), ls=P.METHOD_STYLES.get(name, "-"), lw=1.8,
                         label=f"{name}: {res.iterations} it.")
        ax2.axhline(cfg.tol, color=P.AXIS, lw=1)
        ax2.set_title("Convergencia del residuo relativo", loc="left")
        ax2.set_xlabel("Iteración k")
        ax2.set_ylabel("‖b − A x‖ / ‖b‖")
        ax2.legend(loc="upper right")
        self.can_conv.draw()
        res = sol.solver
        k_max = int(np.argmax(np.abs(sol.flows) / np.array([a.capacity for a in net.arcs])))
        a = net.arcs[k_max]
        self._set_text(self.kpi_net, [
            f"Método: {res.method}",
            f"ω usado: {res.omega:.4f}" if res.omega else "ω usado: no aplica",
            f"ρ(Jacobi) = {rho:.5f};  ω* = {w_star:.4f}",
            f"Iteraciones: {res.iterations}",
            f"Residuo relativo: {res.final_residual:.2e}",
            f"Tiempo: {1000 * res.elapsed:.2f} ms",
            "",
            f"Demanda total: {sol.demand.sum():.3f} t/h",
            f"Costo Φ*(t): {sol.cost:.4f} S/h",
            f"½ pᵀd (dual): {sol.dual_cost:.4f} S/h",
            f"Brecha dual: {sol.duality_gap:.1e}",
            f"Conservación: {net.conservation_residual(sol):.1e} t/h",
            "Salida por depósito: " + ", ".join(f"{k} {v:.3f} t/h" for k, v in sol.depot_output.items()),
            f"Arco más cargado: {a.id} ({a.u}–{a.v}), utilización {abs(sol.flows[k_max]) / a.capacity:.2f}",
        ])
        self.status.set(f"{res.method}: {res.message}")

    def omega_scan(self):
        self._need_models()
        cfg = self._solver_config()
        t = round(self.hour_var.get() * 4) / 4
        net = self.opt.base
        A = net.assemble(self.opt.resistances(net, t))
        b = self.opt.demand_vector(net, t, Scenario())
        _, w_star = self.opt.omega_at(t)
        omegas = np.round(np.arange(1.0, 1.951, 0.025), 3)

        def work(progress):
            its = []
            for i, w in enumerate(omegas):
                its.append(sor(A, b, omega=float(w), tol=cfg.tol, max_iter=cfg.max_iter).iterations)
                progress(i + 1, len(omegas))
            return its

        def done(its):
            self.tables["barrido_omega"] = [{"omega": float(w), "iteraciones": int(k)} for w, k in zip(omegas, its)]
            self.fig_conv.clear()
            ax = P.style_axes(self.fig_conv.add_subplot(111))
            ax.plot(omegas, its, color=P.SERIES[2], lw=1.8, marker="o", ms=3)
            kbest = int(np.argmin(its))
            ax.axvline(w_star, color=P.SERIES[0], lw=1, label=f"ω* de Young = {w_star:.3f}")
            ax.scatter([omegas[kbest]], [its[kbest]], s=40, color=P.SERIES[1], zorder=5,
                       label=f"mínimo empírico ω = {omegas[kbest]:.3f} ({its[kbest]} it.)")
            ax.set_xlabel("Factor de relajación ω")
            ax.set_ylabel("Iteraciones de SOR")
            ax.set_title(f"Barrido de ω a las {self._hhmm(t)}", loc="left")
            ax.legend(loc="upper center")
            self.can_conv.draw()
            self.status.set(f"Barrido de ω terminado: mínimo en ω = {omegas[kbest]:.3f}.")

        self._run_async("Barrido de ω", work, done, determinate=True)

    # ------------------------------------------------------------------ pestaña 4: integración
    def _build_integration_tab(self):
        tab = ttk.Frame(self.nb, padding=8)
        self.nb.add(tab, text="4. Integración y escenarios")
        left = ttk.Frame(tab)
        left.pack(side="left", fill="y", padx=(0, 8))
        qb = ttk.LabelFrame(left, text="Cuadratura", padding=6)
        qb.pack(fill="x")
        self.quad_var = tk.StringVar(value="Gauss-Legendre")
        self.n_var = tk.StringVar(value="8")
        self.np_var = tk.StringVar(value="4")
        self.rtol_var = tk.StringVar(value="1e-9")
        self.est_var = tk.BooleanVar(value=False)
        ttk.Combobox(qb, textvariable=self.quad_var, values=list(QUAD_NAMES), state="readonly",
                     width=24).grid(row=0, column=0, columnspan=2, sticky="we")
        for r, (lbl, var) in enumerate((("Subintervalos / paneles", self.n_var), ("Puntos de Gauss", self.np_var),
                                        ("Tolerancia de Romberg", self.rtol_var)), start=1):
            ttk.Label(qb, text=lbl).grid(row=r, column=0, sticky="w", pady=1)
            ttk.Entry(qb, textvariable=var, width=8).grid(row=r, column=1, sticky="w")
        ttk.Checkbutton(qb, text="Estimar error de Gauss (×3 evaluaciones)", variable=self.est_var).grid(
            row=4, column=0, columnspan=2, sticky="w", pady=(3, 0))
        sb = ttk.LabelFrame(left, text="Escenario", padding=6)
        sb.pack(fill="x", pady=(8, 0))
        self.t0_var = tk.StringVar(value="6")
        self.t1_var = tk.StringVar(value="20")
        self.shift_var = tk.StringVar(value="0")
        self.factor_var = tk.StringVar(value="1.0")
        for r, (lbl, var) in enumerate((("Inicio del turno [h]", self.t0_var), ("Fin del turno [h]", self.t1_var),
                                        ("Desplazamiento τ [h]", self.shift_var), ("Factor de demanda", self.factor_var))):
            ttk.Label(sb, text=lbl).grid(row=r, column=0, sticky="w", pady=1)
            ttk.Entry(sb, textvariable=var, width=8).grid(row=r, column=1, sticky="w")
        ttk.Label(sb, text="Cerrar arco").grid(row=4, column=0, sticky="w")
        self.arc_combo = ttk.Combobox(sb, state="readonly", width=10, values=[NONE])
        self.arc_combo.set(NONE)
        self.arc_combo.grid(row=4, column=1, sticky="w")
        ttk.Label(sb, text="2.º depósito en").grid(row=5, column=0, sticky="w")
        self.dep_combo = ttk.Combobox(sb, state="readonly", width=10, values=[NONE])
        self.dep_combo.set(NONE)
        self.dep_combo.grid(row=5, column=1, sticky="w")
        self._button(left, "Calcular costo diario J", lambda: self._guard(self.run_daily), accent=True, pady=(8, 2))
        self._button(left, "Ranking de ubicación del 2.º CD", lambda: self._guard(self.run_ranking))
        self._button(left, "Barrido del turno τ ∈ [−3, 3] h", lambda: self._guard(self.run_shift))
        self._button(left, "Criticidad de vías (cierre de cada arco)", lambda: self._guard(self.run_closures))
        self.kpi_int = self._kpi_box(left, 12)
        right = ttk.Frame(tab)
        right.pack(side="left", fill="both", expand=True)
        self.fig_int, self.can_int = self._figure(right, (8, 6))

    def _quad_config(self):
        q = QuadConfig(method=QUAD_NAMES[self.quad_var.get()], n=self._int(self.n_var, "Subintervalos"),
                       n_points=self._int(self.np_var, "Puntos de Gauss"),
                       tol=self._float(self.rtol_var, "Tolerancia de Romberg"), estimate_error=self.est_var.get())
        q.validate()
        return q

    def _scenario(self):
        closed = () if self.arc_combo.get() in ("", NONE) else (self.arc_combo.get(),)
        dep = () if self.dep_combo.get() in ("", NONE) else (self.dep_combo.get(),)
        sc = Scenario(name="Usuario", t0=self._float(self.t0_var, "Inicio"), t1=self._float(self.t1_var, "Fin"),
                      shift=self._float(self.shift_var, "τ"), demand_factor=self._float(self.factor_var, "Factor"),
                      closed_arcs=closed, extra_depots=dep)
        sc.validate()
        return sc

    def _prepare(self):
        self._need_models()
        self.opt.solver = self._solver_config()
        self.opt.quad = self._quad_config()
        return self._scenario()

    def run_daily(self):
        sc = self._prepare()
        opt = self.opt

        def work(progress):
            res = opt.daily(sc)
            prof = opt.profile(sc, np.linspace(sc.t0, sc.t1, 141) + sc.shift)
            return res, prof

        def done(out):
            res, prof = out
            self.last_daily = res
            self.fig_int.clear()
            ax = P.style_axes(self.fig_int.add_subplot(111))
            ax.plot(prof["t"], prof["cost"], color=P.SERIES[0], lw=2, label="Φ*(t): costo instantáneo óptimo")
            ax.fill_between(prof["t"], 0, prof["cost"], color=P.SERIES[0], alpha=0.08)
            ev = sorted(res.evaluations)
            ax.scatter([e[0] for e in ev], [e[1] for e in ev], s=22, color=P.SERIES[1], zorder=4,
                       label=f"Nodos de la cuadratura ({res.quad.n_evals})")
            ax.set_xlabel("Hora del día")
            ax.set_ylabel("S/ por hora")
            ax.set_title(f"J = ∫ Φ*(t) dt = S/ {res.J:,.2f} por día", loc="left")
            ax.legend(loc="upper right")
            self.can_int.draw()
            err = f"≤ {res.quad.error_estimate:.2e} S/" if res.quad.error_estimate is not None else "no disponible"
            self._set_text(self.kpi_int, [
                f"Costo diario J: S/ {res.J:,.4f}",
                f"Volumen V: {res.volume:.4f} t",
                f"Costo unitario J/V: S/ {res.unit_cost:.4f} por t",
                f"Cuadratura: {res.quad.method}",
                f"Evaluaciones (sistemas resueltos): {res.quad.n_evals}",
                f"Error estimado: {err}",
                f"Iteraciones internas: {res.inner_iterations}",
                f"Tiempo: {res.elapsed:.2f} s",
            ])
            self.status.set(f"Costo diario calculado: S/ {res.J:,.2f}")

        self._run_async("Integrando el costo diario", work, done)

    def run_ranking(self):
        sc = replace(self._prepare(), extra_depots=())
        opt = self.opt

        def done(rows):
            self.tables["ranking_cd"] = rows
            self.fig_int.clear()
            ax = P.style_axes(self.fig_int.add_subplot(111))
            ax.barh([r["nombre"] for r in rows][::-1], [r["ahorro_pct"] for r in rows][::-1], color=P.SERIES[0],
                    height=0.6)
            ax.grid(axis="y", visible=False)
            ax.annotate(f"{rows[0]['ahorro_pct']:.1f} %", (rows[0]["ahorro_pct"], len(rows) - 1), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=9, color=P.INK)
            ax.set_xlim(0, max(r["ahorro_pct"] for r in rows) * 1.12)
            ax.set_xlabel("Reducción del costo diario [%]")
            ax.set_title("Ubicación del segundo centro de distribución", loc="left")
            self.can_int.draw()
            best = rows[0]
            self._set_text(self.kpi_int, [f"Mejor ubicación: {best['nombre']}", f"J con 2.º CD: S/ {best['J']:,.2f}",
                                          f"Reducción: {best['ahorro_pct']:.1f} %"])
            self.status.set(f"Ranking listo: mejor ubicación {best['nombre']}.")

        self._run_async("Evaluando ubicaciones del 2.º CD",
                        lambda progress: opt.rank_depot_candidates(sc, progress=progress), done, determinate=True)

    def run_shift(self):
        sc = replace(self._prepare(), shift=0.0)
        opt = self.opt

        def done(rows):
            self.tables["barrido_turno"] = rows
            self.fig_int.clear()
            ax = P.style_axes(self.fig_int.add_subplot(111))
            ax.plot([r["shift"] for r in rows], [r["J"] for r in rows], color=P.SERIES[0], marker="o", ms=4)
            best = min(rows, key=lambda r: r["J"])
            ax.scatter([best["shift"]], [best["J"]], s=60, color=P.SERIES[1], zorder=5,
                       label=f"mínimo: τ = {best['shift']:+.2f} h, S/ {best['J']:,.2f}")
            ax.set_xlabel("Desplazamiento del turno τ [h]")
            ax.set_ylabel("Costo diario J [S/]")
            ax.set_title("Sensibilidad del costo al horario de despacho", loc="left")
            ax.legend(loc="upper right")
            self.can_int.draw()
            self._set_text(self.kpi_int, [f"Mejor desplazamiento: τ = {best['shift']:+.2f} h",
                                          f"J = S/ {best['J']:,.2f}"])
            self.status.set("Barrido del turno terminado.")

        self._run_async("Barrido del horario de despacho",
                        lambda progress: opt.scan_shift(sc, progress=progress), done, determinate=True)

    def run_closures(self):
        sc = replace(self._prepare(), closed_arcs=())
        opt = self.opt
        arcs = list(opt.base.arcs)

        def work(progress):
            base = opt.daily(sc).J
            rows = []
            for i, a in enumerate(arcs):
                try:
                    J = opt.daily(replace(sc, closed_arcs=(a.id,))).J
                    rows.append({"arco": a.id, "tramo": f"{a.u}–{a.v}", "tipo": a.road_type, "J": J,
                                 "aumento_pct": 100 * (J / base - 1)})
                except NetworkError:
                    rows.append({"arco": a.id, "tramo": f"{a.u}–{a.v}", "tipo": a.road_type, "J": float("inf"),
                                 "aumento_pct": float("inf")})
                progress(i + 1, len(arcs))
            rows.sort(key=lambda r: -r["aumento_pct"])
            return rows

        def done(rows):
            self.tables["criticidad_vias"] = rows
            top = rows[:10][::-1]
            self.fig_int.clear()
            ax = P.style_axes(self.fig_int.add_subplot(111))
            ax.barh([f"{r['arco']} {r['tramo']}" for r in top], [r["aumento_pct"] for r in top], color=P.SERIES[0],
                    height=0.6)
            ax.grid(axis="y", visible=False)
            ax.set_xlabel("Aumento del costo diario al cerrar el arco [%]")
            ax.set_title("Las 10 vías más críticas de la red", loc="left")
            self.can_int.draw()
            self._set_text(self.kpi_int, [f"Vía más crítica: {rows[0]['arco']} ({rows[0]['tramo']})",
                                          f"Aumento de J: {rows[0]['aumento_pct']:.1f} %"])
            self.status.set("Análisis de criticidad terminado.")

        self._run_async("Cerrando cada arco", work, done, determinate=True)

    # ------------------------------------------------------------------ pestaña 5: exportar
    def _build_export_tab(self):
        tab = ttk.Frame(self.nb, padding=12)
        self.nb.add(tab, text="5. Exportar")
        left = ttk.Frame(tab)
        left.pack(side="left", fill="y", padx=(0, 12))
        self._button(left, "Exportar todo a una carpeta…", self._ask_export_all, accent=True)
        ttk.Label(left, text="Se exporta:", padding=(0, 8, 0, 0)).pack(anchor="w")
        for line in ("• flujos y costos marginales del último instante (CSV)",
                     "• resultado diario: J, volumen, nodos de cuadratura y tonelaje por arco (CSV)",
                     "• coeficientes y métricas de los ajustes por mínimos cuadrados (CSV)",
                     "• tablas de escenarios y barridos calculados (CSV)",
                     "• todas las gráficas de la aplicación (PNG)"):
            ttk.Label(left, text=line, wraplength=330).pack(anchor="w")
        self.export_log = tk.Text(tab, height=30, font=("DejaVu Sans Mono", 9), relief="flat", background="#f9f9f9",
                                  state="disabled")
        self.export_log.pack(side="left", fill="both", expand=True)

    def _ask_export_all(self):
        folder = filedialog.askdirectory(title="Carpeta de destino para los resultados")
        if folder:
            self._guard(lambda: self.export_all(folder))

    def export_all(self, folder):
        """Escribe CSV y PNG de todo lo calculado en ``folder``; retorna la lista de archivos."""
        if self.case is None:
            raise ValueError("No hay resultados: cargue un caso primero.")
        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)
        files = []
        if self.last_sol is not None:
            files.append(export_flows(out / "flujos_instante.csv", self.opt.base, self.last_sol))
            files.append(export_potentials(out / "costos_marginales_instante.csv", self.opt.base, self.last_sol))
        if self.last_daily is not None:
            files.append(export_daily(out / "resultado_diario.csv", self.last_daily,
                                      self.opt.network(self.last_daily.scenario)))
        if self.dm is not None:
            rows = [{"serie": r["zona"], "n": r["n"], "faltantes": r["faltantes"], "rmse": r["rmse"], "r2": r["r2"],
                     "cond_A": r["cond"], "coeficientes": " ".join(f"{c:.10g}" for c in r["coef"])}
                    for r in self.dm.summary()]
            rows += [{"serie": r["tipo_via"], "n": r["n"], "faltantes": r["faltantes"], "rmse": r["rmse"], "r2": r["r2"],
                      "cond_A": r["cond"], "coeficientes": " ".join(f"{c:.10g}" for c in r["coef"])}
                     for r in self.cm.summary()]
            files.append(export_rows(out / "ajustes_minimos_cuadrados.csv", rows))
        for name, rows in self.tables.items():
            if rows:
                files.append(export_rows(out / f"{name}.csv", rows))
        for name, fig in (("red", self.fig_map), ("ajustes", self.fig_fit), ("flujo_instante", self.fig_flow),
                          ("convergencia", self.fig_conv), ("integracion_escenario", self.fig_int)):
            if fig.axes:
                path = out / f"grafica_{name}.png"
                fig.savefig(path, dpi=150)
                files.append(path)
        self._set_text(self.export_log, [f"Exportado en {out}:"] + [f"  {Path(f).name}" for f in files])
        self.status.set(f"{len(files)} archivos exportados en {out}")
        return files


def main(data_dir=None):
    app = App(data_dir)
    app.mainloop()
