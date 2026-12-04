"""Interfaz gráfica (Tkinter + Matplotlib) del Optimizador Logístico de Red."""

from __future__ import annotations

import math
import tkinter as tk
from dataclasses import replace
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import matplotlib
import numpy as np

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from ..dataio.export import export_daily  # noqa: E402
from ..dataio.loader import DataValidationError, load_case  # noqa: E402
from ..models import (  # noqa: E402
    CongestionModel, DemandModel, LogisticsOptimizer, NetworkError, QuadConfig, Scenario, SolverConfig,
    SolverError,
)
from ..models.profiles import group_records  # noqa: E402
from ..numerics.iterative_solvers import jacobi_spectral_radius, optimal_omega  # noqa: E402
from . import plotting as P  # noqa: E402

APP_VERSION = "0.9-beta"
DEFAULT_DATA = Path(__file__).resolve().parents[2] / "data" / "arequipa"
SOLVER_NAMES = {"Jacobi": "jacobi", "Gauss-Seidel": "gauss-seidel", "SOR": "sor", "Gradiente conjugado": "cg"}
QUAD_NAMES = {"Trapecio compuesto": "trapecio", "Simpson 1/3": "simpson", "Simpson 3/8": "simpson38",
              "Romberg": "romberg", "Gauss-Legendre": "gauss-legendre"}
LS_NAMES = {"QR de Householder": "qr", "Ecuaciones normales (Cholesky)": "normal"}
NONE = "(ninguno)"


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
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=6, pady=(6, 0))
        self.status = tk.StringVar(value="Cargue un caso para comenzar.")
        ttk.Label(self, textvariable=self.status, anchor="w", padding=(8, 3)).pack(fill="x", side="bottom")
        self._build_data_tab()
        self._build_fit_tab()
        self._build_network_tab()
        self._build_integration_tab()

    # ------------------------------------------------------------------ utilidades
    def _figure(self, parent, size=(6, 4)):
        fig = Figure(figsize=size, dpi=96, constrained_layout=True)
        canvas = FigureCanvasTkAgg(fig, master=parent)
        NavigationToolbar2Tk(canvas, parent, pack_toolbar=True).update()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        return fig, canvas

    def _guard(self, fn):
        try:
            fn()
        except (ValueError, NetworkError, DataValidationError, SolverError) as exc:
            messagebox.showerror("Datos o parámetros inválidos", str(exc), parent=self)
            self.status.set(f"Error: {str(exc).splitlines()[0]}")

    def _need_models(self):
        if self.opt is None:
            raise ValueError("Primero cargue un caso y ajuste los modelos (pestañas 1 y 2).")

    @staticmethod
    def _float(var, name):
        try:
            return float(var.get().replace(",", "."))
        except ValueError:
            raise ValueError(f"'{name}' debe ser un número (se recibió '{var.get()}').") from None

    @staticmethod
    def _int(var, name):
        try:
            return int(var.get())
        except ValueError:
            raise ValueError(f"'{name}' debe ser un entero (se recibió '{var.get()}').") from None

    # ------------------------------------------------------------------ pestaña 1: datos
    def _build_data_tab(self):
        tab = ttk.Frame(self.nb, padding=8)
        self.nb.add(tab, text="1. Datos")
        left = ttk.Frame(tab)
        left.pack(side="left", fill="y", padx=(0, 8))
        ttk.Button(left, text="Cargar caso de ejemplo (Arequipa)", style="Accent.TButton",
                   command=lambda: self._guard(lambda: self.load(self.data_dir))).pack(fill="x", pady=2)
        ttk.Button(left, text="Abrir carpeta con CSV…", command=self._ask_folder).pack(fill="x", pady=2)
        box = ttk.LabelFrame(left, text="Resumen del caso", padding=6)
        box.pack(fill="both", expand=True, pady=(8, 0))
        self.summary = tk.Text(box, width=46, height=30, wrap="word", font=("DejaVu Sans Mono", 9),
                               relief="flat", background="#f9f9f9")
        self.summary.pack(fill="both", expand=True)
        right = ttk.Frame(tab)
        right.pack(side="left", fill="both", expand=True)
        self.fig_map, self.can_map = self._figure(right, (7, 6))

    def _ask_folder(self):
        folder = filedialog.askdirectory(title="Carpeta con nodos.csv, arcos.csv, demanda y congestión")
        if folder:
            self._guard(lambda: self.load(folder))

    def load(self, folder):
        self.case = load_case(folder)
        self.dm = self.cm = self.opt = None
        net = self.case.network()
        md, mc = self.case.missing_fraction()
        t0, t1 = self.case.horizon
        lines = [
            f"Carpeta: {Path(folder).name}",
            f"Nodos: {len(net.nodes)}  (depósitos: {len(net.depots)}, zonas: {net.n_unknowns})",
            f"Arcos: {len(net.arcs)}",
            f"  urbanos: {sum(a.road_type == 'urbana' for a in net.arcs)}",
            f"  periféricos: {sum(a.road_type == 'periferica' for a in net.arcs)}",
            f"κ = {net.kappa:g} S/(t·km)    horizonte {t0:g}–{t1:g} h",
            "",
            f"Registros de demanda: {len(self.case.demand_records)}",
            f"  faltantes: {100 * md:.1f} %",
            f"Registros de congestión: {len(self.case.congestion_records)}",
            f"  faltantes: {100 * mc:.1f} %",
            "",
            "Arcos (id  origen–destino  L[km]  Q[t/h]  tipo):",
        ]
        for a in net.arcs:
            lines.append(f"{a.id:>4} {a.u:>3}–{a.v:<3} {a.length:5.1f} {a.capacity:4.1f} {a.road_type}")
        self.summary.delete("1.0", "end")
        self.summary.insert("1.0", "\n".join(lines))
        self.fig_map.clear()
        ax = self.fig_map.add_subplot(111)
        P.draw_network(ax, net, title="Red logística (coordenadas en km)")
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
        self.status.set(f"Caso cargado: {len(self.case.demand_records)} registros de demanda.")

    # ------------------------------------------------------------------ pestaña 2: mínimos cuadrados
    def _build_fit_tab(self):
        tab = ttk.Frame(self.nb, padding=8)
        self.nb.add(tab, text="2. Mínimos cuadrados")
        left = ttk.Frame(tab)
        left.pack(side="left", fill="y", padx=(0, 8))
        box = ttk.LabelFrame(left, text="Modelos", padding=6)
        box.pack(fill="x")
        self.deg_var = tk.StringVar(value="8")
        self.harm_var = tk.StringVar(value="8")
        self.ls_var = tk.StringVar(value="QR de Householder")
        ttk.Label(box, text="Grado del polinomio de demanda").grid(row=0, column=0, sticky="w")
        ttk.Spinbox(box, from_=1, to=12, textvariable=self.deg_var, width=6).grid(row=0, column=1, padx=4)
        ttk.Label(box, text="Armónicos de congestión").grid(row=1, column=0, sticky="w")
        ttk.Spinbox(box, from_=1, to=12, textvariable=self.harm_var, width=6).grid(row=1, column=1, padx=4)
        ttk.Label(box, text="Algoritmo").grid(row=2, column=0, sticky="w")
        ttk.Combobox(box, textvariable=self.ls_var, values=list(LS_NAMES), state="readonly",
                     width=28).grid(row=3, column=0, columnspan=2, sticky="we", pady=2)
        ttk.Button(box, text="Ajustar modelos", style="Accent.TButton",
                   command=lambda: self._guard(self.fit_models)).grid(row=4, column=0, columnspan=2, sticky="we",
                                                                       pady=(6, 0))
        ttk.Label(left, text="Zona a visualizar").pack(anchor="w", pady=(10, 0))
        self.zone_combo = ttk.Combobox(left, state="readonly", width=10)
        self.zone_combo.pack(anchor="w")
        self.zone_combo.bind("<<ComboboxSelected>>", lambda e: self._guard(self.plot_fits))
        cols = ("serie", "n", "falt", "rmse", "r2", "cond")
        self.fit_table = ttk.Treeview(left, columns=cols, show="headings", height=20)
        for c, w, h in zip(cols, (70, 50, 45, 70, 60, 70), ("Serie", "n", "Falt.", "RMSE", "R²", "κ(A)")):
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
        for item in self.fit_table.get_children():
            self.fit_table.delete(item)
        for z, f in self.dm.fits.items():
            self.fit_table.insert("", "end", values=(z, f.n_obs, f.n_missing, f"{f.rmse:.4f}", f"{f.r2:.3f}",
                                                     f"{f.cond_A:.1e}"))
        for k, f in self.cm.fits.items():
            self.fit_table.insert("", "end", values=(k[:7], f.n_obs, f.n_missing, f"{f.rmse:.4f}", f"{f.r2:.3f}",
                                                     f"{f.cond_A:.1e}"))
        self.plot_fits()
        self.status.set(f"Modelos ajustados con {self.ls_var.get()}: demanda grado {deg}, congestión K = {harm}.")

    def plot_fits(self):
        if self.dm is None:
            return
        z = self.zone_combo.get()
        dg = group_records(self.case.demand_records, 2)
        t, y = dg[z]
        self.fig_fit.clear()
        ax1 = P.style_axes(self.fig_fit.add_subplot(211))
        ax1.scatter(t, y, s=6, color=P.SERIES[0], alpha=0.18, linewidths=0, label="Registros")
        hs = np.unique(t)
        means = [np.nanmean(y[t == h]) for h in hs]
        ax1.scatter(hs, means, s=18, color=P.INK, zorder=4, label="Media por franja")
        tt = np.linspace(self.dm.t_min, self.dm.t_max, 300)
        ax1.plot(tt, [self.dm.rate(z, s) for s in tt], color=P.SERIES[1], lw=2, label="Ajuste MC")
        name = self.case.network().node_by_id[z].name
        ax1.set_title(f"Demanda de {name}: d(t) [t/h]", loc="left")
        ax1.set_xlabel("Hora del día")
        ax1.legend(loc="upper right")
        ax2 = P.style_axes(self.fig_fit.add_subplot(212))
        cg = group_records(self.case.congestion_records, 2)
        tt = np.linspace(0, 24, 400)
        for k, (tc, yc) in cg.items():
            col = P.ROAD_COLORS[k]
            ax2.scatter(tc, yc, s=4, color=col, alpha=0.12, linewidths=0)
            ax2.plot(tt, [self.cm.factor(k, s) for s in tt], color=col, lw=2, label=f"Vía {P.ROAD_LABELS[k].lower()}")
        ax2.set_title("Índice de congestión g(t) = tiempo real / tiempo libre", loc="left")
        ax2.set_xlabel("Hora del día")
        ax2.set_xlim(0, 24)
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
        ttk.Combobox(box, textvariable=self.solver_var, values=list(SOLVER_NAMES), state="readonly",
                     width=22).grid(row=0, column=0, columnspan=2, sticky="we")
        ttk.Label(box, text="ω (SOR)").grid(row=1, column=0, sticky="w", pady=2)
        ttk.Entry(box, textvariable=self.omega_var, width=10).grid(row=1, column=1, sticky="w")
        ttk.Button(box, text="Calcular ω* (Young)", command=lambda: self._guard(self.compute_omega)).grid(
            row=2, column=0, columnspan=2, sticky="we")
        ttk.Label(box, text="Tolerancia").grid(row=3, column=0, sticky="w", pady=2)
        ttk.Entry(box, textvariable=self.tol_var, width=10).grid(row=3, column=1, sticky="w")
        ttk.Label(box, text="Máx. iteraciones").grid(row=4, column=0, sticky="w")
        ttk.Entry(box, textvariable=self.maxit_var, width=10).grid(row=4, column=1, sticky="w")
        hb = ttk.LabelFrame(left, text="Instante", padding=6)
        hb.pack(fill="x", pady=(8, 0))
        self.hour_var = tk.DoubleVar(value=18.25)
        self.hour_lbl = ttk.Label(hb, text="18:15 h")
        self.hour_lbl.pack(anchor="w")
        ttk.Scale(hb, from_=6, to=20, variable=self.hour_var, orient="horizontal", length=200,
                  command=lambda v: self.hour_lbl.config(text=self._hhmm(float(v)))).pack(fill="x")
        ttk.Button(left, text="Resolver flujo óptimo", style="Accent.TButton",
                   command=lambda: self._guard(self.solve_instant)).pack(fill="x", pady=8)
        self.kpi_net = tk.Text(left, width=38, height=22, font=("DejaVu Sans Mono", 9), relief="flat",
                               background="#f9f9f9")
        self.kpi_net.pack(fill="both", expand=True)
        right = ttk.Frame(tab)
        right.pack(side="left", fill="both", expand=True)
        self.fig_net, self.can_net = self._figure(right, (9, 5.5))

    @staticmethod
    def _hhmm(h):
        h = round(h * 4) / 4
        return f"{int(h):02d}:{int(round((h - int(h)) * 60)):02d} h"

    def _solver_config(self):
        method = SOLVER_NAMES[self.solver_var.get()]
        om = self.omega_var.get().strip().lower()
        omega = None if om in ("", "auto") else self._float(self.omega_var, "ω")
        cfg = SolverConfig(method=method, omega=omega, tol=self._float(self.tol_var, "Tolerancia"),
                           max_iter=self._int(self.maxit_var, "Máx. iteraciones"))
        cfg.validate()
        return cfg

    def compute_omega(self):
        self._need_models()
        t = round(self.hour_var.get() * 4) / 4
        net = self.opt.base
        rho = jacobi_spectral_radius(net.assemble(self.opt.resistances(net, t)))
        w = optimal_omega(rho)
        self.omega_var.set(f"{w:.4f}")
        self.status.set(f"ρ(Jacobi) = {rho:.6f} → ω* = {w:.4f} a las {self._hhmm(t)}")

    def solve_instant(self):
        self._need_models()
        cfg = self._solver_config()
        self.opt.solver = cfg
        self.opt._omegas.clear()
        t = round(self.hour_var.get() * 4) / 4
        sol = self.opt.solve_at(t)
        self.last_sol = sol
        net = self.opt.base
        self.fig_net.clear()
        gs = self.fig_net.add_gridspec(1, 2, width_ratios=[1.35, 1])
        ax = self.fig_net.add_subplot(gs[0, 0])
        pot = dict(zip(sol.unknowns, sol.potentials))
        P.draw_network(ax, net, flows=sol.flows, potentials=pot, colorbar_fig=self.fig_net,
                       title=f"Flujo óptimo a las {self._hhmm(t)}", label_potentials=True)
        ax2 = P.style_axes(self.fig_net.add_subplot(gs[0, 1]))
        res = sol.solver
        ax2.semilogy(range(len(res.residuals)), np.maximum(res.residuals, 1e-17),
                     color=P.METHOD_COLORS.get(res.method, P.SERIES[0]), lw=1.8)
        ax2.axhline(cfg.tol, color=P.AXIS, lw=1)
        ax2.set_title(f"Convergencia: {res.method}", loc="left")
        ax2.set_xlabel("Iteración k")
        ax2.set_ylabel("‖b − A x‖ / ‖b‖")
        self.can_net.draw()
        k_max = int(np.argmax(np.abs(sol.flows) / np.array([a.capacity for a in net.arcs])))
        a = net.arcs[k_max]
        w = f"{res.omega:.4f}" if res.omega else "—"
        lines = [
            f"Método:           {res.method}",
            f"ω:                {w}",
            f"Iteraciones:      {res.iterations}",
            f"Residuo relativo: {res.final_residual:.2e}",
            f"Tiempo:           {1000 * res.elapsed:.1f} ms",
            "",
            f"Demanda total:    {sol.demand.sum():.3f} t/h",
            f"Costo Φ*(t):      {sol.cost:.4f} S/h",
            f"½ pᵀd (dual):     {sol.dual_cost:.4f} S/h",
            f"Brecha dual:      {sol.duality_gap:.1e}",
            f"Conservación:     {net.conservation_residual(sol):.1e} t/h",
            "",
            "Salida por depósito (t/h):",
        ] + [f"  {k}: {v:.3f}" for k, v in sol.depot_output.items()] + [
            "",
            f"Arco más cargado: {a.id} ({a.u}–{a.v})",
            f"  utilización {abs(sol.flows[k_max]) / a.capacity:.2f}",
            "Rótulo de cada zona: costo marginal p (S/ por t)",
        ]
        self.kpi_net.delete("1.0", "end")
        self.kpi_net.insert("1.0", "\n".join(lines))
        self.status.set(f"{res.method}: {res.message}")

    # ------------------------------------------------------------------ pestaña 4: integración
    def _build_integration_tab(self):
        tab = ttk.Frame(self.nb, padding=8)
        self.nb.add(tab, text="4. Integración y escenarios")
        left = ttk.Frame(tab)
        left.pack(side="left", fill="y", padx=(0, 8))
        qb = ttk.LabelFrame(left, text="Cuadratura", padding=6)
        qb.pack(fill="x")
        self.quad_var = tk.StringVar(value="Gauss-Legendre")
        self.n_var = tk.StringVar(value="4")
        self.np_var = tk.StringVar(value="4")
        self.rtol_var = tk.StringVar(value="1e-9")
        ttk.Combobox(qb, textvariable=self.quad_var, values=list(QUAD_NAMES), state="readonly",
                     width=22).grid(row=0, column=0, columnspan=2, sticky="we")
        for r, (lbl, var) in enumerate((("Subintervalos / paneles", self.n_var), ("Puntos de Gauss", self.np_var),
                                        ("Tolerancia Romberg", self.rtol_var)), start=1):
            ttk.Label(qb, text=lbl).grid(row=r, column=0, sticky="w", pady=1)
            ttk.Entry(qb, textvariable=var, width=8).grid(row=r, column=1, sticky="w")
        sb = ttk.LabelFrame(left, text="Escenario", padding=6)
        sb.pack(fill="x", pady=(8, 0))
        self.t0_var = tk.StringVar(value="6")
        self.t1_var = tk.StringVar(value="20")
        self.shift_var = tk.StringVar(value="0")
        self.factor_var = tk.StringVar(value="1.0")
        for r, (lbl, var) in enumerate((("Inicio del turno [h]", self.t0_var), ("Fin del turno [h]", self.t1_var),
                                        ("Desplazamiento τ [h]", self.shift_var),
                                        ("Factor de demanda", self.factor_var))):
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
        ttk.Button(left, text="Calcular costo diario J", style="Accent.TButton",
                   command=lambda: self._guard(self.run_daily)).pack(fill="x", pady=(8, 2))
        ttk.Button(left, text="Ranking de ubicación del 2.º CD",
                   command=lambda: self._guard(self.run_ranking)).pack(fill="x", pady=2)
        ttk.Button(left, text="Barrido del turno τ ∈ [−3, 3] h",
                   command=lambda: self._guard(self.run_shift)).pack(fill="x", pady=2)
        ttk.Button(left, text="Exportar resultado diario (CSV)",
                   command=lambda: self._guard(self.export_daily)).pack(fill="x", pady=2)
        self.kpi_int = tk.Text(left, width=38, height=14, font=("DejaVu Sans Mono", 9), relief="flat",
                               background="#f9f9f9")
        self.kpi_int.pack(fill="both", expand=True, pady=(6, 0))
        right = ttk.Frame(tab)
        right.pack(side="left", fill="both", expand=True)
        self.fig_int, self.can_int = self._figure(right, (8, 6))

    def _quad_config(self):
        q = QuadConfig(method=QUAD_NAMES[self.quad_var.get()], n=self._int(self.n_var, "Subintervalos"),
                       n_points=self._int(self.np_var, "Puntos de Gauss"), tol=self._float(self.rtol_var, "Tolerancia"))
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

    def run_daily(self):
        self._need_models()
        self.opt.solver = self._solver_config()
        self.opt.quad = self._quad_config()
        sc = self._scenario()
        res = self.opt.daily(sc)
        self.last_daily = res
        prof = self.opt.profile(sc)
        self.fig_int.clear()
        ax = P.style_axes(self.fig_int.add_subplot(111))
        ax.plot(prof["t"], prof["cost"], color=P.SERIES[0], lw=2, label="Φ*(t) costo instantáneo")
        ev = sorted(res.evaluations)
        ax.scatter([e[0] for e in ev], [e[1] for e in ev], s=26, color=P.SERIES[1], zorder=4,
                   label=f"Nodos de {res.quad.method} ({res.quad.n_evals})")
        ax.fill_between(prof["t"], 0, prof["cost"], color=P.SERIES[0], alpha=0.08)
        ax.set_xlabel("Hora del día")
        ax.set_ylabel("S/ por hora")
        ax.set_title(f"J = ∫ Φ*(t) dt = S/ {res.J:,.2f} por día", loc="left")
        ax.legend(loc="upper right")
        self.can_int.draw()
        err = f"{res.quad.error_estimate:.2e}" if res.quad.error_estimate is not None else "—"
        lines = [
            f"Escenario:        {sc.name}",
            f"Costo diario J:   S/ {res.J:,.4f}",
            f"Volumen V:        {res.volume:.4f} t",
            f"Costo unitario:   S/ {res.unit_cost:.4f} por t",
            f"Cuadratura:       {res.quad.method}",
            f"Evaluaciones:     {res.quad.n_evals}",
            f"Error estimado:   {err}",
            f"Iter. internas:   {res.inner_iterations}",
            f"Tiempo:           {res.elapsed:.2f} s",
        ]
        self.kpi_int.delete("1.0", "end")
        self.kpi_int.insert("1.0", "\n".join(lines))
        self.status.set(f"Costo diario calculado: S/ {res.J:,.2f}")

    def run_ranking(self):
        self._need_models()
        self.opt.solver = self._solver_config()
        self.opt.quad = self._quad_config()
        sc = self._scenario()
        rows = self.opt.rank_depot_candidates(replace(sc, extra_depots=()))
        self.fig_int.clear()
        ax = P.style_axes(self.fig_int.add_subplot(111))
        names = [r["nombre"] for r in rows][::-1]
        vals = [r["ahorro_pct"] for r in rows][::-1]
        ax.barh(names, vals, color=P.SERIES[0], height=0.6)
        ax.set_xlabel("Ahorro del costo diario [%]")
        ax.set_title("Ubicación del segundo centro de distribución", loc="left")
        self.can_int.draw()
        best = rows[0]
        self.kpi_int.delete("1.0", "end")
        self.kpi_int.insert("1.0", f"Mejor ubicación: {best['nombre']}\nJ = S/ {best['J']:,.2f}\n"
                                   f"Ahorro: {best['ahorro_pct']:.1f} %")

    def run_shift(self):
        self._need_models()
        self.opt.solver = self._solver_config()
        self.opt.quad = self._quad_config()
        sc = self._scenario()
        rows = self.opt.scan_shift(replace(sc, shift=0.0))
        self.fig_int.clear()
        ax = P.style_axes(self.fig_int.add_subplot(111))
        ax.plot([r["shift"] for r in rows], [r["J"] for r in rows], color=P.SERIES[0], marker="o", ms=4)
        best = min(rows, key=lambda r: r["J"])
        ax.scatter([best["shift"]], [best["J"]], s=60, color=P.SERIES[1], zorder=5)
        ax.set_xlabel("Desplazamiento del turno τ [h]")
        ax.set_ylabel("Costo diario J [S/]")
        ax.set_title("Sensibilidad del costo al horario de despacho", loc="left")
        self.can_int.draw()
        self.kpi_int.delete("1.0", "end")
        self.kpi_int.insert("1.0", f"Mejor desplazamiento: τ = {best['shift']:+.2f} h\nJ = S/ {best['J']:,.2f}")

    def export_daily(self):
        if self.last_daily is None:
            raise ValueError("Primero calcule el costo diario.")
        path = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="resultado_diario.csv",
                                            filetypes=[("CSV", "*.csv")])
        if path:
            export_daily(path, self.last_daily, self.opt.network(self.last_daily.scenario))
            self.status.set(f"Exportado: {path}")


def main(data_dir=None):
    app = App(data_dir)
    app.mainloop()
