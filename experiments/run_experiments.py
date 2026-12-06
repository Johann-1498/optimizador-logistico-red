"""Genera todas las figuras y tablas numéricas de los informes y del paper.

Uso:  python experiments/run_experiments.py [--rapido]
Salida: docs/figuras/*.pdf|png y docs/resultados.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.dataio.loader import load_case  # noqa: E402
from src.dataio.synthetic import grid_network, truth_models  # noqa: E402
from src.models import (  # noqa: E402
    CongestionModel, DemandModel, LogisticsOptimizer, QuadConfig, Scenario, SolverConfig,
)
from src.models.profiles import group_records  # noqa: E402
from src.numerics import (  # noqa: E402
    FourierBasis, PolynomialBasis, asymptotic_rate, conjugate_gradient, cross_validate, fit, gauss_legendre,
    gauss_seidel, gauss_solve, jacobi, jacobi_spectral_radius, optimal_omega, romberg, simpson, sor,
    trapezoid,
)
from src.numerics.direct_solvers import spd_extreme_eigenvalues  # noqa: E402
from src.ui import plotting as P  # noqa: E402

FIG = ROOT / "docs" / "figuras"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update(P.RC)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.labelsize": 7.5})
W1 = 3.45
W2 = 7.1
R = {}


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- datos y modelos
case = load_case(ROOT / "data" / "arequipa")
net = case.network()
truth_d, truth_c = truth_models(json.loads((ROOT / "data" / "arequipa" / "verdad.json").read_text()))
zones = [n.id for n in net.nodes if n.kind == "zona"]
dg = group_records(case.demand_records, 2)
cg = group_records(case.congestion_records, 2)
TT = np.linspace(6, 20, 561)


def exp_least_squares():
    log("E1 mínimos cuadrados: selección de grado y condicionamiento")
    rows = []
    for g in range(1, 11):
        b = PolynomialBasis(g, 6, 20)
        cv, tr, aic, bic, cond = [], [], [], [], []
        for z in zones:
            t, y = dg[z]
            m = np.nanmean(y)
            cv.append(cross_validate(t, y, b, by_abscissa=True)[0] / m)
            f = fit(t, y, b)
            yt = np.array([truth_d.rate(z, s) for s in TT])
            tr.append(math.sqrt(np.mean((np.maximum(f.predict(TT), 0) - yt) ** 2)) / np.mean(yt))
            aic.append(f.aic)
            bic.append(f.bic)
            cond.append(f.cond_A)
        rows.append({"grado": g, "cv": float(np.mean(cv)), "verdad": float(np.mean(tr)), "aic": float(np.sum(aic)),
                     "bic": float(np.sum(bic)), "cond": float(np.mean(cond))})
    cvmin = min(r["cv"] for r in rows)
    chosen = next(r["grado"] for r in rows if r["cv"] <= 1.01 * cvmin)
    R["mc_demanda_seleccion"] = rows
    R["mc_demanda_grado"] = chosen
    fig, ax = plt.subplots(figsize=(W1, 2.2), constrained_layout=True)
    P.style_axes(ax)
    g = [r["grado"] for r in rows]
    ax.plot(g, [100 * r["cv"] for r in rows], color=P.SERIES[0], marker="o", ms=4,
            label="Validación cruzada (deja una franja fuera)")
    ax.plot(g, [100 * r["verdad"] for r in rows], color=P.SERIES[1], marker="s", ms=4,
            label="Error frente al perfil verdadero")
    ax.axvline(chosen, color=P.AXIS, lw=1)
    ax.annotate(f"grado elegido = {chosen}", (chosen, 9.0), xytext=(4, 0), textcoords="offset points",
                fontsize=7, color=P.INK, ha="left")
    ax.set_xlabel("Grado del polinomio")
    ax.set_ylabel("Error relativo [%]")
    ax.set_ylim(0, 31)
    ax.set_xticks(g)
    ax.legend(loc="upper right")
    save(fig, "mc_seleccion_grado")

    cond_rows = []
    rng = np.random.default_rng(1)
    t_all, y_all = dg["CER"]
    mask = np.isfinite(y_all)
    t_all, y_all = t_all[mask], y_all[mask]
    tt = np.linspace(6, 20, 281)
    for deg in (4, 6, 8, 9, 10):
        ref = fit(t_all, y_all, PolynomialBasis(deg, 6, 20, True), "qr").predict(tt)
        for scaled in (True, False):
            b = PolynomialBasis(deg, 6, 20, scaled)
            q = fit(t_all, y_all, b, "qr")
            row = {"grado": deg, "escalada": scaled, "cond": q.cond_A,
                   "err_qr": float(np.max(np.abs(q.predict(tt) - ref)) / np.max(np.abs(ref)))}
            try:
                ne = fit(t_all, y_all, b, "normal")
                row["err_normal"] = float(np.max(np.abs(ne.predict(tt) - ref)) / np.max(np.abs(ref)))
            except ValueError:
                row["err_normal"] = None
            cond_rows.append(row)
    R["mc_condicionamiento"] = cond_rows

    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.45), sharey=False, constrained_layout=True)
    for ax, z in zip(axes, ("CCO", "CER")):
        P.style_axes(ax)
        t, y = dg[z]
        ax.scatter(t, y, s=3, color=P.SERIES[0], alpha=0.15, linewidths=0)
        hs = np.unique(t)
        ax.scatter(hs, [np.nanmean(y[t == h]) for h in hs], s=9, color=P.INK, zorder=4, label="Media por franja")
        f = fit(t, y, PolynomialBasis(chosen, 6, 20))
        ax.plot(TT, f.predict(TT), color=P.SERIES[1], lw=1.8, label=f"Ajuste MC (grado {chosen}, QR)")
        ax.plot(TT, [truth_d.rate(z, s) for s in TT], color=P.INK, lw=1.0, ls=(0, (4, 2)), label="Perfil verdadero")
        ax.set_title(f"{net.node_by_id[z].name}: R² = {f.r2:.3f}, κ(A) = {f.cond_A:.0f}", loc="left")
        ax.set_xlabel("Hora del día")
        ax.set_xlim(6, 20)
    axes[0].set_ylabel("Tasa de despacho d(t) [t/h]")
    from matplotlib.lines import Line2D
    h, lab = axes[0].get_legend_handles_labels()
    h = [Line2D([0], [0], marker="o", color="w", markerfacecolor=P.SERIES[0], markersize=5)] + h
    lab = ["Registros (8 % faltantes)"] + lab
    fig.legend(h, lab, loc="outside lower center", ncol=4)
    save(fig, "mc_ajuste_demanda")

    log("E2 mínimos cuadrados: congestión (Fourier)")
    krows = []
    for K in range(1, 13):
        b = FourierBasis(K)
        cvs, trs = [], []
        for rt in ("urbana", "periferica"):
            t, y = cg[rt]
            cvs.append(cross_validate(t, y, b, k=5)[0])
            f = fit(t, y, b)
            tt2 = np.linspace(0, 24, 481)
            gt = np.array([truth_c.factor(rt, s) for s in tt2])
            trs.append(math.sqrt(np.mean((f.predict(tt2) - gt) ** 2)))
        krows.append({"K": K, "cv": float(np.mean(cvs)), "verdad": float(np.mean(trs))})
    kmin = min(r["cv"] for r in krows)
    Kc = next(r["K"] for r in krows if r["cv"] <= 1.01 * kmin)
    R["mc_congestion_seleccion"] = krows
    R["mc_congestion_K"] = Kc
    fig, ax = plt.subplots(figsize=(W1, 2.2), constrained_layout=True)
    P.style_axes(ax)
    tt2 = np.linspace(0, 24, 481)
    stats = {}
    for i, rt in enumerate(("urbana", "periferica")):
        t, y = cg[rt]
        col = P.ROAD_COLORS[rt]
        ax.scatter(t, y, s=2, color=col, alpha=0.10, linewidths=0)
        f = fit(t, y, FourierBasis(Kc))
        stats[rt] = {"r2": f.r2, "rmse": f.rmse, "cond": f.cond_A, "n": f.n_obs, "faltantes": f.n_missing}
        ax.plot(tt2, f.predict(tt2), color=col, lw=1.8, label=f"Vía {P.ROAD_LABELS[rt].lower()} (R² = {f.r2:.3f})")
        ax.plot(tt2, [truth_c.factor(rt, s) for s in tt2], color=P.INK, lw=0.8, ls=(0, (4, 2)))
    ax.plot([], [], color=P.INK, lw=0.8, ls=(0, (4, 2)), label="Perfil verdadero")
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 4))
    ax.set_xlabel("Hora del día")
    ax.set_ylabel("Índice de congestión g(t)")
    ax.legend(loc="upper left")
    save(fig, "mc_ajuste_congestion")
    R["mc_congestion_stats"] = stats
    return chosen, Kc


def build_optimizer(deg, K, solver=None, quad=None, demand=None, cong=None):
    dm = demand or DemandModel.from_records(case.demand_records, deg, 6, 20)
    cm = cong or CongestionModel.from_records(case.congestion_records, K)
    return LogisticsOptimizer(net, dm, cm, solver or SolverConfig(), quad or QuadConfig())


def exp_iterative(opt):
    log("E4 métodos iterativos en la red de Arequipa")
    out = {}
    for label, t in (("pico", 18.25), ("valle", 12.0)):
        A = net.assemble(opt.resistances(net, t))
        b = opt.demand_vector(net, t, Scenario())
        xs = gauss_solve(A.to_dense(), b)
        rho = jacobi_spectral_radius(A)
        w = optimal_omega(rho)
        lmin, lmax = spd_extreme_eigenvalues(A.to_dense())
        runs = {"Jacobi": jacobi(A, b, tol=1e-10), "Gauss-Seidel": gauss_seidel(A, b, tol=1e-10),
                "SOR": sor(A, b, omega=w, tol=1e-10), "Gradiente conjugado": conjugate_gradient(A, b, tol=1e-10)}
        scan = np.round(np.arange(1.0, 1.951, 0.01), 2)
        its = [sor(A, b, omega=float(om), tol=1e-10).iterations for om in scan]
        tab = {}
        for k, r in runs.items():
            reps = 5
            t0 = time.perf_counter()
            for _ in range(reps):
                if k == "Jacobi":
                    jacobi(A, b, tol=1e-10)
                elif k == "Gauss-Seidel":
                    gauss_seidel(A, b, tol=1e-10)
                elif k == "SOR":
                    sor(A, b, omega=w, tol=1e-10)
                else:
                    conjugate_gradient(A, b, tol=1e-10)
            ms = 1000 * (time.perf_counter() - t0) / reps
            tab[k] = {"iter": r.iterations, "ms": ms, "residuo": r.final_residual,
                      "error": float(np.max(np.abs(r.x - xs)) / np.max(np.abs(xs))),
                      "tasa": asymptotic_rate(r.residuals, 10)}
        out[label] = {"t": t, "rho": rho, "omega": w, "lmin": lmin, "lmax": lmax, "kappa": lmax / lmin,
                      "nnz": A.nnz, "n": A.n, "metodos": tab, "omega_scan": [float(x) for x in scan],
                      "iter_scan": its, "omega_mejor": float(scan[int(np.argmin(its))]),
                      "iter_mejor": int(min(its)), "dominancia": A.diagonal_dominance()}
        if label == "pico":
            fig, axes = plt.subplots(1, 2, figsize=(W2, 2.5), constrained_layout=True)
            ax = P.style_axes(axes[0])
            for k, r in runs.items():
                ax.semilogy(range(len(r.residuals)), np.maximum(r.residuals, 1e-16), color=P.METHOD_COLORS[k],
                            ls=P.METHOD_STYLES[k], lw=1.6, label=f"{k} ({r.iterations} it.)")
            ax.axhline(1e-10, color=P.AXIS, lw=0.8)
            ax.set_xlabel("Iteración k")
            ax.set_ylabel("Residuo relativo ‖b − Ax‖/‖b‖")
            ax.set_title("Convergencia a las 18:15 h (hora punta)", loc="left")
            ax.legend(loc="upper right")
            ax.set_xlim(0, max(len(r.residuals) for r in runs.values()))
            ax2 = P.style_axes(axes[1])
            keep = scan <= 1.90
            ax2.plot(scan[keep], np.array(its)[keep], color=P.SERIES[2], lw=1.6)
            ax2.scatter([w], [runs["SOR"].iterations], s=24, color=P.SERIES[0], zorder=5)
            ax2.annotate(f"ω* de Young = {w:.3f}: {runs['SOR'].iterations} it.", (w, runs["SOR"].iterations),
                         xytext=(1.02, 62), textcoords="data", fontsize=7, color=P.INK, ha="left", va="center",
                         arrowprops=dict(arrowstyle="-", color=P.AXIS, lw=0.8))
            ob = out[label]["omega_mejor"]
            ax2.scatter([ob], [min(its)], s=24, color=P.SERIES[1], zorder=5)
            ax2.annotate(f"mínimo empírico ω = {ob:.2f}: {min(its)} it.", (ob, min(its)), xytext=(1.02, 28),
                         textcoords="data", fontsize=7, color=P.INK, ha="left", va="center",
                         arrowprops=dict(arrowstyle="-", color=P.AXIS, lw=0.8))
            ax2.annotate(f"Gauss-Seidel: {its[0]} it.", (1.0, its[0]), xytext=(6, -2), textcoords="offset points",
                         fontsize=7, color=P.INK)
            ax2.set_xlabel("Factor de relajación ω")
            ax2.set_ylabel("Iteraciones de SOR")
            ax2.set_ylim(0, max(np.array(its)[keep]) * 1.1)
            ax2.set_title("Barrido de ω en SOR", loc="left")
            save(fig, "iter_convergencia_omega")
    R["iterativos_arequipa"] = out


def exp_scalability():
    log("E5 escalabilidad en rejillas")
    rows = []
    for m in (10, 20, 30, 40):
        g = grid_network(m)
        A = g.assemble(g.base_resistance)
        b = np.ones(A.n)
        rho = jacobi_spectral_radius(A)
        w = optimal_omega(rho)
        row = {"m": m, "n": A.n, "nnz": A.nnz, "rho": rho, "rho_teorico": math.cos(math.pi / (m + 1)), "omega": w}
        for k, fn in (("Jacobi", lambda: jacobi(A, b, tol=1e-8, max_iter=100000)),
                      ("Gauss-Seidel", lambda: gauss_seidel(A, b, tol=1e-8, max_iter=100000)),
                      ("SOR", lambda: sor(A, b, omega=w, tol=1e-8, max_iter=100000)),
                      ("Gradiente conjugado", lambda: conjugate_gradient(A, b, tol=1e-8))):
            t0 = time.perf_counter()
            r = fn()
            row[k] = {"iter": r.iterations, "s": time.perf_counter() - t0, "ok": r.converged}
        D = A.to_dense()
        t0 = time.perf_counter()
        gauss_solve(D, b)
        row["Gauss denso"] = {"s": time.perf_counter() - t0, "memoria_MB": D.nbytes / 2 ** 20}
        rows.append(row)
        log(f"   m={m}: " + ", ".join(f"{k} {row[k]['iter']}" for k in ("Jacobi", "Gauss-Seidel", "SOR", "Gradiente conjugado")))
    R["escalabilidad"] = rows
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.6), constrained_layout=True)
    n = [r["n"] for r in rows]
    ax = P.style_axes(axes[0])
    for k in ("Jacobi", "Gauss-Seidel", "SOR", "Gradiente conjugado"):
        ax.loglog(n, [r[k]["iter"] for r in rows], color=P.METHOD_COLORS[k], ls=P.METHOD_STYLES[k], marker="o",
                  ms=4, label=k)
    ax.set_xlabel("Número de incógnitas n")
    ax.set_ylabel("Iteraciones (tol = 10⁻⁸)")
    ax.set_title("Iteraciones frente al tamaño (rejilla m×m)", loc="left")
    ax2 = P.style_axes(axes[1])
    for k in ("Jacobi", "Gauss-Seidel", "SOR", "Gradiente conjugado"):
        ax2.loglog(n, [r[k]["s"] for r in rows], color=P.METHOD_COLORS[k], ls=P.METHOD_STYLES[k], marker="o", ms=4,
                   label=k)
    ax2.loglog(n, [r["Gauss denso"]["s"] for r in rows], color=P.INK, marker="s", ms=4, lw=1.2,
               label="Gauss denso (pivoteo parcial)")
    ax2.set_xlabel("Número de incógnitas n")
    ax2.set_ylabel("Tiempo [s]")
    ax2.set_title("Tiempo de cómputo", loc="left")
    h, lab = ax2.get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=5)
    save(fig, "iter_escalabilidad")


def exp_integration(deg, K):
    log("E6 integración: referencia, órdenes y piso de error")
    ref_opt = build_optimizer(deg, K, SolverConfig(method="cg", tol=1e-14))
    t0 = time.perf_counter()
    J_ref = ref_opt.daily(Scenario(), QuadConfig("gauss-legendre", 64, 6)).J
    J_rom = ref_opt.daily(Scenario(), QuadConfig("romberg", tol=1e-12)).J
    log(f"   J_ref = {J_ref:.10f}  Romberg = {J_rom:.10f}  ({time.perf_counter() - t0:.1f}s)")
    R["J_ref"] = J_ref
    R["J_romberg"] = J_rom
    curves = {}
    rows = []
    for name, cfgs in (("Trapecio", [QuadConfig("trapecio", n) for n in (4, 8, 16, 32, 64, 128, 256)]),
                       ("Simpson 1/3", [QuadConfig("simpson", n) for n in (4, 8, 16, 32, 64, 128, 256)]),
                       ("Gauss-Legendre (4 puntos)", [QuadConfig("gauss-legendre", n, 4) for n in (1, 2, 4, 8, 16, 32)])):
        ev, er = [], []
        for q in cfgs:
            r = ref_opt.daily(Scenario(), q)
            ev.append(r.quad.n_evals)
            er.append(abs(r.J - J_ref) / J_ref)
            rows.append({"metodo": name, "n": q.n, "evals": r.quad.n_evals, "J": r.J, "err_rel": er[-1],
                         "estimado": r.quad.error_estimate})
        curves[name] = (ev, er)
    rom = ref_opt.daily(Scenario(), QuadConfig("romberg", tol=1e-13))
    tab = rom.quad.table
    ev_r = [2 ** k + 1 for k in range(len(tab))]
    er_r = [abs(tab[k][k] - J_ref) / J_ref for k in range(len(tab))]
    curves["Romberg"] = (ev_r, er_r)
    R["romberg_tabla"] = [row[:5] for row in tab[:7]]
    R["romberg_diagonal"] = [{"nivel": k, "evals": 2 ** k + 1, "valor": tab[k][k],
                              "err_rel": abs(tab[k][k] - J_ref) / J_ref} for k in range(len(tab))]
    R["integracion_convergencia"] = rows
    orders = {}
    for name in ("Trapecio", "Simpson 1/3"):
        e = curves[name][1]
        orders[name] = [math.log2(e[i] / e[i + 1]) for i in range(len(e) - 1) if e[i + 1] > 0]
    e = curves["Gauss-Legendre (4 puntos)"][1]
    orders["Gauss-Legendre (4 puntos)"] = [math.log2(e[i] / e[i + 1]) for i in range(len(e) - 1) if e[i + 1] > 1e-15]
    R["ordenes_observados"] = orders
    gl_p = []
    for p in (2, 3, 4, 5, 6):
        r = ref_opt.daily(Scenario(), QuadConfig("gauss-legendre", 4, p))
        gl_p.append({"p": p, "evals": r.quad.n_evals, "err_rel": abs(r.J - J_ref) / J_ref})
    R["gl_puntos"] = gl_p

    fig, ax = plt.subplots(figsize=(W1, 2.5), constrained_layout=True)
    P.style_axes(ax)
    for (name, (ev, er)), col, ls in zip(curves.items(), P.SERIES[:4], ["-", "--", ":", "-."]):
        pts = [(a, b) for a, b in zip(ev, er) if b > 1e-13]
        ax.loglog([p[0] for p in pts], [p[1] for p in pts], color=col, ls=ls, marker="o", ms=3.5, lw=1.5,
                  label=name)
    ax.axhline(1e-13, color=P.AXIS, lw=0.8)
    ax.annotate("exactitud de la referencia", (3, 1e-13), xytext=(0, 3), textcoords="offset points", fontsize=6.5,
                color=P.INK2)
    ax.set_xlabel("Evaluaciones del integrando (= sistemas resueltos)")
    ax.set_ylabel("Error relativo en J")
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=2)
    ax.set_ylim(3e-14, 2e-1)
    save(fig, "int_error_evaluaciones")

    floor = []
    fig, ax = plt.subplots(figsize=(W1, 2.2), constrained_layout=True)
    P.style_axes(ax)
    for tol, col in zip((1e-4, 1e-6, 1e-8, 1e-12), P.SERIES[:4]):
        o = build_optimizer(deg, K, SolverConfig(method="sor", tol=tol))
        ev, er, it = [], [], []
        for npan in (1, 2, 4, 8, 16, 32):
            r = o.daily(Scenario(), QuadConfig("gauss-legendre", npan, 4))
            ev.append(r.quad.n_evals)
            er.append(max(abs(r.J - J_ref) / J_ref, 1e-16))
            it.append(r.inner_iterations)
        floor.append({"tol": tol, "evals": ev, "err": er, "iter": it})
        ax.loglog(ev, er, color=col, marker="o", ms=3.5, lw=1.5, label=f"tol del solver = {tol:.0e}")
    ax.set_xlabel("Evaluaciones (Gauss-Legendre 4 puntos)")
    ax.set_ylabel("Error relativo en J")
    ax.legend(loc="upper right")
    save(fig, "int_piso_tolerancia")
    R["piso_tolerancia"] = floor

    warm = {}
    for m in ("jacobi", "gauss-seidel", "sor", "cg"):
        a = build_optimizer(deg, K, SolverConfig(method=m, tol=1e-10, warm_start=True)).daily(
            Scenario(), QuadConfig("gauss-legendre", 8, 4))
        b = build_optimizer(deg, K, SolverConfig(method=m, tol=1e-10, warm_start=False)).daily(
            Scenario(), QuadConfig("gauss-legendre", 8, 4))
        warm[m] = {"caliente": a.inner_iterations, "frio": b.inner_iterations,
                   "ahorro_pct": 100 * (1 - a.inner_iterations / b.inner_iterations)}
    R["arranque_caliente"] = warm


def exp_results(deg, K):
    log("E3/E7 resultados: verdad, perfiles, mapas y escenarios")
    opt = build_optimizer(deg, K)
    optT = LogisticsOptimizer(net, truth_d, truth_c, SolverConfig(method="cg", tol=1e-13))
    base = opt.daily(Scenario())
    trueJ = optT.daily(Scenario(), QuadConfig("gauss-legendre", 32, 6))
    class NoCong:
        def factors(self, rts, t):
            return np.ones(len(rts))
    nocong = LogisticsOptimizer(net, opt.demand, NoCong()).daily(Scenario())
    jd = LogisticsOptimizer(net, opt.demand, truth_c, SolverConfig(method="cg", tol=1e-13)).daily(
        Scenario(), QuadConfig("gauss-legendre", 32, 6)).J
    jc = LogisticsOptimizer(net, truth_d, opt.congestion, SolverConfig(method="cg", tol=1e-13)).daily(
        Scenario(), QuadConfig("gauss-legendre", 32, 6)).J
    R["sesgo"] = {"J_dfit_gverdad": jd, "J_dverdad_gfit": jc,
                  "aporte_demanda_pct": 100 * (jd / trueJ.J - 1), "aporte_congestion_pct": 100 * (jc / trueJ.J - 1)}
    R["base"] = {"J": base.J, "V": base.volume, "unit": base.unit_cost, "evals": base.quad.n_evals,
                 "iter": base.inner_iterations, "omega": base.omega, "s": base.elapsed,
                 "J_verdad": trueJ.J, "V_verdad": trueJ.volume, "err_J_pct": 100 * (base.J / trueJ.J - 1),
                 "err_V_pct": 100 * (base.volume / trueJ.volume - 1), "J_sin_congestion": nocong.J,
                 "rho": opt.rho_jacobi(Scenario())}
    # caso con 20 % de faltantes
    c20 = load_case(ROOT / "data" / "pruebas" / "faltantes_20")
    t20d, t20c = truth_models(json.loads((ROOT / "data" / "pruebas" / "faltantes_20" / "verdad.json").read_text()))
    o20 = LogisticsOptimizer(c20.network(), DemandModel.from_records(c20.demand_records, deg, 6, 20),
                             CongestionModel.from_records(c20.congestion_records, K))
    r20 = o20.daily(Scenario())
    T20 = LogisticsOptimizer(c20.network(), t20d, t20c, SolverConfig(method="cg", tol=1e-13)).daily(
        Scenario(), QuadConfig("gauss-legendre", 32, 6))
    sol = o20.solve_at(18.25)
    R["e2e_20"] = {"faltantes": c20.missing_fraction(), "J": r20.J, "J_verdad": T20.J,
                   "err_J_pct": 100 * (r20.J / T20.J - 1), "V": r20.volume, "V_verdad": T20.volume,
                   "err_V_pct": 100 * (r20.volume / T20.volume - 1), "conservacion": o20.base.conservation_residual(sol),
                   "brecha": sol.duality_gap}

    # verificación de leyes de conservación a lo largo del día
    prof = opt.profile(Scenario(), np.linspace(6, 20, 141))
    cons, gaps = [], []
    for t in np.linspace(6, 20, 57):
        s = opt.solve_at(float(t))
        cons.append(net.conservation_residual(s))
        gaps.append(s.duality_gap)
    exits = sum(base.arc_tonnage[a] for a in ("E01", "E02", "E03"))
    R["conservacion"] = {"max_kirchhoff": float(max(cons)), "max_brecha": float(max(gaps)),
                         "salida_cd_t": exits, "volumen_t": base.volume,
                         "dif_rel": abs(exits - base.volume) / base.volume}

    fig, axes = plt.subplots(3, 1, figsize=(W1, 4.3), sharex=True, constrained_layout=True)
    ax = P.style_axes(axes[0])
    ax.plot(prof["t"], prof["demand"], color=P.SERIES[0], lw=1.6)
    ax.set_ylabel("Σ d(t) [t/h]")
    ax.set_title("Demanda total ajustada", loc="left")
    ax = P.style_axes(axes[1])
    for rt in ("urbana", "periferica"):
        ax.plot(prof["t"], [opt.congestion.factor(rt, s) for s in prof["t"]], color=P.ROAD_COLORS[rt], lw=1.6,
                label=f"Vía {P.ROAD_LABELS[rt].lower()}")
    ax.set_ylabel("g(t)")
    ax.set_title("Índice de congestión ajustado", loc="left")
    ax.legend(loc="upper left", ncol=2)
    ax = P.style_axes(axes[2])
    ax.plot(prof["t"], prof["cost"], color=P.SERIES[2], lw=1.8)
    ax.fill_between(prof["t"], 0, prof["cost"], color=P.SERIES[2], alpha=0.10)
    ev = sorted(base.evaluations)
    ax.scatter([e[0] for e in ev], [e[1] for e in ev], s=10, color=P.INK, zorder=4, label="Nodos de Gauss-Legendre")
    ax.set_ylabel("Φ*(t) [S/h]")
    ax.set_title(f"Costo óptimo Φ*(t); J = S/ {base.J:,.0f} por día", loc="left")
    ax.set_xlabel("Hora del día")
    ax.set_xlim(6, 20)
    ax.legend(loc="upper right")
    save(fig, "res_perfiles_dia")

    per = np.array([a.road_type == "periferica" for a in net.arcs])
    L = np.array([a.length for a in net.arcs])
    F = np.abs(prof["flows"]) * L
    share = F[:, per].sum(1) / F.sum(1)
    R["participacion_periferica"] = {"min": float(share.min()), "max": float(share.max()),
                                     "t_max": float(prof["t"][share.argmax()]), "t_min": float(prof["t"][share.argmin()]),
                                     "a_las_10": float(np.interp(10, prof["t"], share)),
                                     "a_las_1815": float(np.interp(18.25, prof["t"], share))}
    e01 = [a.id for a in net.arcs].index("E01")
    s10, s18 = opt.solve_at(10.0), opt.solve_at(18.25)
    R["E01_fraccion"] = {"10h": float(abs(s10.flows[e01]) / s10.demand.sum()),
                         "1815h": float(abs(s18.flows[e01]) / s18.demand.sum())}
    R["potenciales_1815"] = dict(zip(s18.unknowns, [float(x) for x in s18.potentials]))
    R["costo_10h"] = s10.cost
    R["costo_1815h"] = s18.cost
    fmax = max(np.abs(s10.flows).max(), np.abs(s18.flows).max())
    umax = max(max(abs(f) / a.capacity for f, a in zip(s.flows, net.arcs)) for s in (s10, s18))
    fig, axes = plt.subplots(1, 2, figsize=(W2, 3.3), constrained_layout=True)
    for ax, s, ttl in ((axes[0], s10, "10:00 h (pico de demanda)"), (axes[1], s18, "18:15 h (punta de tránsito)")):
        P.draw_network(ax, net, flows=s.flows, title=f"{ttl}; Φ* = {s.cost:.0f} S/h", flow_scale=fmax, util_max=umax,
                       colorbar_fig=fig if ax is axes[1] else None)
    save(fig, "res_mapas_flujo")

    log("   escenarios: segundo CD, turno, cierres, demanda")
    rank = opt.rank_depot_candidates(Scenario())
    R["ranking_cd"] = rank
    best = rank[0]["zona"]
    shift = opt.scan_shift(Scenario(), np.arange(-3, 3.001, 0.25))
    R["barrido_turno"] = shift
    closures = []
    for a in net.arcs:
        try:
            r = opt.daily(Scenario(closed_arcs=(a.id,)))
            closures.append({"arco": a.id, "u": a.u, "v": a.v, "tipo": a.road_type, "J": r.J,
                             "aumento_pct": 100 * (r.J / base.J - 1)})
        except Exception as exc:
            closures.append({"arco": a.id, "u": a.u, "v": a.v, "tipo": a.road_type, "J": None, "error": str(exc)})
    closures.sort(key=lambda d: -(d["aumento_pct"] if d.get("J") else 1e9))
    R["cierres"] = closures
    growth = []
    for fct in (0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5):
        growth.append({"factor": fct, "J": opt.daily(Scenario(demand_factor=fct)).J})
    R["crecimiento"] = growth

    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.5), constrained_layout=True)
    ax = P.style_axes(axes[0])
    top = rank[:8][::-1]
    ax.barh([r["nombre"] for r in top], [r["ahorro_pct"] for r in top], color=P.SERIES[0], height=0.62)
    ax.grid(axis="y", visible=False)
    ax.annotate(f"{rank[0]['ahorro_pct']:.1f} %", (rank[0]["ahorro_pct"], len(top) - 1), xytext=(3, 0),
                textcoords="offset points", va="center", fontsize=7, color=P.INK)
    ax.set_xlabel("Reducción del costo diario [%]")
    ax.set_xlim(0, 85)
    ax.set_title("Segundo CD: 8 mejores ubicaciones", loc="left")
    ax2 = P.style_axes(axes[1])
    ax2.plot([r["shift"] for r in shift], [r["J"] for r in shift], color=P.SERIES[0], lw=1.6, marker="o", ms=3)
    bs = min(shift, key=lambda r: r["J"])
    ws = max(shift, key=lambda r: r["J"])
    ax2.scatter([bs["shift"]], [bs["J"]], s=26, color=P.SERIES[1], zorder=5)
    ax2.annotate(f"mínimo: τ = {bs['shift']:+.2f} h, S/ {bs['J']:,.0f}", (bs["shift"], bs["J"]), xytext=(0, -9),
                 textcoords="offset points", fontsize=7, color=P.INK, ha="center", va="top")
    ax2.annotate(f"máximo: τ = {ws['shift']:+.2f} h, S/ {ws['J']:,.0f}", (ws["shift"], ws["J"]), xytext=(0, 8),
                 textcoords="offset points", fontsize=7, color=P.INK, ha="left", va="bottom")
    lo = min(r["J"] for r in shift)
    hi = max(r["J"] for r in shift)
    ax2.set_ylim(lo - 0.22 * (hi - lo), hi + 0.2 * (hi - lo))
    ax2.set_xlabel("Desplazamiento del turno τ [h]")
    ax2.set_ylabel("Costo diario J [S/]")
    ax2.set_title("Sensibilidad al horario de despacho", loc="left")
    save(fig, "res_escenarios")

    sc_best = Scenario(extra_depots=(best,))
    s2 = opt.solve_at(18.25, sc_best)
    nb = opt.network(sc_best)
    fig, ax = plt.subplots(figsize=(W1, 3.0), constrained_layout=True)
    P.draw_network(ax, nb, flows=s2.flows, title=f"Con 2.º CD en {net.node_by_id[best].name} (18:15 h)",
                   flow_scale=fmax, util_max=umax, colorbar_fig=fig)
    save(fig, "res_mapa_segundo_cd")
    R["segundo_cd_1815"] = {"costo": s2.cost, "salidas": {k: float(v) for k, v in s2.depot_output.items()}}

    log("   bootstrap de residuos (incertidumbre de J por el ajuste MC)")
    rng = np.random.default_rng(99)
    B = 200
    fits_d = {z: fit(*dg[z], PolynomialBasis(deg, 6, 20)) for z in zones}
    fits_c = {rt: fit(*cg[rt], FourierBasis(K)) for rt in ("urbana", "periferica")}
    Js = []
    for _ in range(B):
        recs_d, recs_c = [], []
        newfits_d = {}
        for z in zones:
            t, y = dg[z]
            m = np.isfinite(y)
            t = t[m]
            yhat = fits_d[z].predict(t)
            ystar = yhat + rng.choice(fits_d[z].residuals, size=t.size, replace=True)
            newfits_d[z] = fit(t, ystar, PolynomialBasis(deg, 6, 20))
        newfits_c = {}
        for rt in ("urbana", "periferica"):
            t, y = cg[rt]
            m = np.isfinite(y)
            t = t[m]
            yhat = fits_c[rt].predict(t)
            newfits_c[rt] = fit(t, yhat + rng.choice(fits_c[rt].residuals, size=t.size, replace=True), FourierBasis(K))
        o = LogisticsOptimizer(net, DemandModel(newfits_d, 6, 20), CongestionModel(newfits_c))
        Js.append(o.daily(Scenario()).J)
    Js = np.array(Js)
    R["bootstrap"] = {"B": B, "media": float(Js.mean()), "sd": float(Js.std(ddof=1)),
                      "ic95": [float(np.percentile(Js, 2.5)), float(np.percentile(Js, 97.5))],
                      "verdad_dentro": bool(np.percentile(Js, 2.5) <= trueJ.J <= np.percentile(Js, 97.5))}
    return opt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-escalabilidad", action="store_true")
    args = ap.parse_args()
    t0 = time.perf_counter()
    deg, K = exp_least_squares()
    log(f"   grado elegido = {deg}, armónicos elegidos = {K}")
    opt = exp_results(deg, K)
    exp_iterative(opt)
    exp_integration(deg, K)
    if not args.sin_escalabilidad:
        exp_scalability()
    R["tiempo_total_s"] = time.perf_counter() - t0
    (ROOT / "docs" / "resultados.json").write_text(json.dumps(R, indent=2, ensure_ascii=False, default=float),
                                                    encoding="utf-8")
    log(f"Listo en {R['tiempo_total_s']:.1f} s")


if __name__ == "__main__":
    main()
