"""Prueba de estabilidad de los métodos iterativos ante matrices mal condicionadas.

Multiplica por 10^s (s = 0, 1, 2, 3) las resistencias de los tres arcos de
salida del CD en la red de Arequipa (18:15 h): la red queda casi "flotante"
(débilmente unida al depósito), λ_min(A) → 0 y κ₂(A) crece unas 10^s veces. Para cada método registra iteraciones, residuo relativo, error
relativo frente a Gauss con pivoteo y la cota error ≤ κ·residuo.
Salida: docs/qa_estabilidad.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.dataio.loader import load_case  # noqa: E402
from src.models import CongestionModel, DemandModel, LogisticsOptimizer, Scenario  # noqa: E402
from src.numerics import conjugate_gradient, gauss_seidel, gauss_solve, jacobi, jacobi_spectral_radius  # noqa: E402
from src.numerics import optimal_omega, sor  # noqa: E402
from src.numerics.direct_solvers import spd_extreme_eigenvalues  # noqa: E402

case = load_case(ROOT / "data" / "arequipa")
net = case.network()
opt = LogisticsOptimizer(net, DemandModel.from_records(case.demand_records, 8, 6, 20),
                         CongestionModel.from_records(case.congestion_records, 9))
t = 18.25
r0 = opt.resistances(net, t)
b = opt.demand_vector(net, t, Scenario())
rows = []
access = np.array([a.id in ("E01", "E02", "E03") for a in net.arcs])
for s in (0, 1, 2, 3):
    r = r0 * np.where(access, 10.0 ** s, 1.0)
    A = net.assemble(r)
    D = A.to_dense()
    x_ref = gauss_solve(D, b)
    lmin, lmax = spd_extreme_eigenvalues(D)
    kappa = lmax / lmin
    rho = jacobi_spectral_radius(A)
    w = optimal_omega(rho)
    row = {"s": s, "kappa": kappa, "rho_J": rho, "omega": w, "metodos": {}}
    for name, fn in (("Jacobi", lambda: jacobi(A, b, tol=1e-10, max_iter=1000000)),
                     ("Gauss-Seidel", lambda: gauss_seidel(A, b, tol=1e-10, max_iter=1000000)),
                     ("SOR", lambda: sor(A, b, omega=w, tol=1e-10, max_iter=1000000)),
                     ("Gradiente conjugado", lambda: conjugate_gradient(A, b, tol=1e-10, max_iter=1000000))):
        res = fn()
        err = float(np.linalg.norm(res.x - x_ref) / np.linalg.norm(x_ref))
        row["metodos"][name] = {"iter": res.iterations, "ok": res.converged, "residuo": res.final_residual,
                                "error": err, "cota": kappa * res.final_residual}
    rows.append(row)
    print(f"s={s} κ={kappa:.2e} ρJ={rho:.6f} " + " | ".join(
        f"{k}: {v['iter']} it, err {v['error']:.1e} ≤ {v['cota']:.1e}" for k, v in row["metodos"].items()))
(ROOT / "docs" / "qa_estabilidad.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
