"""Figura del mapa de la red y presupuesto de error del costo diario.

Uso: python experiments/figuras_extra.py   (después de run_experiments.py)
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.dataio.loader import load_case  # noqa: E402
from src.models import CongestionModel, DemandModel, LogisticsOptimizer, QuadConfig, Scenario, SolverConfig  # noqa: E402
from src.ui import plotting as P  # noqa: E402

case = load_case(ROOT / "data" / "arequipa")
net = case.network()
plt.rcParams.update(P.RC)
plt.rcParams.update({"font.size": 8, "legend.fontsize": 7})
fig, ax = plt.subplots(figsize=(4.6, 3.9), constrained_layout=True)
P.draw_network(ax, net)
for a in net.arcs:
    u, v = net.node_by_id[a.u], net.node_by_id[a.v]
    ax.annotate(a.id, ((u.x + v.x) / 2, (u.y + v.y) / 2), fontsize=5.2, color=P.INK2, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.85), zorder=4)
fig.savefig(ROOT / "docs" / "figuras" / "red_arequipa.pdf", bbox_inches="tight")
fig.savefig(ROOT / "docs" / "figuras" / "red_arequipa.png", dpi=200, bbox_inches="tight")

R = json.loads((ROOT / "docs" / "resultados.json").read_text(encoding="utf-8"))
dm = DemandModel.from_records(case.demand_records, R["mc_demanda_grado"], 6, 20)
cm = CongestionModel.from_records(case.congestion_records, R["mc_congestion_K"])
q = QuadConfig("gauss-legendre", 8, 4)
a = LogisticsOptimizer(net, dm, cm, SolverConfig("sor", tol=1e-10)).daily(Scenario(), q).J
b = LogisticsOptimizer(net, dm, cm, SolverConfig("cg", tol=1e-14)).daily(Scenario(), q).J
out = {"J_sor_1e10": a, "J_cg_1e14": b, "err_solver_rel": abs(a - b) / b,
       "err_cuadratura_rel": abs(b - R["J_ref"]) / R["J_ref"]}
(ROOT / "docs" / "presupuesto_error.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(out)
