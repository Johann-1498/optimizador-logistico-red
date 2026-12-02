"""Exportación de resultados a CSV."""

from __future__ import annotations

import csv
from pathlib import Path


def export_flows(path, network, solution) -> Path:
    """Flujos, resistencias y utilización por arco en un instante."""
    path = Path(path)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["hora", "arco", "origen", "destino", "tipo_via", "flujo_tph", "resistencia", "utilizacion",
                    "costo_S_h"])
        for k, a in enumerate(network.arcs):
            f = solution.flows[k]
            r = solution.resistances[k]
            w.writerow([f"{solution.t:.3f}", a.id, a.u, a.v, a.road_type, f"{f:.6f}", f"{r:.6f}",
                        f"{abs(f) / a.capacity:.4f}", f"{0.5 * r * f * f:.6f}"])
    return path


def export_potentials(path, network, solution) -> Path:
    """Costo marginal p_k (S/ por tonelada) por nodo en un instante."""
    path = Path(path)
    pot = dict(zip(solution.unknowns, solution.potentials))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["hora", "nodo", "nombre", "tipo", "costo_marginal_S_t", "demanda_tph"])
        dem = dict(zip(solution.unknowns, solution.demand))
        for n in network.nodes:
            w.writerow([f"{solution.t:.3f}", n.id, n.name, "deposito" if n.id in network.depots else "zona",
                        f"{pot.get(n.id, 0.0):.6f}", f"{dem.get(n.id, 0.0):.6f}"])
    return path


def export_daily(path, daily_result, network) -> Path:
    """Resumen diario: J, volumen, costo unitario, nodos de cuadratura y tonelaje por arco."""
    path = Path(path)
    r = daily_result
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["indicador", "valor"])
        w.writerow(["escenario", r.scenario.name])
        w.writerow(["costo_diario_S", f"{r.J:.6f}"])
        w.writerow(["volumen_t", f"{r.volume:.6f}"])
        w.writerow(["costo_unitario_S_t", f"{r.unit_cost:.6f}"])
        w.writerow(["metodo_cuadratura", r.quad.method])
        w.writerow(["evaluaciones", r.quad.n_evals])
        w.writerow(["iteraciones_internas", r.inner_iterations])
        w.writerow([])
        w.writerow(["hora", "costo_instantaneo_S_h", "iteraciones"])
        for t, c, it in sorted(r.evaluations):
            w.writerow([f"{t:.6f}", f"{c:.6f}", it])
        w.writerow([])
        w.writerow(["arco", "tonelaje_dia_t"])
        for aid, ton in r.arc_tonnage.items():
            w.writerow([aid, f"{ton:.6f}"])
    return path


def export_rows(path, rows: list) -> Path:
    """Escribe una lista de diccionarios (tablas de escenarios, ajustes, etc.)."""
    path = Path(path)
    if not rows:
        raise ValueError("No hay filas para exportar.")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for row in rows:
            w.writerow(row)
    return path
