"""Punto de entrada del Optimizador Logístico de Red.

Uso:
    python main.py                      # interfaz gráfica
    python main.py --cli                # resumen en consola con el caso de ejemplo
    python main.py --cli --datos CARPETA --solver cg --cuadratura simpson --n 28
    python main.py --generar-datos CARPETA [--semilla 2026]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "arequipa"


def run_cli(args) -> int:
    from src.dataio.loader import load_case
    from src.models import CongestionModel, DemandModel, LogisticsOptimizer, QuadConfig, Scenario, SolverConfig

    case = load_case(args.datos)
    t0, t1 = case.horizon
    dm = DemandModel.from_records(case.demand_records, args.grado, t0, t1, args.mc)
    cm = CongestionModel.from_records(case.congestion_records, args.armonicos, method=args.mc)
    opt = LogisticsOptimizer(case.network(), dm, cm, SolverConfig(method=args.solver),
                             QuadConfig(method=args.cuadratura, n=args.n, n_points=args.puntos))
    res = opt.daily(Scenario(t0=t0, t1=t1))
    print(f"Caso: {Path(args.datos).name} | zonas: {opt.base.n_unknowns} | arcos: {len(opt.base.arcs)}")
    print(f"Mínimos cuadrados ({args.mc}): demanda grado {args.grado}, congestión K = {args.armonicos}")
    print(f"Solver: {args.solver} | ω = {res.omega if res.omega else '—'} | iteraciones internas: {res.inner_iterations}")
    print(f"Cuadratura: {res.quad.method} | evaluaciones: {res.quad.n_evals}")
    print(f"Costo diario J = S/ {res.J:,.4f} | volumen = {res.volume:.3f} t | costo unitario = S/ {res.unit_cost:.4f}/t")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Optimizador Logístico de Red (MC + sistemas iterativos + integración)")
    p.add_argument("--cli", action="store_true", help="ejecutar en consola sin interfaz gráfica")
    p.add_argument("--datos", default=str(DEFAULT_DATA), help="carpeta con los CSV del caso")
    p.add_argument("--generar-datos", metavar="CARPETA", help="genera el caso sintético de Arequipa")
    p.add_argument("--semilla", type=int, default=2026)
    p.add_argument("--grado", type=int, default=8)
    p.add_argument("--armonicos", type=int, default=8)
    p.add_argument("--mc", default="qr", choices=["qr", "normal"])
    p.add_argument("--solver", default="sor", choices=["jacobi", "gauss-seidel", "sor", "cg"])
    p.add_argument("--cuadratura", default="gauss-legendre",
                   choices=["trapecio", "simpson", "simpson38", "romberg", "gauss-legendre"])
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--puntos", type=int, default=4)
    args = p.parse_args(argv)
    if args.generar_datos:
        from src.dataio.synthetic import write_case
        out = write_case(args.generar_datos, seed=args.semilla)
        print(f"Caso sintético escrito en {out}")
        return 0
    if args.cli:
        return run_cli(args)
    from src.ui.app import main as gui_main
    gui_main(args.datos)
    return 0


if __name__ == "__main__":
    sys.exit(main())
