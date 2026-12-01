"""Pruebas de integración de extremo a extremo (MC → sistemas iterativos → integración)."""

import json
from dataclasses import replace

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from src.dataio.loader import load_case
from src.dataio.synthetic import truth_models, write_case
from src.models import (
    CongestionModel, DemandModel, LogisticsOptimizer, NetworkError, QuadConfig, Scenario, SolverConfig,
)


@pytest.fixture(scope="module")
def case20(tmp_path_factory):
    folder = write_case(tmp_path_factory.mktemp("faltantes20"), seed=7,
                        missing_demand=0.20, missing_congestion=0.20)
    return folder, load_case(folder)


def test_flujo_completo_con_20_por_ciento_de_vacios(case20):
    folder, case = case20
    dm_frac, cg_frac = case.missing_fraction()
    assert 0.18 < dm_frac < 0.22 and 0.18 < cg_frac < 0.22
    dm = DemandModel.from_records(case.demand_records, 8, 6, 20)
    cm = CongestionModel.from_records(case.congestion_records, 8)
    opt = LogisticsOptimizer(case.network(), dm, cm)
    res = opt.daily(Scenario())
    dt, ct = truth_models(json.loads((folder / "verdad.json").read_text()))
    ref = LogisticsOptimizer(case.network(), dt, ct).daily(Scenario(), QuadConfig("gauss-legendre", 16, 6))
    assert abs(res.J / ref.J - 1) < 0.03
    assert abs(res.volume / ref.volume - 1) < 0.01
    prof = opt.profile(Scenario())
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.plot(prof["t"], prof["cost"])
    fig.savefig(folder / "perfil.png")
    plt.close(fig)
    assert (folder / "perfil.png").stat().st_size > 1000


def test_reglas_de_cuadratura_coinciden(optimizer):
    ref = optimizer.daily(Scenario(), QuadConfig("gauss-legendre", 16, 6)).J
    for q in (QuadConfig("gauss-legendre", 4, 4), QuadConfig("simpson", 56), QuadConfig("romberg", tol=1e-9)):
        assert optimizer.daily(Scenario(), q).J == pytest.approx(ref, rel=1e-5)
    trap = optimizer.daily(Scenario(), QuadConfig("trapecio", 56)).J
    assert abs(trap / ref - 1) < 1e-3


@pytest.mark.parametrize("method", ["jacobi", "gauss-seidel", "sor", "cg"])
def test_todos_los_solvers_dan_el_mismo_costo(case, models, method):
    opt = LogisticsOptimizer(case.network(), *models, solver=SolverConfig(method=method, tol=1e-11))
    ref = LogisticsOptimizer(case.network(), *models, solver=SolverConfig(method="cg", tol=1e-13))
    q = QuadConfig("gauss-legendre", 2, 4)
    assert opt.daily(Scenario(), q).J == pytest.approx(ref.daily(Scenario(), q).J, rel=1e-8)


def test_escenarios_de_decision(optimizer):
    base = optimizer.daily(Scenario())
    assert optimizer.daily(Scenario(demand_factor=1.2)).J == pytest.approx(1.44 * base.J, rel=1e-8)
    assert optimizer.daily(Scenario(closed_arcs=("E17",))).J > base.J
    assert optimizer.daily(Scenario(extra_depots=("JLB",))).J < base.J
    ranking = optimizer.rank_depot_candidates(Scenario(), candidates=["CER", "UCH", "JLB"])
    assert ranking[0]["J"] <= ranking[-1]["J"]
    scan = optimizer.scan_shift(Scenario(), shifts=[-1.0, 0.0, 1.0])
    assert [r["shift"] for r in scan] == [-1.0, 0.0, 1.0]
    assert scan[1]["J"] == pytest.approx(base.J, rel=1e-9)


def test_escenario_que_desconecta_la_red(optimizer):
    with pytest.raises(NetworkError):
        optimizer.daily(Scenario(closed_arcs=("E09", "E10")))


@pytest.mark.parametrize("kwargs", [dict(t0=10, t1=8), dict(shift=-7.0), dict(demand_factor=-1.0)])
def test_escenario_invalido(optimizer, kwargs):
    with pytest.raises(ValueError):
        optimizer.daily(Scenario(**kwargs))


@pytest.mark.parametrize("cfg", [dict(method="sor", omega=2.0), dict(tol=0.0), dict(tol=1.5), dict(max_iter=0),
                                 dict(method="newton")])
def test_configuracion_de_solver_invalida(cfg):
    with pytest.raises(ValueError):
        SolverConfig(**cfg).validate()


@pytest.mark.parametrize("cfg", [dict(method="simpson", n=7), dict(method="simpson38", n=8), dict(n=0),
                                 dict(method="gauss-legendre", n_points=0), dict(method="spline")])
def test_configuracion_de_cuadratura_invalida(cfg):
    with pytest.raises(ValueError):
        QuadConfig(**cfg).validate()


def test_arranque_en_caliente_reduce_iteraciones(case, models):
    q = QuadConfig("gauss-legendre", 8, 4)
    warm = LogisticsOptimizer(case.network(), *models, solver=SolverConfig(warm_start=True)).daily(Scenario(), q)
    cold = LogisticsOptimizer(case.network(), *models, solver=SolverConfig(warm_start=False)).daily(Scenario(), q)
    assert warm.inner_iterations < cold.inner_iterations
    assert warm.J == pytest.approx(cold.J, rel=1e-8)


def test_solver_que_no_converge_informa(case, models):
    from src.models import SolverError
    opt = LogisticsOptimizer(case.network(), *models, solver=SolverConfig(method="jacobi", max_iter=5))
    with pytest.raises(SolverError, match="no convergió"):
        opt.daily(Scenario())


def test_tonelaje_por_arco_es_coherente(optimizer):
    res = optimizer.daily(Scenario())
    salida_cd = sum(res.arc_tonnage[a] for a in ("E01", "E02", "E03"))
    assert salida_cd == pytest.approx(res.volume, rel=1e-6)
    assert np.isfinite(res.unit_cost) and res.unit_cost > 0
