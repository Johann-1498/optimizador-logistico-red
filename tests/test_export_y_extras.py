"""Pruebas agregadas en la v1.0: exportación, estimación de error de Gauss y selección de modelo."""

import csv
import math

import numpy as np
import pytest

from src.dataio.export import export_daily, export_flows, export_potentials, export_rows
from src.models import QuadConfig, Scenario
from src.models.profiles import select_congestion_harmonics, select_demand_degree
from src.numerics.direct_solvers import spd_extreme_eigenvalues
from src.numerics.integration import gauss_legendre


def read(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.reader(fh))


def test_exportacion_de_flujos_y_potenciales(optimizer, tmp_path):
    sol = optimizer.solve_at(18.25)
    net = optimizer.base
    rows = read(export_flows(tmp_path / "f.csv", net, sol))
    assert len(rows) == 1 + len(net.arcs)
    assert sum(float(r[8]) for r in rows[1:]) == pytest.approx(sol.cost, rel=1e-6)
    rows = read(export_potentials(tmp_path / "p.csv", net, sol))
    assert len(rows) == 1 + len(net.nodes)
    assert float([r for r in rows if r[1] == "CD"][0][4]) == 0.0


def test_exportacion_del_resultado_diario(optimizer, tmp_path):
    res = optimizer.daily(Scenario())
    rows = read(export_daily(tmp_path / "d.csv", res, optimizer.base))
    assert float(rows[2][1]) == pytest.approx(res.J, rel=1e-9)
    assert sum(1 for r in rows if r and r[0].startswith("E")) == 28


def test_exportar_tabla_vacia_falla(tmp_path):
    with pytest.raises(ValueError):
        export_rows(tmp_path / "x.csv", [])


def test_estimacion_de_error_de_gauss_legendre():
    plain = gauss_legendre(math.exp, 0, 1, 2, 2)
    est = gauss_legendre(math.exp, 0, 1, 2, 2, estimate_error=True)
    assert est.n_evals == 3 * plain.n_evals
    assert est.scalar == pytest.approx(gauss_legendre(math.exp, 0, 1, 2, 4).scalar, abs=1e-15)
    true_err = abs(est.scalar - (math.e - 1))
    assert true_err < est.error_estimate < 1000 * true_err


def test_estimacion_de_error_en_el_pipeline(optimizer):
    ref = optimizer.daily(Scenario(), QuadConfig("gauss-legendre", 32, 6)).J
    res = optimizer.daily(Scenario(), QuadConfig("gauss-legendre", 4, 4, estimate_error=True))
    assert res.quad.error_estimate is not None
    assert abs(res.J - ref) <= res.quad.error_estimate


def test_autovalores_extremos_spd():
    rng = np.random.default_rng(8)
    M = rng.standard_normal((12, 12))
    A = M @ M.T + 0.5 * np.eye(12)
    lmin, lmax = spd_extreme_eigenvalues(A)
    eig = np.linalg.eigvalsh(A)
    assert lmin == pytest.approx(eig[0], rel=1e-8)
    assert lmax == pytest.approx(eig[-1], rel=1e-8)


def test_seleccion_automatica_de_modelos(case):
    g, rows = select_demand_degree(case.demand_records, range(6, 10))
    assert g == 8 and len(rows) == 4
    k, rows = select_congestion_harmonics(case.congestion_records, range(7, 11))
    assert k == 9 and len(rows) == 4
