import math

import numpy as np
import pytest

from src.dataio.synthetic import grid_network
from src.numerics.direct_solvers import gauss_solve
from src.numerics.iterative_solvers import (
    SparseMatrix,
    asymptotic_rate,
    conjugate_gradient,
    gauss_seidel,
    jacobi,
    jacobi_spectral_radius,
    optimal_omega,
    sor,
)


def random_spd_dd(n=40, density=0.15, seed=0):
    rng = np.random.default_rng(seed)
    M = rng.random((n, n)) * (rng.random((n, n)) < density)
    M = M + M.T
    np.fill_diagonal(M, 0.0)
    A = -M
    np.fill_diagonal(A, M.sum(axis=1) + 0.5)
    return A, rng.random(n)


def grid_matrix(m):
    net = grid_network(m)
    return net.assemble(net.base_resistance)


def test_matvec_disperso_coincide_con_denso():
    A, b = random_spd_dd()
    S = SparseMatrix.from_dense(A)
    assert np.allclose(S.matvec(b), A @ b)
    assert np.allclose(S.to_dense(), A)
    assert S.is_symmetric()


def test_tripletas_suman_duplicados():
    S = SparseMatrix.from_triplets(2, [0, 0, 1, 0], [0, 0, 1, 1], [1.0, 2.0, 5.0, -1.0])
    assert np.allclose(S.to_dense(), [[3.0, -1.0], [0.0, 5.0]])


@pytest.mark.parametrize("solver", ["jacobi", "gs", "sor", "cg"])
def test_metodos_coinciden_con_gauss(solver):
    A, b = random_spd_dd()
    x_ref = gauss_solve(A, b)
    S = SparseMatrix.from_dense(A)
    if solver == "jacobi":
        res = jacobi(S, b, tol=1e-12)
    elif solver == "gs":
        res = gauss_seidel(S, b, tol=1e-12)
    elif solver == "sor":
        res = sor(S, b, omega=optimal_omega(jacobi_spectral_radius(S)), tol=1e-12)
    else:
        res = conjugate_gradient(S, b, tol=1e-12)
    assert res.converged
    assert np.linalg.norm(A @ res.x - b) / np.linalg.norm(b) <= 1e-12
    assert np.max(np.abs(res.x - x_ref)) < 1e-9


def test_sor_con_omega_uno_es_gauss_seidel():
    A, b = random_spd_dd(seed=2)
    r1 = sor(A, b, omega=1.0, tol=1e-10)
    r2 = gauss_seidel(A, b, tol=1e-10)
    assert r1.iterations == r2.iterations
    assert np.array_equal(r1.x, r2.x)


@pytest.mark.parametrize("omega", [0.0, 2.0, -0.5, 2.5])
def test_omega_fuera_de_rango(omega):
    A, b = random_spd_dd()
    with pytest.raises(ValueError):
        sor(A, b, omega=omega)


@pytest.mark.parametrize("tol", [0.0, -1e-6, float("nan")])
def test_tolerancia_invalida(tol):
    A, b = random_spd_dd()
    with pytest.raises(ValueError):
        jacobi(A, b, tol=tol)


def test_diagonal_nula():
    with pytest.raises(ValueError):
        jacobi(np.array([[0.0, 1.0], [1.0, 2.0]]), np.array([1.0, 1.0]))


def test_divergencia_detectada():
    A = np.array([[1.0, 3.0], [3.0, 1.0]])
    res = jacobi(A, np.array([1.0, 2.0]), max_iter=500)
    assert not res.converged
    assert "diverge" in res.message


def test_lado_derecho_nulo():
    A, _ = random_spd_dd()
    res = sor(A, np.zeros(A.shape[0]), omega=1.2)
    assert res.converged and np.all(res.x == 0)


def test_radio_espectral_de_rejilla_es_analitico():
    m = 12
    rho = jacobi_spectral_radius(grid_matrix(m))
    assert rho == pytest.approx(math.cos(math.pi / (m + 1)), abs=1e-9)


def test_tasa_gauss_seidel_es_rho_al_cuadrado_en_rejilla():
    m = 10
    S = grid_matrix(m)
    b = np.ones(S.n)
    rho = math.cos(math.pi / (m + 1))
    res = gauss_seidel(S, b, tol=1e-13)
    assert asymptotic_rate(res.residuals, 30) == pytest.approx(rho ** 2, abs=2e-3)


def test_omega_de_young_es_casi_optimo_en_rejilla():
    m = 12
    S = grid_matrix(m)
    b = np.ones(S.n)
    w_star = optimal_omega(jacobi_spectral_radius(S))
    grid = np.arange(1.0, 1.96, 0.01)
    iters = [sor(S, b, omega=w, tol=1e-10).iterations for w in grid]
    assert abs(grid[int(np.argmin(iters))] - w_star) < 0.05
    assert sor(S, b, omega=w_star, tol=1e-10).iterations < 0.25 * gauss_seidel(S, b, tol=1e-10).iterations


def test_gradiente_conjugado_termina_en_n_pasos():
    A, b = random_spd_dd(n=16, seed=4)
    res = conjugate_gradient(A, b, tol=1e-12)
    assert res.converged and res.iterations <= 16 + 2


def test_gradiente_conjugado_rechaza_no_spd():
    A = np.array([[1.0, 2.0], [2.0, -3.0]])
    with pytest.raises(ValueError):
        conjugate_gradient(A, np.array([1.0, 1.0]))


def test_optimal_omega_valida_rango():
    with pytest.raises(ValueError):
        optimal_omega(1.0)
    assert optimal_omega(0.0) == pytest.approx(1.0)
