import math

import numpy as np
import pytest

from src.numerics.integration import (
    gauss_legendre,
    gauss_legendre_nodes,
    integrate,
    romberg,
    simpson,
    simpson38,
    trapezoid,
)

EXACT = math.e - 1.0


def order(rule, n):
    e1 = abs(rule(math.exp, 0.0, 1.0, n).scalar - EXACT)
    e2 = abs(rule(math.exp, 0.0, 1.0, 2 * n).scalar - EXACT)
    return math.log2(e1 / e2)


def test_trapecio_orden_dos():
    assert order(trapezoid, 16) == pytest.approx(2.0, abs=0.01)


def test_simpson_orden_cuatro():
    assert order(simpson, 16) == pytest.approx(4.0, abs=0.02)


def test_simpson_exacto_para_cubicas():
    def f(t):
        return 3 * t ** 3 - t + 2

    exact = 3 / 4 * 16 - 2 + 4
    assert simpson(f, 0, 2, 2).scalar == pytest.approx(exact, abs=1e-13)
    assert simpson38(f, 0, 2, 3).scalar == pytest.approx(exact, abs=1e-13)


def test_simpson_rechaza_n_impar():
    with pytest.raises(ValueError):
        simpson(math.exp, 0, 1, 7)
    with pytest.raises(ValueError):
        simpson38(math.exp, 0, 1, 8)


def test_nodos_gauss_legendre_tabulados():
    x, w = gauss_legendre_nodes(2)
    assert x == pytest.approx((-1 / math.sqrt(3), 1 / math.sqrt(3)), abs=1e-15)
    assert w == pytest.approx((1.0, 1.0), abs=1e-15)
    x, w = gauss_legendre_nodes(3)
    assert x == pytest.approx((-math.sqrt(0.6), 0.0, math.sqrt(0.6)), abs=1e-15)
    assert w == pytest.approx((5 / 9, 8 / 9, 5 / 9), abs=1e-15)
    for n in range(1, 21):
        assert sum(gauss_legendre_nodes(n)[1]) == pytest.approx(2.0, abs=1e-13)


@pytest.mark.parametrize("n", range(1, 11))
def test_gauss_legendre_exacto_hasta_grado_2n_menos_1(n):
    deg = 2 * n - 1
    exact = (1 - (-1) ** (deg + 1)) / (deg + 1)
    assert gauss_legendre(lambda t: t ** deg + 1, -1, 1, n).scalar == pytest.approx(exact + 2, abs=1e-12)
    exact_even = 2 / (2 * n + 1)
    assert abs(gauss_legendre(lambda t: t ** (2 * n), -1, 1, n).scalar - exact_even) > 1e-6


def test_romberg_converge_a_precision_de_maquina():
    res = romberg(math.exp, 0, 1, tol=1e-13)
    assert abs(res.scalar - EXACT) < 1e-13
    assert res.table[1][1] == pytest.approx(simpson(math.exp, 0, 1, 2).scalar, abs=1e-15)


def test_integrando_vectorial():
    res = gauss_legendre(lambda t: np.array([1.0, t, t * t]), 0, 3, 3, 2)
    assert np.allclose(res.value, [3.0, 4.5, 9.0], atol=1e-13)


def test_estimacion_de_error_de_richardson():
    res = trapezoid(math.exp, 0, 1, 16)
    true_err = abs(res.scalar - EXACT)
    assert 0.5 * true_err < res.error_estimate < 2.0 * true_err


@pytest.mark.parametrize("a,b", [(1.0, 1.0), (2.0, 1.0), (0.0, math.inf)])
def test_intervalo_invalido(a, b):
    with pytest.raises(ValueError):
        trapezoid(math.exp, a, b, 4)


def test_integrando_no_finito():
    with pytest.raises(ValueError):
        simpson(lambda t: math.nan, 0, 1, 4)


def test_despachador():
    assert integrate(math.exp, 0, 1, "gauss-legendre", n=2, n_points=5).scalar == pytest.approx(EXACT, abs=1e-12)
    with pytest.raises(ValueError):
        integrate(math.exp, 0, 1, "monte-carlo")
