import math

import numpy as np
import pytest

from src.numerics.direct_solvers import NotSPDError, cholesky, gauss_solve
from src.numerics.least_squares import (
    FourierBasis,
    PolynomialBasis,
    cross_validate,
    fit,
    select_model,
)


def test_cholesky_reconstruye_matriz_spd():
    rng = np.random.default_rng(0)
    M = rng.standard_normal((8, 8))
    A = M @ M.T + 8 * np.eye(8)
    L = cholesky(A)
    assert np.allclose(L @ L.T, A, atol=1e-12)
    assert np.allclose(np.triu(L, 1), 0.0)


def test_cholesky_rechaza_matriz_no_spd():
    with pytest.raises(NotSPDError):
        cholesky(np.array([[1.0, 2.0], [2.0, 1.0]]))
    with pytest.raises(NotSPDError):
        cholesky(np.array([[1.0, 2.0], [0.0, 1.0]]))


@pytest.mark.parametrize("method", ["qr", "normal"])
def test_recupera_polinomio_exacto(method):
    t = np.linspace(6, 20, 50)
    y = 2.0 - 0.5 * t + 0.03 * t ** 2
    res = fit(t, y, PolynomialBasis(2, scaled=False), method)
    assert np.allclose(res.coef, [2.0, -0.5, 0.03], atol=1e-8)
    assert res.r2 == pytest.approx(1.0, abs=1e-12)
    assert res.rmse < 1e-10


def test_coincide_con_lstsq_de_numpy():
    rng = np.random.default_rng(3)
    t = rng.uniform(6, 20, 300)
    y = np.sin(t / 2) + 0.1 * rng.standard_normal(300)
    basis = PolynomialBasis(5, 6, 20)
    ref = np.linalg.lstsq(basis.evaluate(t), y, rcond=None)[0]
    for method in ("qr", "normal"):
        assert np.allclose(fit(t, y, basis, method).coef, ref, atol=1e-9)


def test_fourier_en_periodo_completo_tiene_condicion_raiz_de_dos():
    t = np.arange(0, 24, 0.25)
    res = fit(t, np.cos(2 * math.pi * t / 24), FourierBasis(4), "qr")
    assert res.cond_A == pytest.approx(math.sqrt(2), rel=1e-6)
    assert res.coef[1] == pytest.approx(1.0, abs=1e-12)


def test_base_sin_escalar_degrada_ecuaciones_normales_pero_no_qr():
    rng = np.random.default_rng(1)
    t = np.repeat(np.arange(6.25, 20, 0.5), 20)
    y = np.sin(t / 3) + 0.01 * rng.standard_normal(t.size)
    tt = np.linspace(6, 20, 301)
    ref = fit(t, y, PolynomialBasis(8, 6, 20, True), "qr").predict(tt)
    raw = PolynomialBasis(8, scaled=False)
    qr = fit(t, y, raw, "qr")
    normal = fit(t, y, raw, "normal")
    assert qr.cond_A > 1e13
    assert fit(t, y, PolynomialBasis(8, 6, 20, True), "qr").cond_A < 1e3
    assert np.max(np.abs(qr.predict(tt) - ref)) < 1e-9
    assert np.max(np.abs(normal.predict(tt) - ref)) > 1e-7
    with pytest.raises(NotSPDError):
        fit(t, y, PolynomialBasis(9, scaled=False), "normal")


def test_datos_faltantes_se_descartan():
    t = np.linspace(0, 1, 40)
    y = 1 + 2 * t
    y[::4] = np.nan
    res = fit(t, y, PolynomialBasis(1, 0, 1), "qr")
    assert res.n_missing == 10
    assert res.n_obs == 30
    assert np.allclose(res.predict([0.0, 1.0]), [1.0, 3.0])


def test_datos_insuficientes():
    with pytest.raises(ValueError):
        fit([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], PolynomialBasis(3, 0, 4), "qr")


def test_columnas_dependientes_detectadas():
    t = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        fit(t, t, PolynomialBasis(1, scaled=False), "qr")


def test_seleccion_de_modelo_por_abscisa_elige_grado_correcto():
    rng = np.random.default_rng(5)
    t = np.repeat(np.linspace(6, 20, 15), 10)
    y = 1 + 0.2 * (t - 13) ** 2 + 0.3 * rng.standard_normal(t.size)
    best, rows = select_model(t, y, [PolynomialBasis(g, 6, 20) for g in range(1, 7)], by_abscissa=True)
    assert best == 1
    assert len(rows) == 6


def test_validacion_cruzada_valida_k():
    with pytest.raises(ValueError):
        cross_validate([1, 2, 3], [1, 2, 3], PolynomialBasis(1, 0, 4), k=1)


def test_parametros_de_base_invalidos():
    with pytest.raises(ValueError):
        PolynomialBasis(-1)
    with pytest.raises(ValueError):
        PolynomialBasis(2, 5, 5)
    with pytest.raises(ValueError):
        FourierBasis(2, period=0)


def test_eliminacion_gaussiana_detecta_singular():
    with pytest.raises(ValueError):
        gauss_solve(np.array([[1.0, 2.0], [2.0, 4.0]]), np.array([1.0, 2.0]))
