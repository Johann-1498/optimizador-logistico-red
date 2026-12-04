"""Integración numérica (cuadratura) implementada desde cero.

Todas las reglas aceptan integrandos escalares o vectoriales: f(t) puede
devolver un arreglo y se integra componente a componente con los mismos
nodos. Esto permite obtener con una sola pasada el costo diario, el volumen
y el tonelaje acumulado por arco.

Reglas: trapecio compuesto, Simpson 1/3 y 3/8 compuestos, Romberg y
Gauss-Legendre compuesto (nodos calculados por Newton sobre P_n).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np


@dataclass
class QuadratureResult:
    """Resultado de una cuadratura."""

    value: object
    n_evals: int
    method: str
    error_estimate: float | None
    nodes: np.ndarray = field(repr=False)
    samples: np.ndarray = field(repr=False)
    table: list | None = field(default=None, repr=False)

    @property
    def scalar(self) -> float:
        v = np.atleast_1d(self.value)
        return float(v[0])


def _check_interval(a, b):
    if not (math.isfinite(a) and math.isfinite(b)):
        raise ValueError("Los límites de integración deben ser finitos.")
    if not b > a:
        raise ValueError("Se requiere b > a en el intervalo de integración.")


def _check_n(n, name="n"):
    if int(n) != n or n < 1:
        raise ValueError(f"{name} debe ser un entero ≥ 1.")


def _evaluate(f, ts) -> np.ndarray:
    vals = [np.asarray(f(float(t)), dtype=float) for t in ts]
    out = np.array(vals)
    if not np.all(np.isfinite(out)):
        raise ValueError("El integrando devolvió valores no finitos.")
    return out


def _primary(v) -> float:
    return float(np.atleast_1d(v)[0])


def trapezoid(f, a: float, b: float, n: int = 16) -> QuadratureResult:
    """Regla del trapecio compuesta con n subintervalos.

    Error: −(b−a) h² f''(ξ)/12 = O(h²). Si n es par se estima el error con
    extrapolación de Richardson (T_n − T_{n/2})/3 reutilizando los nodos.

    Complejidad: n + 1 evaluaciones del integrando.
    """
    _check_interval(a, b)
    _check_n(n)
    t = np.linspace(a, b, n + 1)
    y = _evaluate(f, t)
    h = (b - a) / n
    val = h * (0.5 * y[0] + y[1:-1].sum(axis=0) + 0.5 * y[-1])
    err = None
    if n % 2 == 0:
        val2 = 2 * h * (0.5 * y[0] + y[2:-1:2].sum(axis=0) + 0.5 * y[-1])
        err = abs(_primary(val) - _primary(val2)) / 3.0
    return QuadratureResult(val, n + 1, "Trapecio compuesto", err, t, y)


def simpson(f, a: float, b: float, n: int = 16) -> QuadratureResult:
    """Regla de Simpson 1/3 compuesta (n par).

    Error: −(b−a) h⁴ f⁽⁴⁾(ξ)/180 = O(h⁴); exacta para cúbicas.
    Si n es múltiplo de 4 se estima el error como (S_n − S_{n/2})/15.

    Complejidad: n + 1 evaluaciones.
    """
    _check_interval(a, b)
    _check_n(n)
    if n % 2 != 0:
        raise ValueError("Simpson 1/3 requiere un número par de subintervalos.")
    t = np.linspace(a, b, n + 1)
    y = _evaluate(f, t)
    h = (b - a) / n
    val = h / 3.0 * (y[0] + 4.0 * y[1:-1:2].sum(axis=0) + 2.0 * y[2:-1:2].sum(axis=0) + y[-1])
    err = None
    if n % 4 == 0:
        y2 = y[::2]
        h2 = 2 * h
        val2 = h2 / 3.0 * (y2[0] + 4.0 * y2[1:-1:2].sum(axis=0) + 2.0 * y2[2:-1:2].sum(axis=0) + y2[-1])
        err = abs(_primary(val) - _primary(val2)) / 15.0
    return QuadratureResult(val, n + 1, "Simpson 1/3 compuesto", err, t, y)


def simpson38(f, a: float, b: float, n: int = 18) -> QuadratureResult:
    """Regla de Simpson 3/8 compuesta (n múltiplo de 3). Error O(h⁴).

    Complejidad: n + 1 evaluaciones.
    """
    _check_interval(a, b)
    _check_n(n)
    if n % 3 != 0:
        raise ValueError("Simpson 3/8 requiere un número de subintervalos múltiplo de 3.")
    t = np.linspace(a, b, n + 1)
    y = _evaluate(f, t)
    h = (b - a) / n
    w = np.full(n + 1, 3.0)
    w[0] = w[-1] = 1.0
    w[3:-1:3] = 2.0
    val = 3.0 * h / 8.0 * np.tensordot(w, y, axes=(0, 0))
    return QuadratureResult(val, n + 1, "Simpson 3/8 compuesto", None, t, y)


def romberg(f, a: float, b: float, tol: float = 1e-10, max_levels: int = 12,
            min_levels: int = 3) -> QuadratureResult:
    """Integración de Romberg (trapecio + extrapolación de Richardson).

    R(k,0): trapecio con 2ᵏ subintervalos; R(k,j) = R(k,j−1) + [R(k,j−1) − R(k−1,j−1)]/(4ʲ − 1).
    Se detiene cuando |R(k,k) − R(k−1,k−1)| ≤ tol·max(1, |R(k,k)|).

    Complejidad: 2ᵏ + 1 evaluaciones en el nivel k (reutiliza las anteriores).
    """
    _check_interval(a, b)
    if not tol > 0:
        raise ValueError("La tolerancia de Romberg debe ser positiva.")
    nodes = [a, b]
    fa, fb = _evaluate(f, [a, b])
    samples = [fa, fb]
    h = b - a
    R = [[0.5 * h * (fa + fb)]]
    err = None
    for k in range(1, max_levels + 1):
        h *= 0.5
        new_t = a + h * np.arange(1, 2 ** k, 2)
        new_y = _evaluate(f, new_t)
        nodes.extend(new_t.tolist())
        samples.extend(list(new_y))
        row = [0.5 * R[k - 1][0] + h * new_y.sum(axis=0)]
        for j in range(1, k + 1):
            row.append(row[j - 1] + (row[j - 1] - R[k - 1][j - 1]) / (4 ** j - 1))
        R.append(row)
        err = abs(_primary(row[k]) - _primary(R[k - 1][k - 1]))
        if k >= min_levels and err <= tol * max(1.0, abs(_primary(row[k]))):
            break
    order = np.argsort(nodes)
    return QuadratureResult(R[-1][-1], len(nodes), "Romberg", err,
                            np.asarray(nodes)[order], np.asarray(samples)[order],
                            table=[[_primary(v) for v in r] for r in R])


@lru_cache(maxsize=64)
def gauss_legendre_nodes(n: int) -> tuple[tuple, tuple]:
    """Nodos y pesos de Gauss-Legendre en [-1, 1] con n puntos.

    Las raíces de P_n se obtienen por Newton (P_n evaluado con la recurrencia
    de Bonnet) partiendo de x₀ = cos(π(i − 1/4)/(n + 1/2)); w_i = 2/[(1 − x_i²) P_n'(x_i)²].
    La regla es exacta para polinomios de grado ≤ 2n − 1.

    Complejidad: O(n²) por iteración de Newton.
    """
    _check_n(n, "El número de puntos")
    xs = [0.0] * n
    ws = [0.0] * n
    m = (n + 1) // 2
    for i in range(1, m + 1):
        x = math.cos(math.pi * (i - 0.25) / (n + 0.5))
        for _ in range(100):
            p0, p1 = 1.0, x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            if n == 1:
                p1, p0 = x, 1.0
            dp = n * (x * p1 - p0) / (x * x - 1.0)
            dx = p1 / dp
            x -= dx
            if abs(dx) < 1e-16:
                break
        p0, p1 = 1.0, x
        for k in range(2, n + 1):
            p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
        dp = n * (x * p1 - p0) / (x * x - 1.0)
        w = 2.0 / ((1.0 - x * x) * dp * dp)
        xs[i - 1], xs[n - i] = -x, x
        ws[i - 1] = ws[n - i] = w
    if n % 2 == 1:
        xs[m - 1] = 0.0
    return tuple(xs), tuple(ws)


def _gl_nodes(a, b, n_points, n_panels):
    x, w = gauss_legendre_nodes(int(n_points))
    x = np.asarray(x)
    w = np.asarray(w)
    edges = np.linspace(a, b, n_panels + 1)
    h = (b - a) / n_panels
    ts = (0.5 * (edges[:-1, None] + edges[1:, None]) + 0.5 * h * x[None, :]).ravel()
    return ts, np.tile(0.5 * h * w, n_panels)


def gauss_legendre(f, a: float, b: float, n_points: int = 4, n_panels: int = 1,
                   estimate_error: bool = False) -> QuadratureResult:
    """Cuadratura de Gauss-Legendre compuesta.

    Divide [a, b] en ``n_panels`` subintervalos y aplica en cada uno la regla
    de ``n_points`` nodos (cambio de variable t = c + (h/2) x). Error del
    orden de h^{2n}·f^{(2n)} por panel: convergencia muy rápida para
    integrandos suaves.

    Con ``estimate_error`` se repite el cálculo con 2·n_panels, se devuelve
    ese valor (más exacto) y como error se informa |Q₂ₙ − Qₙ|, que es una cota
    práctica conservadora: en régimen asintótico el error real de Q₂ₙ es unas
    2^{2p} veces menor, pero en régimen preasintótico (pocos paneles) la
    corrección de Richardson |Q₂ₙ − Qₙ|/(2^{2p} − 1) puede subestimarlo
    cientos de veces. Las reglas de Gauss no son anidadas, así que esto
    cuesta 3·n_points·n_panels evaluaciones.

    Complejidad: n_points × n_panels evaluaciones (×3 con estimación).
    """
    _check_interval(a, b)
    _check_n(n_points, "El número de puntos")
    _check_n(n_panels, "El número de paneles")
    ts, ws = _gl_nodes(a, b, n_points, n_panels)
    y = _evaluate(f, ts)
    val = np.tensordot(ws, y, axes=(0, 0))
    label = f"Gauss-Legendre ({n_points} puntos × {n_panels} paneles)"
    if not estimate_error:
        return QuadratureResult(val, ts.size, label, None, ts, y)
    ts2, ws2 = _gl_nodes(a, b, n_points, 2 * n_panels)
    y2 = _evaluate(f, ts2)
    val2 = np.tensordot(ws2, y2, axes=(0, 0))
    err = abs(_primary(val2) - _primary(val))
    order = np.argsort(np.concatenate([ts, ts2]))
    return QuadratureResult(val2, ts.size + ts2.size,
                            f"Gauss-Legendre ({n_points} puntos × {2 * n_panels} paneles, con estimación)", err,
                            np.concatenate([ts, ts2])[order], np.concatenate([y, y2])[order])


QUAD_METHODS = {
    "trapecio": "Trapecio compuesto",
    "simpson": "Simpson 1/3 compuesto",
    "simpson38": "Simpson 3/8 compuesto",
    "romberg": "Romberg",
    "gauss-legendre": "Gauss-Legendre compuesto",
}


def integrate(f, a: float, b: float, method: str = "gauss-legendre", n: int = 8,
              n_points: int = 4, tol: float = 1e-10, estimate_error: bool = False) -> QuadratureResult:
    """Despachador común. ``n`` = subintervalos (Newton-Cotes) o paneles (Gauss)."""
    m = method.lower()
    if m == "trapecio":
        return trapezoid(f, a, b, n)
    if m == "simpson":
        return simpson(f, a, b, n)
    if m == "simpson38":
        return simpson38(f, a, b, n)
    if m == "romberg":
        return romberg(f, a, b, tol=tol)
    if m == "gauss-legendre":
        return gauss_legendre(f, a, b, n_points=n_points, n_panels=n, estimate_error=estimate_error)
    raise ValueError(f"Método de integración desconocido: '{method}'.")
