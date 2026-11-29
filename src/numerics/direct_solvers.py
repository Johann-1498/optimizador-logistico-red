"""Solucionadores directos auxiliares implementados desde cero.

Cholesky resuelve las ecuaciones normales del ajuste por mínimos cuadrados y
la eliminación gaussiana con pivoteo parcial da la solución de referencia con
la que se verifican los métodos iterativos. NumPy se usa solo como contenedor
de arreglos y para operaciones elementales (sumas, productos punto).
"""

from __future__ import annotations

import math

import numpy as np


class SingularMatrixError(ValueError):
    """La matriz es singular o numéricamente singular."""


class NotSPDError(ValueError):
    """La matriz no es simétrica definida positiva."""


def _as_square(A) -> np.ndarray:
    A = np.array(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"Se esperaba una matriz cuadrada, se recibió forma {A.shape}.")
    if not np.all(np.isfinite(A)):
        raise ValueError("La matriz contiene valores no finitos (NaN o infinito).")
    return A


def cholesky(A) -> np.ndarray:
    """Factorización de Cholesky A = L Lᵀ.

    Parámetros
    ----------
    A : array (n, n)
        Matriz simétrica definida positiva.

    Retorna
    -------
    L : array (n, n)
        Factor triangular inferior con diagonal positiva.

    Complejidad
    -----------
    O(n³/3) operaciones de punto flotante y O(n²) de memoria.

    Lanza
    -----
    NotSPDError si A no es simétrica o si aparece un pivote no positivo.
    """
    A = _as_square(A)
    n = A.shape[0]
    scale = max(1.0, float(np.max(np.abs(A)))) if n else 1.0
    if not np.allclose(A, A.T, rtol=1e-10, atol=1e-12 * scale):
        raise NotSPDError("La matriz no es simétrica.")
    L = np.zeros_like(A)
    for j in range(n):
        s = A[j, j] - float(np.dot(L[j, :j], L[j, :j]))
        if s <= 0.0 or not math.isfinite(s):
            raise NotSPDError(f"Pivote no positivo en la columna {j}: la matriz no es definida positiva.")
        L[j, j] = math.sqrt(s)
        if j + 1 < n:
            L[j + 1:, j] = (A[j + 1:, j] - L[j + 1:, :j] @ L[j, :j]) / L[j, j]
    return L


def forward_substitution(L, b) -> np.ndarray:
    """Resuelve L y = b con L triangular inferior.

    Complejidad: O(n²).
    """
    L = np.asarray(L, dtype=float)
    b = np.asarray(b, dtype=float)
    n = L.shape[0]
    y = np.zeros(n)
    for i in range(n):
        if L[i, i] == 0.0:
            raise SingularMatrixError(f"Elemento diagonal nulo en la fila {i}.")
        y[i] = (b[i] - float(np.dot(L[i, :i], y[:i]))) / L[i, i]
    return y


def backward_substitution(U, b) -> np.ndarray:
    """Resuelve U x = b con U triangular superior.

    Complejidad: O(n²).
    """
    U = np.asarray(U, dtype=float)
    b = np.asarray(b, dtype=float)
    n = U.shape[0]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        if U[i, i] == 0.0:
            raise SingularMatrixError(f"Elemento diagonal nulo en la fila {i}.")
        x[i] = (b[i] - float(np.dot(U[i, i + 1:], x[i + 1:]))) / U[i, i]
    return x


def cholesky_solve(A, b) -> np.ndarray:
    """Resuelve A x = b con A SPD mediante Cholesky y dos sustituciones.

    Complejidad: O(n³/3 + 2n²).
    """
    L = cholesky(A)
    return backward_substitution(L.T, forward_substitution(L, b))


def gauss_solve(A, b) -> np.ndarray:
    """Eliminación gaussiana con pivoteo parcial (solución de referencia).

    Parámetros
    ----------
    A : array (n, n)
    b : array (n,)

    Retorna
    -------
    x : array (n,) solución de A x = b.

    Complejidad
    -----------
    O(2n³/3) operaciones; O(n²) memoria (matriz densa).

    Lanza
    -----
    SingularMatrixError si algún pivote es despreciable frente a la escala de A.
    """
    A = _as_square(A).copy()
    b = np.array(b, dtype=float).copy()
    n = A.shape[0]
    if b.shape != (n,):
        raise ValueError("Dimensiones incompatibles entre A y b.")
    tol = np.finfo(float).eps * n * max(1.0, float(np.max(np.abs(A)))) if n else 0.0
    for k in range(n - 1):
        p = k + int(np.argmax(np.abs(A[k:, k])))
        if abs(A[p, k]) <= tol:
            raise SingularMatrixError(f"Pivote despreciable en la columna {k}: matriz singular.")
        if p != k:
            A[[k, p]] = A[[p, k]]
            b[[k, p]] = b[[p, k]]
        m = A[k + 1:, k] / A[k, k]
        A[k + 1:, k:] -= np.outer(m, A[k, k:])
        b[k + 1:] -= m * b[k]
    if n and abs(A[n - 1, n - 1]) <= tol:
        raise SingularMatrixError("Pivote despreciable en la última fila: matriz singular.")
    return backward_substitution(A, b)


def spd_extreme_eigenvalues(M, tol: float = 1e-12, max_iter: int = 5000) -> tuple[float, float]:
    """Autovalores extremos de una matriz SPD por potencia y potencia inversa.

    Usa iteración de la potencia para λ_max y potencia inversa (con Cholesky)
    para λ_min, ambas con cociente de Rayleigh.

    Complejidad: O(n³/3) de la factorización más O(n²) por iteración.
    """
    M = _as_square(M)
    n = M.shape[0]
    rng = np.random.default_rng(12345)
    v = rng.standard_normal(n)
    v /= math.sqrt(float(np.dot(v, v)))
    lam_max = 0.0
    for _ in range(max_iter):
        w = M @ v
        lam_new = float(np.dot(v, w))
        nw = math.sqrt(float(np.dot(w, w)))
        if nw == 0.0:
            break
        v = w / nw
        if abs(lam_new - lam_max) <= tol * abs(lam_new):
            lam_max = lam_new
            break
        lam_max = lam_new
    L = cholesky(M)
    v = rng.standard_normal(n)
    v /= math.sqrt(float(np.dot(v, v)))
    mu = 0.0
    for _ in range(max_iter):
        w = backward_substitution(L.T, forward_substitution(L, v))
        mu_new = float(np.dot(v, w))
        nw = math.sqrt(float(np.dot(w, w)))
        v = w / nw
        if abs(mu_new - mu) <= tol * abs(mu_new):
            mu = mu_new
            break
        mu = mu_new
    lam_min = 1.0 / mu if mu > 0 else 0.0
    return lam_min, lam_max
