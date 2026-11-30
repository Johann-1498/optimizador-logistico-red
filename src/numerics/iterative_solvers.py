"""Métodos iterativos para sistemas lineales dispersos A x = b.

Incluye Jacobi, Gauss-Seidel, SOR y gradiente conjugado (CG) sobre una matriz
dispersa en formato CSR propio, además de la estimación del radio espectral
de Jacobi y del parámetro óptimo de SOR (fórmula de Young).

Criterio de parada común: residuo relativo ||b − A x||₂ / ||b||₂ ≤ tol.
Si el residuo crece por encima de ``divergence_factor`` veces el inicial o
deja de ser finito, se detiene y se informa divergencia.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np


class SparseMatrix:
    """Matriz cuadrada dispersa en formato CSR (Compressed Sparse Row).

    Atributos: ``n`` (orden), ``indptr`` (n+1), ``indices`` y ``data`` (nnz).
    El producto matriz-vector cuesta O(nnz).
    """

    def __init__(self, n: int, indptr, indices, data):
        self.n = int(n)
        self.indptr = np.asarray(indptr, dtype=np.int64)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.data = np.asarray(data, dtype=float)
        if self.indptr.size != self.n + 1:
            raise ValueError("indptr debe tener n+1 elementos.")
        self._rows = np.repeat(np.arange(self.n), np.diff(self.indptr))
        self._diag = None
        self._offdiag = None

    @classmethod
    def from_triplets(cls, n: int, rows, cols, vals) -> "SparseMatrix":
        """Construye la matriz desde tripletas (i, j, a_ij); suma duplicados. O(nnz log nnz)."""
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        vals = np.asarray(vals, dtype=float)
        if rows.size and (rows.min() < 0 or rows.max() >= n or cols.min() < 0 or cols.max() >= n):
            raise ValueError("Índices fuera de rango al construir la matriz dispersa.")
        key = rows * n + cols
        order = np.argsort(key, kind="stable")
        key, vals = key[order], vals[order]
        uniq, start = np.unique(key, return_index=True)
        summed = np.add.reduceat(vals, start) if vals.size else vals
        r, c = uniq // n, uniq % n
        indptr = np.zeros(n + 1, dtype=np.int64)
        np.add.at(indptr, r + 1, 1)
        return cls(n, np.cumsum(indptr), c, summed)

    @classmethod
    def from_dense(cls, A) -> "SparseMatrix":
        A = np.asarray(A, dtype=float)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("Se requiere una matriz cuadrada.")
        r, c = np.nonzero(A)
        return cls.from_triplets(A.shape[0], r, c, A[r, c])

    @property
    def nnz(self) -> int:
        return int(self.data.size)

    def to_dense(self) -> np.ndarray:
        A = np.zeros((self.n, self.n))
        A[self._rows, self.indices] = self.data
        return A

    def diagonal(self) -> np.ndarray:
        if self._diag is None:
            d = np.zeros(self.n)
            mask = self._rows == self.indices
            d[self._rows[mask]] = self.data[mask]
            self._diag = d
        return self._diag

    def matvec(self, x) -> np.ndarray:
        """Producto A x en O(nnz)."""
        x = np.asarray(x, dtype=float)
        return np.bincount(self._rows, weights=self.data * x[self.indices], minlength=self.n)

    __matmul__ = matvec

    def offdiag_lists(self):
        """Listas Python de la parte fuera de la diagonal (acelera los barridos secuenciales)."""
        if self._offdiag is None:
            mask = self._rows != self.indices
            rows = self._rows[mask]
            ptr = np.zeros(self.n + 1, dtype=np.int64)
            np.add.at(ptr, rows + 1, 1)
            self._offdiag = (np.cumsum(ptr).tolist(), self.indices[mask].tolist(), self.data[mask].tolist())
        return self._offdiag

    def is_symmetric(self, tol: float = 1e-12) -> bool:
        T = SparseMatrix.from_triplets(self.n, self.indices, self._rows, self.data)
        if T.nnz != self.nnz:
            return False
        return bool(np.array_equal(T.indptr, self.indptr) and np.array_equal(T.indices, self.indices)
                    and np.allclose(T.data, self.data, atol=tol * max(1.0, np.abs(self.data).max())))

    def diagonal_dominance(self) -> str:
        """Clasifica la dominancia diagonal por filas: 'estricta', 'debil' o 'ninguna'."""
        d = np.abs(self.diagonal())
        off = np.bincount(self._rows, weights=np.abs(self.data), minlength=self.n) - d
        if np.all(d > off):
            return "estricta"
        if np.all(d >= off - 1e-14 * np.maximum(d, 1.0)) and np.any(d > off):
            return "debil"
        return "ninguna"


@dataclass
class IterativeResult:
    """Resultado de un método iterativo."""

    x: np.ndarray
    iterations: int
    converged: bool
    residuals: list = field(repr=False)
    method: str = ""
    omega: float | None = None
    elapsed: float = 0.0
    message: str = ""

    @property
    def final_residual(self) -> float:
        return self.residuals[-1] if self.residuals else math.nan


def _norm(v) -> float:
    return math.sqrt(float(np.dot(v, v)))


def _prepare(A, b, x0, tol, max_iter):
    if not isinstance(A, SparseMatrix):
        A = SparseMatrix.from_dense(A)
    b = np.asarray(b, dtype=float)
    if b.shape != (A.n,):
        raise ValueError(f"El vector b tiene dimensión {b.shape}, se esperaba ({A.n},).")
    if not np.all(np.isfinite(b)):
        raise ValueError("El vector b contiene valores no finitos.")
    if not (isinstance(tol, (int, float)) and tol > 0 and math.isfinite(tol)):
        raise ValueError("La tolerancia debe ser un número positivo.")
    if int(max_iter) != max_iter or max_iter < 1:
        raise ValueError("El número máximo de iteraciones debe ser un entero ≥ 1.")
    d = A.diagonal()
    if np.any(d == 0.0):
        raise ValueError("La matriz tiene ceros en la diagonal: el método no está definido.")
    x = np.zeros(A.n) if x0 is None else np.array(x0, dtype=float)
    if x.shape != (A.n,):
        raise ValueError("x0 tiene dimensión incorrecta.")
    return A, b, x, d


def jacobi(A, b, x0=None, tol: float = 1e-10, max_iter: int = 20000,
           divergence_factor: float = 1e8) -> IterativeResult:
    """Método de Jacobi: x⁽ᵏ⁺¹⁾ = x⁽ᵏ⁾ + D⁻¹(b − A x⁽ᵏ⁾).

    Parámetros
    ----------
    A : SparseMatrix o arreglo denso (n, n) con diagonal no nula.
    b : arreglo (n,).
    x0 : aproximación inicial (por defecto ceros); permite arranque en caliente.
    tol : tolerancia del residuo relativo.
    max_iter : máximo de iteraciones.

    Retorna
    -------
    IterativeResult con la solución, iteraciones, historial de residuos y estado.

    Complejidad
    -----------
    O(nnz) por iteración (vectorizado); converge si ρ(I − D⁻¹A) < 1, en
    particular si A es diagonalmente dominante irreducible.
    """
    A, b, x, d = _prepare(A, b, x0, tol, max_iter)
    t0 = time.perf_counter()
    nb = _norm(b)
    if nb == 0.0:
        return IterativeResult(np.zeros(A.n), 0, True, [0.0], "Jacobi", None, 0.0, "b = 0: solución nula.")
    r = b - A.matvec(x)
    hist = [_norm(r) / nb]
    k = 0
    msg = "Máximo de iteraciones alcanzado sin converger."
    converged = hist[0] <= tol
    while not converged and k < max_iter:
        x = x + r / d
        r = b - A.matvec(x)
        k += 1
        rel = _norm(r) / nb
        hist.append(rel)
        if not math.isfinite(rel) or rel > divergence_factor * max(hist[0], 1e-300):
            msg = "El método diverge (radio espectral ≥ 1)."
            break
        converged = rel <= tol
    if converged:
        msg = f"Convergió en {k} iteraciones."
    return IterativeResult(x, k, converged, hist, "Jacobi", None, time.perf_counter() - t0, msg)


def sor(A, b, omega: float = 1.0, x0=None, tol: float = 1e-10, max_iter: int = 20000,
        divergence_factor: float = 1e8, name: str | None = None) -> IterativeResult:
    """Sobrerrelajación sucesiva (SOR); con ω = 1 es Gauss-Seidel.

    x_i ← (1 − ω) x_i + ω (b_i − Σ_{j≠i} a_ij x_j) / a_ii, usando los valores
    ya actualizados en el mismo barrido.

    Parámetros
    ----------
    A, b, x0, tol, max_iter : como en :func:`jacobi`.
    omega : factor de relajación, 0 < ω < 2 (condición necesaria de Kahan).

    Retorna
    -------
    IterativeResult.

    Complejidad
    -----------
    O(nnz) por barrido (secuencial). Para A simétrica definida positiva
    converge para todo ω ∈ (0, 2) (teorema de Ostrowski-Reich).
    """
    if not (isinstance(omega, (int, float)) and 0.0 < omega < 2.0):
        raise ValueError("El factor de relajación ω debe cumplir 0 < ω < 2.")
    A, b, x, d = _prepare(A, b, x0, tol, max_iter)
    label = name or ("Gauss-Seidel" if omega == 1.0 else "SOR")
    t0 = time.perf_counter()
    nb = _norm(b)
    if nb == 0.0:
        return IterativeResult(np.zeros(A.n), 0, True, [0.0], label, omega, 0.0, "b = 0: solución nula.")
    ptr, cols, vals = A.offdiag_lists()
    bl = b.tolist()
    dl = d.tolist()
    xl = x.tolist()
    n = A.n
    hist = [_norm(b - A.matvec(x)) / nb]
    k = 0
    msg = "Máximo de iteraciones alcanzado sin converger."
    converged = hist[0] <= tol
    w1 = 1.0 - omega
    while not converged and k < max_iter:
        for i in range(n):
            s = bl[i]
            for q in range(ptr[i], ptr[i + 1]):
                s -= vals[q] * xl[cols[q]]
            xl[i] = w1 * xl[i] + omega * s / dl[i]
        k += 1
        xa = np.fromiter(xl, dtype=float, count=n)
        rel = _norm(b - A.matvec(xa)) / nb
        hist.append(rel)
        if not math.isfinite(rel) or rel > divergence_factor * max(hist[0], 1e-300):
            msg = "El método diverge."
            break
        converged = rel <= tol
    if converged:
        msg = f"Convergió en {k} iteraciones."
    return IterativeResult(np.fromiter(xl, dtype=float, count=n), k, converged, hist, label, omega,
                           time.perf_counter() - t0, msg)


def gauss_seidel(A, b, x0=None, tol: float = 1e-10, max_iter: int = 20000, **kw) -> IterativeResult:
    """Gauss-Seidel = SOR con ω = 1. Complejidad O(nnz) por barrido."""
    return sor(A, b, omega=1.0, x0=x0, tol=tol, max_iter=max_iter, name="Gauss-Seidel", **kw)


def conjugate_gradient(A, b, x0=None, tol: float = 1e-10, max_iter: int = 20000) -> IterativeResult:
    """Gradiente conjugado (Hestenes-Stiefel) para A simétrica definida positiva.

    Complejidad: O(nnz) por iteración; en aritmética exacta termina en ≤ n
    iteraciones y el error decrece como ((√κ − 1)/(√κ + 1))ᵏ.
    Lanza ValueError si detecta una dirección con pᵀAp ≤ 0 (A no es SPD).
    """
    A, b, x, _ = _prepare(A, b, x0, tol, max_iter)
    t0 = time.perf_counter()
    nb = _norm(b)
    if nb == 0.0:
        return IterativeResult(np.zeros(A.n), 0, True, [0.0], "Gradiente conjugado", None, 0.0, "b = 0.")
    r = b - A.matvec(x)
    p = r.copy()
    rs = float(np.dot(r, r))
    hist = [math.sqrt(rs) / nb]
    k = 0
    converged = hist[0] <= tol
    while not converged and k < max_iter:
        Ap = A.matvec(p)
        pAp = float(np.dot(p, Ap))
        if pAp <= 0.0:
            raise ValueError("Gradiente conjugado: pᵀAp ≤ 0, la matriz no es definida positiva.")
        alpha = rs / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = float(np.dot(r, r))
        k += 1
        if math.sqrt(rs_new) / nb <= tol:
            r = b - A.matvec(x)
            rs_new = float(np.dot(r, r))
            hist.append(math.sqrt(rs_new) / nb)
            if hist[-1] <= tol:
                converged = True
                break
            p = r.copy()
            rs = rs_new
            continue
        hist.append(math.sqrt(rs_new) / nb)
        p = r + (rs_new / rs) * p
        rs = rs_new
    msg = f"Convergió en {k} iteraciones." if converged else "Máximo de iteraciones alcanzado sin converger."
    return IterativeResult(x, k, converged, hist, "Gradiente conjugado", None, time.perf_counter() - t0, msg)


def jacobi_spectral_radius(A, tol: float = 1e-12, max_iter: int = 20000) -> float:
    """Estima ρ(M_J), M_J = I − D⁻¹A, para A simétrica con diagonal positiva.

    Trabaja con la matriz simétrica semejante S = I − D^{-1/2} A D^{-1/2} y
    aplica potencia sobre S² con cociente de Rayleigh (evita la oscilación
    de signo cuando ±ρ son autovalores, como en grafos bipartitos).

    Complejidad: O(nnz) por iteración.
    """
    if not isinstance(A, SparseMatrix):
        A = SparseMatrix.from_dense(A)
    d = A.diagonal()
    if np.any(d <= 0):
        raise ValueError("Se requiere diagonal positiva para estimar el radio espectral.")
    s = 1.0 / np.sqrt(d)

    def S(v):
        return v - s * A.matvec(s * v)

    rng = np.random.default_rng(2026)
    v = rng.random(A.n) + 0.5
    v /= _norm(v)
    lam = 0.0
    for _ in range(max_iter):
        w = S(S(v))
        lam_new = float(np.dot(v, w))
        nw = _norm(w)
        if nw == 0.0:
            return 0.0
        v = w / nw
        if abs(lam_new - lam) <= tol * max(lam_new, 1e-300):
            lam = lam_new
            break
        lam = lam_new
    return math.sqrt(max(lam, 0.0))


def optimal_omega(rho_jacobi: float) -> float:
    """ω óptimo de Young: ω* = 2 / (1 + √(1 − ρ_J²)).

    Exacto para matrices consistentemente ordenadas (p. ej. rejillas); para
    grafos generales es una aproximación que se verifica empíricamente.
    """
    if not 0.0 <= rho_jacobi < 1.0:
        raise ValueError("Se requiere 0 ≤ ρ_J < 1 para que SOR converja.")
    return 2.0 / (1.0 + math.sqrt(1.0 - rho_jacobi ** 2))


def asymptotic_rate(residuals, window: int = 10) -> float:
    """Tasa de convergencia observada: media geométrica de r_{k+1}/r_k en las últimas iteraciones."""
    r = [v for v in residuals if v > 0]
    if len(r) < 3:
        return math.nan
    tail = r[-(window + 1):]
    return (tail[-1] / tail[0]) ** (1.0 / (len(tail) - 1))


METHODS = {
    "jacobi": "Jacobi",
    "gauss-seidel": "Gauss-Seidel",
    "sor": "SOR",
    "cg": "Gradiente conjugado",
}


def solve(A, b, method: str = "sor", omega: float | None = None, **kw) -> IterativeResult:
    """Despachador común para los cuatro métodos iterativos."""
    m = method.lower()
    if m == "jacobi":
        return jacobi(A, b, **kw)
    if m in ("gauss-seidel", "gs"):
        return gauss_seidel(A, b, **kw)
    if m == "sor":
        if omega is None:
            raise ValueError("SOR requiere ω.")
        return sor(A, b, omega=omega, **kw)
    if m == "cg":
        return conjugate_gradient(A, b, **kw)
    raise ValueError(f"Método iterativo desconocido: '{method}'.")
