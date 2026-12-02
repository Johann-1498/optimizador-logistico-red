"""Ajuste lineal por mínimos cuadrados implementado desde cero.

Se resuelve min ||A θ − y||₂ con dos algoritmos:

* Ecuaciones normales (AᵀA) θ = Aᵀy resueltas por Cholesky. Es el método
  clásico pero eleva al cuadrado el número de condición: κ(AᵀA) = κ(A)².
* Factorización QR de Householder: R θ = Qᵀy. Trabaja con κ(A) y es el
  método recomendado cuando la base está mal escalada.

Las bases disponibles son polinomial (con o sin escalamiento a [-1, 1]) y de
Fourier (armónicos de periodo fijo). Los datos faltantes (NaN) se descartan,
por lo que el ajuste no necesita series completas.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .direct_solvers import (
    NotSPDError,
    SingularMatrixError,
    backward_substitution,
    cholesky_solve,
    forward_substitution,
)

METHOD_QR = "qr"
METHOD_NORMAL = "normal"
METHOD_LABELS = {
    METHOD_QR: "QR de Householder",
    METHOD_NORMAL: "Ecuaciones normales (Cholesky)",
}


@dataclass(frozen=True)
class PolynomialBasis:
    """Base polinomial 1, x, x², …, x^g.

    Si ``scaled`` es verdadero se usa x = (2t − t_min − t_max)/(t_max − t_min),
    que lleva el dominio a [-1, 1] y mejora drásticamente el condicionamiento.
    """

    degree: int
    t_min: float = 0.0
    t_max: float = 1.0
    scaled: bool = True

    def __post_init__(self):
        if int(self.degree) != self.degree or self.degree < 0:
            raise ValueError("El grado del polinomio debe ser un entero ≥ 0.")
        if self.scaled and not self.t_max > self.t_min:
            raise ValueError("Se requiere t_max > t_min para escalar la base.")

    @property
    def n_params(self) -> int:
        return self.degree + 1

    def evaluate(self, t) -> np.ndarray:
        """Matriz de diseño (N × g+1). Complejidad O(N g)."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        x = (2.0 * t - (self.t_min + self.t_max)) / (self.t_max - self.t_min) if self.scaled else t
        A = np.ones((t.size, self.degree + 1))
        for k in range(1, self.degree + 1):
            A[:, k] = A[:, k - 1] * x
        return A

    def describe(self) -> str:
        esc = "escalado a [-1,1]" if self.scaled else "sin escalar"
        return f"Polinomio de grado {self.degree} ({esc})"


@dataclass(frozen=True)
class FourierBasis:
    """Base de Fourier 1, cos(2πkt/P), sin(2πkt/P) para k = 1…K."""

    harmonics: int
    period: float = 24.0

    def __post_init__(self):
        if int(self.harmonics) != self.harmonics or self.harmonics < 0:
            raise ValueError("El número de armónicos debe ser un entero ≥ 0.")
        if not self.period > 0:
            raise ValueError("El periodo debe ser positivo.")

    @property
    def n_params(self) -> int:
        return 2 * self.harmonics + 1

    def evaluate(self, t) -> np.ndarray:
        """Matriz de diseño (N × 2K+1). Complejidad O(N K)."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        A = np.ones((t.size, 2 * self.harmonics + 1))
        for k in range(1, self.harmonics + 1):
            w = 2.0 * math.pi * k / self.period
            A[:, 2 * k - 1] = np.cos(w * t)
            A[:, 2 * k] = np.sin(w * t)
        return A

    def describe(self) -> str:
        return f"Fourier con {self.harmonics} armónico(s), periodo {self.period:g} h"


@dataclass
class FitResult:
    """Resultado de un ajuste por mínimos cuadrados."""

    coef: np.ndarray
    basis: object
    method: str
    n_obs: int
    n_missing: int
    rmse: float
    r2: float
    r2_adj: float
    aic: float
    bic: float
    cond_A: float
    sigma: float
    residuals: np.ndarray = field(repr=False)

    def predict(self, t) -> np.ndarray:
        """Evalúa el modelo ajustado. Complejidad O(N p)."""
        return self.basis.evaluate(t) @ self.coef

    def predict_scalar(self, t: float) -> float:
        return float(self.predict(np.array([t]))[0])

    @property
    def n_params(self) -> int:
        return int(self.coef.size)


def householder_qr(A) -> tuple[list, np.ndarray]:
    """Factorización QR de Householder (forma compacta).

    Parámetros
    ----------
    A : array (N, p) con N ≥ p.

    Retorna
    -------
    reflectores : lista de vectores v_k (Q = H_1 H_2 … H_p, H_k = I − 2 v_k v_kᵀ)
    R : array (p, p) triangular superior.

    Complejidad
    -----------
    O(2Np² − 2p³/3) operaciones.
    """
    R = np.array(A, dtype=float)
    N, p = R.shape
    if N < p:
        raise ValueError(f"Sistema subdeterminado: {N} observaciones para {p} parámetros.")
    reflectors = []
    for k in range(p):
        x = R[k:, k].copy()
        normx = math.sqrt(float(np.dot(x, x)))
        if normx == 0.0:
            reflectors.append(None)
            continue
        alpha = -math.copysign(normx, x[0])
        x[0] -= alpha
        vnorm = math.sqrt(float(np.dot(x, x)))
        if vnorm == 0.0:
            reflectors.append(None)
            continue
        v = x / vnorm
        R[k:, k:] -= 2.0 * np.outer(v, v @ R[k:, k:])
        reflectors.append(v)
    return reflectors, np.triu(R[:p, :])


def apply_qt(reflectors, y) -> np.ndarray:
    """Calcula Qᵀ y usando los reflectores de Householder. Complejidad O(Np)."""
    y = np.array(y, dtype=float)
    for k, v in enumerate(reflectors):
        if v is not None:
            y[k:] -= 2.0 * v * float(np.dot(v, y[k:]))
    return y


def solve_qr(A, y) -> tuple[np.ndarray, np.ndarray]:
    """Mínimos cuadrados por QR de Householder: R θ = (Qᵀy)[:p].

    Retorna (θ, R). Complejidad O(2Np² − 2p³/3).
    Lanza SingularMatrixError si las columnas de A son linealmente dependientes.
    """
    A = np.asarray(A, dtype=float)
    reflectors, R = householder_qr(A)
    p = A.shape[1]
    diag = np.abs(np.diag(R))
    if p and (diag.min() <= np.finfo(float).eps * max(A.shape) * diag.max()):
        raise SingularMatrixError("Columnas de la matriz de diseño linealmente dependientes (rango deficiente).")
    qty = apply_qt(reflectors, y)
    return backward_substitution(R, qty[:p]), R


def solve_normal_equations(A, y) -> np.ndarray:
    """Mínimos cuadrados por ecuaciones normales (AᵀA)θ = Aᵀy con Cholesky.

    Complejidad O(Np² + p³/3). Si AᵀA pierde la definición positiva por
    redondeo (κ(A)² ≳ 1/ε) se lanza NotSPDError.
    """
    A = np.asarray(A, dtype=float)
    AtA = A.T @ A
    Aty = A.T @ np.asarray(y, dtype=float)
    try:
        return cholesky_solve(AtA, Aty)
    except NotSPDError as exc:
        raise NotSPDError(
            "Las ecuaciones normales son numéricamente singulares (κ(AᵀA) demasiado grande); "
            "use QR o escale la base."
        ) from exc


def cond2_from_R(R, tol: float = 1e-12, max_iter: int = 3000) -> float:
    """Estima κ₂(A) = κ₂(R) con potencia (σ_max²) y potencia inversa (σ_min²) sobre RᵀR.

    Nunca forma AᵀA, por lo que es fiable hasta κ ≈ 1/ε.
    Complejidad O(p²) por iteración.
    """
    R = np.asarray(R, dtype=float)
    p = R.shape[0]
    if p == 0:
        return 1.0
    diag = np.abs(np.diag(R))
    if diag.min() == 0.0:
        return math.inf
    rng = np.random.default_rng(7)
    v = rng.standard_normal(p)
    v /= math.sqrt(float(np.dot(v, v)))
    lmax = 0.0
    for _ in range(max_iter):
        w = R.T @ (R @ v)
        lnew = float(np.dot(v, w))
        v = w / math.sqrt(float(np.dot(w, w)))
        if abs(lnew - lmax) <= tol * lnew:
            lmax = lnew
            break
        lmax = lnew
    v = rng.standard_normal(p)
    v /= math.sqrt(float(np.dot(v, v)))
    mu = 0.0
    for _ in range(max_iter):
        w = backward_substitution(R, forward_substitution(R.T, v))
        mnew = float(np.dot(v, w))
        nw = math.sqrt(float(np.dot(w, w)))
        if not math.isfinite(nw) or nw == 0.0:
            return math.inf
        v = w / nw
        if abs(mnew - mu) <= tol * mnew:
            mu = mnew
            break
        mu = mnew
    if mu <= 0:
        return math.inf
    return math.sqrt(lmax * mu)


def _clean(t, y) -> tuple[np.ndarray, np.ndarray, int]:
    t = np.asarray(t, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if t.shape != y.shape:
        raise ValueError("t e y deben tener la misma longitud.")
    mask = np.isfinite(t) & np.isfinite(y)
    return t[mask], y[mask], int((~mask).sum())


def fit(t, y, basis, method: str = METHOD_QR) -> FitResult:
    """Ajusta y ≈ Φ(t) θ por mínimos cuadrados.

    Parámetros
    ----------
    t, y : arreglos de igual longitud; los NaN en y se tratan como faltantes.
    basis : PolynomialBasis o FourierBasis.
    method : "qr" (Householder) o "normal" (ecuaciones normales con Cholesky).

    Retorna
    -------
    FitResult con coeficientes, RMSE, R², R² ajustado, AIC, BIC y κ₂(A).

    Complejidad
    -----------
    O(N p²) con N observaciones válidas y p parámetros.
    """
    if method not in METHOD_LABELS:
        raise ValueError(f"Método desconocido '{method}'. Use 'qr' o 'normal'.")
    t, y, n_missing = _clean(t, y)
    A = basis.evaluate(t)
    N, p = A.shape
    if N <= p:
        raise ValueError(f"Datos insuficientes: {N} observaciones válidas para {p} parámetros.")
    _, R = householder_qr(A)
    cond = cond2_from_R(R)
    if method == METHOD_QR:
        coef, _ = solve_qr(A, y)
    else:
        coef = solve_normal_equations(A, y)
    res = y - A @ coef
    rss = float(np.dot(res, res))
    tss = float(np.dot(y - y.mean(), y - y.mean()))
    r2 = 1.0 - rss / tss if tss > 0 else 1.0
    r2_adj = 1.0 - (1.0 - r2) * (N - 1) / (N - p) if N - p > 0 else r2
    rss_n = max(rss / N, 1e-300)
    return FitResult(
        coef=coef,
        basis=basis,
        method=method,
        n_obs=N,
        n_missing=n_missing,
        rmse=math.sqrt(rss / N),
        r2=r2,
        r2_adj=r2_adj,
        aic=N * math.log(rss_n) + 2 * p,
        bic=N * math.log(rss_n) + p * math.log(N),
        cond_A=cond,
        sigma=math.sqrt(rss / (N - p)),
        residuals=res,
    )


def cross_validate(t, y, basis, k: int = 5, method: str = METHOD_QR, seed: int = 0,
                   by_abscissa: bool = False) -> tuple[float, float]:
    """Validación cruzada; retorna (RMSE medio, desviación) sobre las particiones.

    Con ``by_abscissa`` se deja fuera, en cada partición, todas las
    observaciones de un mismo valor de t (p. ej. una hora completa). Así se
    mide la capacidad de predecir entre y fuera de los puntos observados y se
    detectan las oscilaciones de polinomios de grado alto, que una partición
    aleatoria no ve cuando las abscisas se repiten.

    Complejidad O(k N p²).
    """
    t, y, _ = _clean(t, y)
    if by_abscissa:
        levels = np.unique(t)
        if levels.size < 3:
            raise ValueError("Se necesitan al menos 3 abscisas distintas para la validación por abscisa.")
        folds = [np.flatnonzero(t == v) for v in levels]
    else:
        if k < 2 or k > t.size:
            raise ValueError("k debe estar entre 2 y el número de observaciones.")
        idx = np.random.default_rng(seed).permutation(t.size)
        folds = np.array_split(idx, k)
    errs = []
    for i, test in enumerate(folds):
        train = np.concatenate([folds[j] for j in range(len(folds)) if j != i])
        res = fit(t[train], y[train], basis, method)
        e = y[test] - res.predict(t[test])
        errs.append(math.sqrt(float(np.dot(e, e)) / e.size))
    return float(np.mean(errs)), float(np.std(errs))


def select_model(t, y, bases, k: int = 5, method: str = METHOD_QR, seed: int = 0,
                 by_abscissa: bool = False) -> tuple[int, list[dict]]:
    """Compara bases candidatas (ordenadas de simple a compleja) por validación cruzada, AIC y BIC.

    Retorna el índice de la base con menor RMSE de validación cruzada (regla
    de parsimonia: entre modelos a menos de 1% del mínimo se elige el más
    simple) y una tabla con las métricas de cada candidata.
    """
    rows = []
    for b in bases:
        cv_mean, cv_std = cross_validate(t, y, b, k=k, method=method, seed=seed, by_abscissa=by_abscissa)
        res = fit(t, y, b, method)
        rows.append({
            "base": b.describe(), "p": b.n_params, "cv_rmse": cv_mean, "cv_std": cv_std,
            "rmse": res.rmse, "r2": res.r2, "aic": res.aic, "bic": res.bic, "cond": res.cond_A,
        })
    best_cv = min(r["cv_rmse"] for r in rows)
    best = next(i for i, r in enumerate(rows) if r["cv_rmse"] <= 1.01 * best_cv)
    return best, rows
