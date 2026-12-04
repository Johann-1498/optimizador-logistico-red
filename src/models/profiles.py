"""Perfiles horarios de demanda y de congestión obtenidos por mínimos cuadrados.

* Demanda: d_k(t) [t/h] por zona, polinomio en t escalado a [-1, 1].
* Congestión: g_τ(t) ≥ 1 (índice de tiempo de viaje) por tipo de vía,
  serie de Fourier de periodo 24 h.

Ambos modelos exponen la misma interfaz que los perfiles analíticos de la
"verdad" sintética, de modo que el optimizador puede correr con cualquiera.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..numerics.least_squares import METHOD_QR, FitResult, FourierBasis, PolynomialBasis, cross_validate, fit


def group_records(records, key_index: int) -> dict:
    """Agrupa registros (dia, hora, clave, valor) en {clave: (t, y)}."""
    groups = defaultdict(lambda: ([], []))
    for rec in records:
        t_list, y_list = groups[rec[key_index]]
        t_list.append(rec[1])
        y_list.append(rec[3])
    return {k: (np.asarray(v[0], float), np.asarray(v[1], float)) for k, v in groups.items()}


class DemandModel:
    """Tasa de demanda ajustada por zona: d_k(t) = max(0, φ(t)ᵀθ_k)."""

    def __init__(self, fits: dict, t_min: float, t_max: float):
        self.fits = dict(fits)
        self.t_min, self.t_max = float(t_min), float(t_max)
        self._zones = list(self.fits)
        bases = {f.basis for f in self.fits.values()}
        self._shared = bool(self._zones) and len(bases) == 1
        if self._shared:
            self._basis = self.fits[self._zones[0]].basis
            self._C = np.vstack([self.fits[z].coef for z in self._zones])
        self._pos = {z: i for i, z in enumerate(self._zones)}

    @classmethod
    def from_records(cls, records, degree: int, t_min: float = 6.0, t_max: float = 20.0,
                     method: str = METHOD_QR, zones=None) -> "DemandModel":
        """Ajusta un polinomio de grado ``degree`` por zona a los registros (dia, hora, zona, t).

        Complejidad: O(Z · N · p²) para Z zonas con N observaciones cada una.
        """
        basis = PolynomialBasis(int(degree), t_min, t_max, scaled=True)
        data = group_records(records, 2)
        zones = zones if zones is not None else sorted(data)
        fits = {}
        for z in zones:
            if z not in data:
                raise ValueError(f"No hay registros históricos de demanda para la zona '{z}'.")
            t, y = data[z]
            fits[z] = fit(t, y, basis, method)
        return cls(fits, t_min, t_max)

    def rate(self, zone: str, t: float) -> float:
        f = self.fits.get(zone)
        if f is None:
            return 0.0
        return max(0.0, f.predict_scalar(t))

    def rates(self, zones, t: float) -> np.ndarray:
        """Vector de tasas d_k(t) para las zonas pedidas (0 si no tienen modelo)."""
        if self._shared:
            vals = self._C @ self._basis.evaluate(np.array([t]))[0]
            vals = np.maximum(vals, 0.0)
            return np.array([vals[self._pos[z]] if z in self._pos else 0.0 for z in zones])
        return np.array([self.rate(z, t) for z in zones])

    def total(self, t: float) -> float:
        return float(self.rates(self._zones, t).sum())

    @property
    def zones(self) -> list:
        return list(self._zones)

    def summary(self) -> list:
        return [{"zona": z, "n": f.n_obs, "faltantes": f.n_missing, "rmse": f.rmse, "r2": f.r2,
                 "cond": f.cond_A, "coef": f.coef.tolist()} for z, f in self.fits.items()]


class CongestionModel:
    """Índice de congestión ajustado por tipo de vía: g_τ(t) = max(g_min, φ(t)ᵀθ_τ)."""

    G_MIN = 0.5

    def __init__(self, fits: dict):
        self.fits = dict(fits)

    @classmethod
    def from_records(cls, records, harmonics: int, period: float = 24.0,
                     method: str = METHOD_QR) -> "CongestionModel":
        """Ajusta una serie de Fourier con ``harmonics`` armónicos por tipo de vía."""
        basis = FourierBasis(int(harmonics), period)
        data = group_records(records, 2)
        if not data:
            raise ValueError("No hay registros de congestión.")
        return cls({k: fit(t, y, basis, method) for k, (t, y) in sorted(data.items())})

    def factor(self, road_type: str, t: float) -> float:
        f = self.fits.get(road_type)
        if f is None:
            return 1.0
        return max(self.G_MIN, f.predict_scalar(t))

    def factors(self, road_types, t: float) -> np.ndarray:
        cache = {rt: self.factor(rt, t) for rt in set(road_types)}
        return np.array([cache[rt] for rt in road_types])

    def summary(self) -> list:
        return [{"tipo_via": k, "n": f.n_obs, "faltantes": f.n_missing, "rmse": f.rmse, "r2": f.r2,
                 "cond": f.cond_A, "coef": f.coef.tolist()} for k, f in self.fits.items()]


class AnalyticDemand:
    """Demanda definida por funciones conocidas (verdad del caso sintético)."""

    def __init__(self, functions: dict):
        self.functions = dict(functions)

    def rate(self, zone: str, t: float) -> float:
        f = self.functions.get(zone)
        return max(0.0, float(f(t))) if f else 0.0

    def rates(self, zones, t: float) -> np.ndarray:
        return np.array([self.rate(z, t) for z in zones])

    def total(self, t: float) -> float:
        return float(sum(self.rate(z, t) for z in self.functions))

    @property
    def zones(self) -> list:
        return list(self.functions)


class AnalyticCongestion:
    """Congestión definida por funciones conocidas (verdad del caso sintético)."""

    def __init__(self, functions: dict):
        self.functions = dict(functions)

    def factor(self, road_type: str, t: float) -> float:
        f = self.functions.get(road_type)
        return float(f(t)) if f else 1.0

    def factors(self, road_types, t: float) -> np.ndarray:
        cache = {rt: self.factor(rt, t) for rt in set(road_types)}
        return np.array([cache[rt] for rt in road_types])


def select_demand_degree(records, degrees=range(1, 11), t_min: float = 6.0, t_max: float = 20.0,
                         method: str = METHOD_QR) -> tuple[int, list]:
    """Grado común para todas las zonas por validación cruzada dejando una franja fuera.

    Para cada grado promedia, sobre las zonas, el RMSE de validación dividido
    entre la tasa media de la zona. Elige el grado más simple a menos de 1 %
    del mínimo. Complejidad O(G · Z · F · N p²), F franjas por zona.
    """
    data = group_records(records, 2)
    rows = []
    for g in degrees:
        b = PolynomialBasis(int(g), t_min, t_max)
        errs = []
        for t, y in data.values():
            errs.append(cross_validate(t, y, b, method=method, by_abscissa=True)[0] / np.nanmean(y))
        rows.append({"grado": int(g), "cv": float(np.mean(errs))})
    best = min(r["cv"] for r in rows)
    return next(r["grado"] for r in rows if r["cv"] <= 1.01 * best), rows


def select_congestion_harmonics(records, harmonics=range(1, 13), period: float = 24.0, k: int = 5,
                                method: str = METHOD_QR) -> tuple[int, list]:
    """Número de armónicos común por validación cruzada de k particiones (promedio por tipo de vía)."""
    data = group_records(records, 2)
    rows = []
    for K in harmonics:
        b = FourierBasis(int(K), period)
        errs = [cross_validate(t, y, b, k=k, method=method)[0] for t, y in data.values()]
        rows.append({"K": int(K), "cv": float(np.mean(errs))})
    best = min(r["cv"] for r in rows)
    return next(r["K"] for r in rows if r["cv"] <= 1.01 * best), rows


def fitted_curve(fit_result: FitResult, t) -> np.ndarray:
    """Evalúa un ajuste en una malla (para gráficas)."""
    return fit_result.predict(np.asarray(t, float))
