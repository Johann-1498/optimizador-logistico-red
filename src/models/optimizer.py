"""Orquestador del pipeline: mínimos cuadrados → sistemas iterativos → integración.

1. Los perfiles d_k(t) y g_τ(t) vienen del ajuste por mínimos cuadrados.
2. En cada instante t se arma A(t) p = d(t) con r_e(t) = r⁰_e g_τ(e)(t) y se
   resuelve con un método iterativo (arranque en caliente entre instantes).
3. El costo diario J = ∫ Φ*(t) dt, el volumen V = ∫ Σ d_k(t) dt y el
   tonelaje por arco ∫ |f_e(t)| dt se obtienen con una sola cuadratura
   vectorial. Cada evaluación del integrando cuesta un sistema lineal, por
   eso conviene una regla con pocas evaluaciones (Gauss-Legendre).

Sobre esto se construyen los análisis de decisión: ubicación de un segundo
depósito, desplazamiento del turno de despacho y cierre de arcos.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace

import numpy as np

from ..numerics.integration import QUAD_METHODS, QuadratureResult, integrate
from ..numerics.iterative_solvers import METHODS, jacobi_spectral_radius, optimal_omega
from .network import Network


class SolverError(RuntimeError):
    """El método iterativo no alcanzó la tolerancia pedida."""


@dataclass
class SolverConfig:
    method: str = "sor"
    omega: float | None = None
    tol: float = 1e-10
    max_iter: int = 20000
    warm_start: bool = True

    def validate(self):
        if self.method not in METHODS:
            raise ValueError(f"Método iterativo inválido: {self.method}.")
        if not (self.tol > 0 and math.isfinite(self.tol)):
            raise ValueError("La tolerancia del solver debe ser positiva.")
        if self.tol >= 1:
            raise ValueError("La tolerancia del solver debe ser menor que 1.")
        if int(self.max_iter) != self.max_iter or self.max_iter < 1:
            raise ValueError("El máximo de iteraciones debe ser un entero ≥ 1.")
        if self.omega is not None and not 0 < self.omega < 2:
            raise ValueError("ω debe estar en el intervalo abierto (0, 2).")


@dataclass
class QuadConfig:
    method: str = "gauss-legendre"
    n: int = 8
    n_points: int = 4
    tol: float = 1e-9
    estimate_error: bool = False

    def validate(self):
        if self.method not in QUAD_METHODS:
            raise ValueError(f"Método de integración inválido: {self.method}.")
        if int(self.n) != self.n or self.n < 1:
            raise ValueError("El número de subintervalos/paneles debe ser un entero ≥ 1.")
        if self.method == "simpson" and self.n % 2:
            raise ValueError("Simpson 1/3 necesita un número par de subintervalos.")
        if self.method == "simpson38" and self.n % 3:
            raise ValueError("Simpson 3/8 necesita un número de subintervalos múltiplo de 3.")
        if self.method == "gauss-legendre" and not 1 <= self.n_points <= 20:
            raise ValueError("Gauss-Legendre admite entre 1 y 20 puntos por panel.")
        if self.method == "romberg" and not self.tol > 0:
            raise ValueError("La tolerancia de Romberg debe ser positiva.")


@dataclass(frozen=True)
class Scenario:
    name: str = "Base"
    t0: float = 6.0
    t1: float = 20.0
    shift: float = 0.0
    demand_factor: float = 1.0
    closed_arcs: tuple = ()
    extra_depots: tuple = ()

    def validate(self):
        if not self.t1 > self.t0:
            raise ValueError("La hora final del horizonte debe ser mayor que la inicial.")
        if not (0 <= self.t0 + self.shift and self.t1 + self.shift <= 30):
            raise ValueError("El horizonte desplazado debe quedar entre 0 h y 30 h.")
        if not (self.demand_factor >= 0 and math.isfinite(self.demand_factor)):
            raise ValueError("El factor de demanda debe ser un número no negativo.")

    @property
    def network_key(self) -> tuple:
        return (tuple(sorted(self.closed_arcs)), tuple(sorted(self.extra_depots)))


@dataclass
class DailyResult:
    scenario: Scenario
    J: float
    volume: float
    unit_cost: float
    arc_tonnage: dict
    quad: QuadratureResult
    n_solves: int
    inner_iterations: int
    elapsed: float
    omega: float | None
    solver_method: str
    evaluations: list = field(default_factory=list, repr=False)


class LogisticsOptimizer:
    """Optimizador logístico de red con perfiles horarios."""

    def __init__(self, network: Network, demand_model, congestion_model,
                 solver: SolverConfig | None = None, quad: QuadConfig | None = None):
        self.base = network
        self.demand = demand_model
        self.congestion = congestion_model
        self.solver = solver or SolverConfig()
        self.quad = quad or QuadConfig()
        self.solver.validate()
        self.quad.validate()
        self._nets = {(tuple(self.base.closed_arcs), tuple(self.base.extra_depots)): self.base}
        self._omegas = {}
        self.zone_ids = [n.id for n in self.base.nodes if n.kind == "zona"]

    def network(self, scenario: Scenario) -> Network:
        key = scenario.network_key
        if key not in self._nets:
            self._nets[key] = self.base.variant(closed_arcs=key[0], extra_depots=key[1])
        return self._nets[key]

    def resistances(self, net: Network, t: float) -> np.ndarray:
        """r_e(t) = r⁰_e · g_τ(e)(t) para los arcos activos."""
        return net.base_resistance * self.congestion.factors(net.road_type, t)

    def demand_vector(self, net: Network, t: float, scenario: Scenario) -> np.ndarray:
        """d_k(t − τ)·factor para las incógnitas de la red (zonas no convertidas en depósito)."""
        return self.demand.rates(net.unknowns, t - scenario.shift) * scenario.demand_factor

    def _omega_entry(self, scenario: Scenario) -> tuple:
        key = (scenario.network_key, scenario.shift, scenario.t0, scenario.t1)
        if key not in self._omegas:
            net = self.network(scenario)
            t_mid = 0.5 * (scenario.t0 + scenario.t1) + scenario.shift
            rho = jacobi_spectral_radius(net.assemble(self.resistances(net, t_mid)))
            self._omegas[key] = (rho, optimal_omega(rho))
        return self._omegas[key]

    def omega(self, scenario: Scenario) -> float | None:
        """ω de SOR: el fijado por el usuario o ω* de Young en la hora media del horizonte."""
        if self.solver.method != "sor":
            return None
        if self.solver.omega is not None:
            return self.solver.omega
        return self._omega_entry(scenario)[1]

    def rho_jacobi(self, scenario: Scenario) -> float:
        """Radio espectral de Jacobi en la hora media del horizonte (diagnóstico)."""
        return self._omega_entry(scenario)[0]

    def omega_at(self, t: float, scenario: Scenario = Scenario()) -> tuple:
        """(ρ_J, ω*) con la matriz del instante t (para el análisis de un solo instante)."""
        net = self.network(scenario)
        rho = jacobi_spectral_radius(net.assemble(self.resistances(net, t)))
        return rho, optimal_omega(rho)

    def solve_at(self, t: float, scenario: Scenario = Scenario(), x0=None, method: str | None = None,
                 omega: float | None = None):
        """Flujo óptimo en el instante t (hora real)."""
        net = self.network(scenario)
        m = method or self.solver.method
        w = omega if omega is not None else (self.omega(scenario) if m == "sor" else None)
        sol = net.solve(self.demand_vector(net, t, scenario), self.resistances(net, t), method=m,
                        omega=w, tol=self.solver.tol, max_iter=self.solver.max_iter, x0=x0, t=t)
        if not sol.solver.converged:
            raise SolverError(f"{sol.solver.method} no convergió en t = {t:.2f} h: {sol.solver.message}")
        return sol

    def daily(self, scenario: Scenario = Scenario(), quad: QuadConfig | None = None) -> DailyResult:
        """Costo diario, volumen y tonelaje por arco en el horizonte del escenario."""
        scenario.validate()
        q = quad or self.quad
        q.validate()
        net = self.network(scenario)
        w = self.omega(scenario)
        state = {"x0": None, "solves": 0, "iters": 0}
        evals = []
        zones = self.zone_ids

        def integrand(t):
            sol = self.solve_at(t, scenario, x0=state["x0"] if self.solver.warm_start else None, omega=w)
            state["x0"] = sol.potentials
            state["solves"] += 1
            state["iters"] += sol.solver.iterations
            vol = float(self.demand.rates(zones, t - scenario.shift).sum()) * scenario.demand_factor
            evals.append((t, sol.cost, sol.solver.iterations))
            return np.concatenate([[sol.cost, vol], np.abs(sol.flows)])

        t0 = time.perf_counter()
        res = integrate(integrand, scenario.t0 + scenario.shift, scenario.t1 + scenario.shift,
                        method=q.method, n=q.n, n_points=q.n_points, tol=q.tol, estimate_error=q.estimate_error)
        val = np.atleast_1d(res.value)
        tonnage = {a.id: 0.0 for a in self.base.all_arcs}
        for k, a in enumerate(net.arcs):
            tonnage[a.id] = float(val[2 + k])
        J, V = float(val[0]), float(val[1])
        return DailyResult(scenario, J, V, J / V if V > 0 else math.nan, tonnage, res, state["solves"],
                           state["iters"], time.perf_counter() - t0, w, self.solver.method, evals)

    def profile(self, scenario: Scenario = Scenario(), ts=None) -> dict:
        """Φ*(t), demanda total, iteraciones y flujos en una malla de tiempos (para gráficas)."""
        scenario.validate()
        if ts is None:
            ts = np.linspace(scenario.t0, scenario.t1, 57) + scenario.shift
        net = self.network(scenario)
        x0 = None
        out = {"t": np.asarray(ts, float), "cost": [], "demand": [], "iters": [], "flows": [], "pot": []}
        w = self.omega(scenario)
        for t in ts:
            sol = self.solve_at(float(t), scenario, x0=x0 if self.solver.warm_start else None, omega=w)
            x0 = sol.potentials
            out["cost"].append(sol.cost)
            out["demand"].append(float(sol.demand.sum()))
            out["iters"].append(sol.solver.iterations)
            out["flows"].append(sol.flows)
            out["pot"].append(sol.potentials)
        for k in ("cost", "demand", "iters"):
            out[k] = np.asarray(out[k])
        out["flows"] = np.vstack(out["flows"])
        out["pot"] = np.vstack(out["pot"])
        out["arcs"] = [a.id for a in net.arcs]
        return out

    def rank_depot_candidates(self, scenario: Scenario = Scenario(), candidates=None, progress=None) -> list:
        """Evalúa cada zona como segundo depósito; retorna la lista ordenada por costo diario."""
        base = self.daily(scenario)
        cands = candidates or [z for z in self.zone_ids if z not in scenario.extra_depots]
        rows = []
        for i, c in enumerate(cands):
            sc = replace(scenario, name=f"CD en {c}", extra_depots=tuple(scenario.extra_depots) + (c,))
            r = self.daily(sc)
            rows.append({"zona": c, "nombre": self.base.node_by_id[c].name, "J": r.J,
                         "ahorro": base.J - r.J, "ahorro_pct": 100.0 * (base.J - r.J) / base.J})
            if progress:
                progress(i + 1, len(cands))
        rows.sort(key=lambda d: d["J"])
        return rows

    def scan_shift(self, scenario: Scenario = Scenario(), shifts=None, progress=None) -> list:
        """Costo diario J(τ) al desplazar todo el turno τ horas."""
        shifts = np.arange(-3.0, 3.0001, 0.25) if shifts is None else shifts
        rows = []
        for i, s in enumerate(shifts):
            r = self.daily(replace(scenario, shift=float(s), name=f"τ = {s:+.2f} h"))
            rows.append({"shift": float(s), "J": r.J, "unit_cost": r.unit_cost})
            if progress:
                progress(i + 1, len(shifts))
        return rows
