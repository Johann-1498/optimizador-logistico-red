"""Modelo de red logística y problema de flujo de costo cuadrático mínimo.

Para un instante t, con demandas d_k ≥ 0 en las zonas y resistencias de arco
r_e > 0, el flujo óptimo resuelve

    min  Φ(f) = Σ_e (r_e / 2) f_e²
    s.a. Σ_{e entra a k} f_e − Σ_{e sale de k} f_e = d_k   para toda zona k.

Las condiciones de optimalidad (KKT) dan f_e = (p_v − p_u)/r_e para el arco
e = (u, v), con p = 0 en los depósitos, y la conservación se convierte en el
sistema lineal A p = d con A la laplaciana reducida ponderada por las
conductancias c_e = 1/r_e. A es simétrica definida positiva y M-matriz si cada
componente conexa contiene un depósito, por lo que Jacobi, Gauss-Seidel, SOR
(0 < ω < 2) y gradiente conjugado convergen. El multiplicador p_k es el costo
marginal (S/ por tonelada) de atender una tonelada adicional en la zona k y
el costo óptimo cumple Φ* = ½ pᵀd (dualidad).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from ..numerics.iterative_solvers import (
    IterativeResult,
    SparseMatrix,
    jacobi_spectral_radius,
    optimal_omega,
    solve,
)

DEPOT = "deposito"
ZONE = "zona"
NODE_KINDS = (DEPOT, ZONE)
ROAD_TYPES = ("urbana", "periferica")


class NetworkError(ValueError):
    """Error de estructura de la red (datos inconsistentes o nodos aislados)."""


@dataclass(frozen=True)
class Node:
    id: str
    name: str
    x: float
    y: float
    kind: str
    weight: float = 0.0


@dataclass(frozen=True)
class Arc:
    id: str
    u: str
    v: str
    length: float
    capacity: float
    road_type: str


@dataclass
class FlowSolution:
    """Solución del flujo óptimo en un instante."""

    t: float
    unknowns: list
    potentials: np.ndarray
    demand: np.ndarray
    flows: np.ndarray
    resistances: np.ndarray
    cost: float
    dual_cost: float
    depot_output: dict
    solver: IterativeResult

    @property
    def duality_gap(self) -> float:
        """Brecha relativa |Φ − ½pᵀd| / Φ (≈ tolerancia del solver)."""
        return abs(self.cost - self.dual_cost) / max(abs(self.cost), 1e-300)


class Network:
    """Red con nodos (depósitos y zonas) y arcos no dirigidos con sentido de referencia u→v.

    Parámetros
    ----------
    nodes, arcs : listas de Node y Arc.
    kappa : costo por tonelada-km a capacidad [S/(t·km)]; r⁰_e = κ L_e / Q_e.
    closed_arcs : identificadores de arcos cerrados (escenario).
    extra_depots : zonas que pasan a operar como depósito (escenario).
    """

    def __init__(self, nodes, arcs, kappa: float = 8.0, closed_arcs=(), extra_depots=()):
        if not (isinstance(kappa, (int, float)) and kappa > 0 and math.isfinite(kappa)):
            raise NetworkError("κ debe ser un número positivo.")
        self.kappa = float(kappa)
        self.nodes = list(nodes)
        self.all_arcs = list(arcs)
        self._validate_structure()
        self.node_by_id = {n.id: n for n in self.nodes}
        self.arc_by_id = {a.id: a for a in self.all_arcs}
        unknown_closed = set(closed_arcs) - set(self.arc_by_id)
        if unknown_closed:
            raise NetworkError(f"Arcos a cerrar inexistentes: {sorted(unknown_closed)}")
        unknown_dep = set(extra_depots) - set(self.node_by_id)
        if unknown_dep:
            raise NetworkError(f"Depósitos adicionales inexistentes: {sorted(unknown_dep)}")
        self.closed_arcs = tuple(sorted(set(closed_arcs)))
        self.extra_depots = tuple(sorted(set(extra_depots)))
        self.arcs = [a for a in self.all_arcs if a.id not in set(self.closed_arcs)]
        dep = {n.id for n in self.nodes if n.kind == DEPOT} | set(self.extra_depots)
        if not dep:
            raise NetworkError("La red necesita al menos un depósito.")
        self.depots = [n.id for n in self.nodes if n.id in dep]
        self.unknowns = [n.id for n in self.nodes if n.id not in dep]
        self.unk_index = {nid: k for k, nid in enumerate(self.unknowns)}
        self._check_connectivity()
        self._ui = np.array([self.unk_index.get(a.u, -1) for a in self.arcs], dtype=np.int64)
        self._vi = np.array([self.unk_index.get(a.v, -1) for a in self.arcs], dtype=np.int64)
        self.base_resistance = np.array([self.kappa * a.length / a.capacity for a in self.arcs])
        self.road_type = np.array([a.road_type for a in self.arcs])

    def _validate_structure(self):
        ids = [n.id for n in self.nodes]
        if len(ids) != len(set(ids)):
            dup = sorted({i for i in ids if ids.count(i) > 1})
            raise NetworkError(f"Identificadores de nodo duplicados: {dup}")
        if len(self.nodes) < 2:
            raise NetworkError("La red debe tener al menos dos nodos.")
        node_ids = set(ids)
        for n in self.nodes:
            if n.kind not in NODE_KINDS:
                raise NetworkError(f"Nodo {n.id}: tipo '{n.kind}' inválido (use deposito o zona).")
            if n.weight < 0:
                raise NetworkError(f"Nodo {n.id}: el peso de demanda no puede ser negativo.")
        aids = [a.id for a in self.all_arcs]
        if len(aids) != len(set(aids)):
            raise NetworkError("Identificadores de arco duplicados.")
        for a in self.all_arcs:
            if a.u not in node_ids or a.v not in node_ids:
                raise NetworkError(f"Arco {a.id}: referencia a un nodo inexistente ({a.u}–{a.v}).")
            if a.u == a.v:
                raise NetworkError(f"Arco {a.id}: no se permiten lazos (origen = destino).")
            if not (a.length > 0 and math.isfinite(a.length)):
                raise NetworkError(f"Arco {a.id}: la longitud debe ser positiva.")
            if not (a.capacity > 0 and math.isfinite(a.capacity)):
                raise NetworkError(f"Arco {a.id}: la capacidad debe ser positiva.")
            if a.road_type not in ROAD_TYPES:
                raise NetworkError(f"Arco {a.id}: tipo de vía '{a.road_type}' inválido.")

    def _check_connectivity(self):
        adj = {n.id: [] for n in self.nodes}
        for a in self.arcs:
            adj[a.u].append(a.v)
            adj[a.v].append(a.u)
        seen = set(self.depots)
        queue = deque(self.depots)
        while queue:
            u = queue.popleft()
            for w in adj[u]:
                if w not in seen:
                    seen.add(w)
                    queue.append(w)
        isolated = [n.id for n in self.nodes if n.id not in seen]
        if isolated:
            names = ", ".join(self.node_by_id[i].name for i in isolated)
            raise NetworkError(
                f"Nodos sin conexión con ningún depósito: {names}. "
                "La matriz del sistema sería singular; revise los arcos cerrados."
            )

    @property
    def n_unknowns(self) -> int:
        return len(self.unknowns)

    def variant(self, closed_arcs=None, extra_depots=None) -> "Network":
        """Copia de la red con otro conjunto de arcos cerrados o depósitos adicionales."""
        return Network(self.nodes, self.all_arcs, self.kappa,
                       self.closed_arcs if closed_arcs is None else closed_arcs,
                       self.extra_depots if extra_depots is None else extra_depots)

    def assemble(self, resistances) -> SparseMatrix:
        """Laplaciana reducida A (incógnitas × incógnitas) con conductancias 1/r_e.

        Complejidad: O(m log m) con m arcos activos.
        """
        r = np.asarray(resistances, dtype=float)
        if r.shape != (len(self.arcs),):
            raise ValueError("Se requiere una resistencia por arco activo.")
        if not np.all(np.isfinite(r)) or np.any(r <= 0):
            raise ValueError("Las resistencias de arco deben ser positivas y finitas.")
        c = 1.0 / r
        ui, vi = self._ui, self._vi
        mu, mv = ui >= 0, vi >= 0
        both = mu & mv
        rows = np.concatenate([ui[mu], vi[mv], ui[both], vi[both]])
        cols = np.concatenate([ui[mu], vi[mv], vi[both], ui[both]])
        vals = np.concatenate([c[mu], c[mv], -c[both], -c[both]])
        return SparseMatrix.from_triplets(self.n_unknowns, rows, cols, vals)

    def omega_opt(self, resistances) -> tuple[float, float]:
        """(ρ_Jacobi, ω*) para la matriz armada con estas resistencias."""
        rho = jacobi_spectral_radius(self.assemble(resistances))
        return rho, optimal_omega(rho)

    def solve(self, demand, resistances, method: str = "sor", omega: float | None = None,
              tol: float = 1e-10, max_iter: int = 20000, x0=None, t: float = math.nan) -> FlowSolution:
        """Resuelve el flujo de costo mínimo para una demanda y resistencias dadas.

        Parámetros
        ----------
        demand : arreglo (n_incógnitas,) en t/h, en el orden de ``self.unknowns``.
        resistances : arreglo (m,) en S·h/t² para los arcos activos.
        method : 'jacobi', 'gauss-seidel', 'sor' o 'cg'.
        omega : factor de SOR; si es None con 'sor' se usa ω* de Young.
        x0 : potenciales iniciales (arranque en caliente).

        Complejidad: O(nnz · iteraciones) del método iterativo elegido.
        """
        d = np.asarray(demand, dtype=float)
        if d.shape != (self.n_unknowns,):
            raise ValueError(f"La demanda debe tener {self.n_unknowns} componentes.")
        if np.any(d < 0) or not np.all(np.isfinite(d)):
            raise ValueError("La demanda debe ser no negativa y finita.")
        r = np.asarray(resistances, dtype=float)
        A = self.assemble(r)
        if method == "sor" and omega is None:
            omega = optimal_omega(jacobi_spectral_radius(A))
        res = solve(A, d, method=method, omega=omega, x0=x0, tol=tol, max_iter=max_iter)
        p = res.x
        pu = np.where(self._ui >= 0, p[np.maximum(self._ui, 0)], 0.0)
        pv = np.where(self._vi >= 0, p[np.maximum(self._vi, 0)], 0.0)
        flows = (pv - pu) / r
        cost = 0.5 * float(np.dot(r, flows * flows))
        dual = 0.5 * float(np.dot(p, d))
        out = {}
        for dep in self.depots:
            s = 0.0
            for k, a in enumerate(self.arcs):
                if a.u == dep:
                    s += flows[k]
                elif a.v == dep:
                    s -= flows[k]
            out[dep] = s
        return FlowSolution(t, self.unknowns, p, d, flows, r, cost, dual, out, res)

    def conservation_residual(self, sol: FlowSolution) -> float:
        """máx_k |entrada − salida − d_k| sobre las zonas (verificación de Kirchhoff)."""
        bal = np.zeros(self.n_unknowns)
        np.add.at(bal, self._vi[self._vi >= 0], sol.flows[self._vi >= 0])
        np.add.at(bal, self._ui[self._ui >= 0], -sol.flows[self._ui >= 0])
        return float(np.max(np.abs(bal - sol.demand))) if self.n_unknowns else 0.0
