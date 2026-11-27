"""Generador del caso de estudio sintético inspirado en Arequipa Metropolitana.

La geometría usa coordenadas aproximadas de los centroides distritales en km
respecto a la Plaza de Armas (x al este, y al norte). La longitud de cada arco
es la distancia euclidiana multiplicada por un factor de circuidad de 1,3. Los
pesos de demanda son índices relativos sintéticos y los perfiles horarios
"verdaderos" se conocen, lo que permite medir el error del pipeline completo.

Registros generados:
* demanda_historica.csv: 40 días laborables × 28 franjas de 30 min por zona
  (tasa media de despacho de la franja en t/h), ruido multiplicativo de 15 %
  y 8 % de registros faltantes.
* congestion_historica.csv: 20 días × 96 muestras (cada 15 min) por tipo de
  vía, ruido de 6 %, 2 % de incidentes (+30 %) y 10 % de faltantes.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from ..models.network import Arc, Network, Node
from ..models.profiles import AnalyticCongestion, AnalyticDemand

CIRCUITY = 1.3
KAPPA = 8.0
MEAN_TOTAL_RATE = 5.5
T_START, T_END = 6.0, 20.0

NODES = [
    ("CD", "CD Río Seco", -6.8, 6.2, "deposito", 0.0),
    ("CCO", "Cerro Colorado", -3.6, 3.4, "zona", 19.7),
    ("CAY", "Cayma", -0.9, 2.6, "zona", 9.1),
    ("YAN", "Yanahuara", -1.0, 0.8, "zona", 2.6),
    ("CER", "Cercado", 0.0, 0.0, "zona", 9.0),
    ("ASA", "Alto Selva Alegre", 1.3, 2.0, "zona", 8.5),
    ("MIR", "Miraflores", 1.6, 0.6, "zona", 6.0),
    ("MME", "Mariano Melgar", 3.0, -0.3, "zona", 6.0),
    ("PAU", "Paucarpata", 3.4, -2.8, "zona", 12.5),
    ("JLB", "J. L. Bustamante y Rivero", 0.6, -2.9, "zona", 8.1),
    ("SOC", "Socabaya", 0.4, -6.2, "zona", 8.0),
    ("HUN", "Jacobo Hunter", -1.9, -4.0, "zona", 5.0),
    ("SAC", "Sachaca", -3.1, -1.7, "zona", 2.4),
    ("TIA", "Tiabaya", -4.6, -4.8, "zona", 1.6),
    ("CHA", "Characato", 6.6, -6.3, "zona", 1.2),
    ("SAB", "Sabandía", 5.4, -4.6, "zona", 0.5),
    ("UCH", "Uchumayo", -9.5, -3.2, "zona", 1.3),
]

ARCS = [
    ("E01", "CD", "CCO", "urbana", 6.0),
    ("E02", "CD", "UCH", "periferica", 5.0),
    ("E03", "CD", "CAY", "periferica", 4.5),
    ("E04", "CCO", "SAC", "periferica", 4.5),
    ("E05", "UCH", "SAC", "periferica", 5.0),
    ("E06", "UCH", "TIA", "periferica", 4.0),
    ("E07", "TIA", "HUN", "periferica", 4.0),
    ("E08", "HUN", "SOC", "periferica", 4.0),
    ("E09", "SOC", "CHA", "periferica", 4.0),
    ("E10", "CHA", "SAB", "periferica", 4.0),
    ("E11", "SAB", "PAU", "periferica", 4.0),
    ("E12", "CAY", "ASA", "periferica", 4.0),
    ("E13", "ASA", "MME", "periferica", 4.5),
    ("E14", "CCO", "YAN", "urbana", 3.0),
    ("E15", "CCO", "CAY", "urbana", 2.5),
    ("E16", "CAY", "YAN", "urbana", 2.5),
    ("E17", "YAN", "CER", "urbana", 3.0),
    ("E18", "YAN", "SAC", "urbana", 2.5),
    ("E19", "ASA", "CER", "urbana", 2.5),
    ("E20", "ASA", "MIR", "urbana", 2.5),
    ("E21", "CER", "MIR", "urbana", 2.5),
    ("E22", "CER", "JLB", "urbana", 3.0),
    ("E23", "MIR", "MME", "urbana", 2.5),
    ("E24", "MME", "PAU", "urbana", 2.5),
    ("E25", "PAU", "JLB", "urbana", 3.0),
    ("E26", "JLB", "SOC", "urbana", 2.5),
    ("E27", "JLB", "HUN", "urbana", 2.5),
    ("E28", "HUN", "SAC", "urbana", 2.5),
]

CONGESTION_PARAMS = {
    "urbana": [(0.85, 7.7, 1.4), (0.30, 13.2, 1.2), (1.00, 18.3, 1.6)],
    "periferica": [(0.22, 7.5, 1.6), (0.08, 13.0, 1.4), (0.28, 18.0, 1.8)],
}


def build_nodes() -> list:
    return [Node(i, n, x, y, k, w) for i, n, x, y, k, w in NODES]


def build_arcs() -> list:
    pos = {i: (x, y) for i, _, x, y, _, _ in NODES}
    arcs = []
    for aid, u, v, rt, cap in ARCS:
        (x1, y1), (x2, y2) = pos[u], pos[v]
        length = round(CIRCUITY * math.hypot(x2 - x1, y2 - y1), 1)
        arcs.append(Arc(aid, u, v, length, cap, rt))
    return arcs


def arequipa_network(kappa: float = KAPPA) -> Network:
    return Network(build_nodes(), build_arcs(), kappa)


def _gauss_sum(params, base=1.0):
    def g(t):
        return base + sum(a * math.exp(-((t - c) / w) ** 2) for a, c, w in params)
    return g


def _demand_shape(d1: float, d2: float):
    def raw(t):
        return (0.45 + 0.85 * math.exp(-((t - (10.0 + d1)) / 2.4) ** 2)
                + 0.50 * math.exp(-((t - (15.8 + d2)) / 2.6) ** 2))
    grid = np.linspace(T_START, T_END, 20001)
    vals = np.array([raw(t) for t in grid])
    mean = float(np.sum(0.5 * (vals[1:] + vals[:-1])) * (grid[1] - grid[0]) / (T_END - T_START))
    return raw, mean


def truth_parameters(seed: int = 2026) -> dict:
    """Parámetros verdaderos del caso: tasas medias y desfases de picos por zona."""
    rng = np.random.default_rng(seed)
    zones = [(i, w) for i, _, _, _, k, w in NODES if k == "zona"]
    wsum = sum(w for _, w in zones)
    params = {"seed": seed, "mean_total_rate": MEAN_TOTAL_RATE, "t_start": T_START, "t_end": T_END,
              "zones": {}, "congestion": CONGESTION_PARAMS}
    for zid, w in zones:
        d1, d2 = rng.uniform(-0.6, 0.6, size=2)
        params["zones"][zid] = {"mean_rate": MEAN_TOTAL_RATE * w / wsum, "d1": float(d1), "d2": float(d2)}
    return params


def truth_models(params: dict) -> tuple:
    """Construye (AnalyticDemand, AnalyticCongestion) desde los parámetros verdaderos."""
    funcs = {}
    for zid, p in params["zones"].items():
        raw, mean = _demand_shape(p["d1"], p["d2"])
        W = p["mean_rate"]
        funcs[zid] = (lambda raw_, W_, m_: (lambda t: W_ * raw_(t) / m_))(raw, W, mean)
    cong = {rt: _gauss_sum([tuple(x) for x in ps]) for rt, ps in params["congestion"].items()}
    return AnalyticDemand(funcs), AnalyticCongestion(cong)


def generate_records(params: dict, seed: int = 2026, days_demand: int = 40, days_traffic: int = 20,
                     missing_demand: float = 0.08, missing_congestion: float = 0.10,
                     noise_demand: float = 0.15, noise_tti: float = 0.06, incident_rate: float = 0.02,
                     bin_width: float = 0.5):
    """Genera registros históricos ruidosos y con faltantes a partir de la verdad.

    La demanda registrada en cada franja es la tasa media verdadera de la
    franja (promedio de la tasa instantánea) con ruido multiplicativo.
    """
    rng = np.random.default_rng(seed + 1)
    demand, congestion = truth_models(params)
    dem_rows = []
    hours = np.arange(T_START + bin_width / 2, T_END, bin_width)
    offsets = np.linspace(-bin_width / 2, bin_width / 2, 21)
    bin_mean = {(z, h): float(np.mean([demand.rate(z, h + o) for o in offsets]))
                for z in demand.zones for h in hours}
    for day in range(1, days_demand + 1):
        for h in hours:
            for z in demand.zones:
                val = bin_mean[(z, h)] * (1.0 + noise_demand * rng.standard_normal())
                val = max(val, 0.0)
                missing = rng.random() < missing_demand
                dem_rows.append((day, float(h), z, None if missing else round(val, 4)))
    cong_rows = []
    times = np.arange(0.0, 24.0, 0.25)
    for day in range(1, days_traffic + 1):
        for h in times:
            for rt in ("urbana", "periferica"):
                g = congestion.factor(rt, h)
                val = g * (1.0 + noise_tti * rng.standard_normal())
                if rng.random() < incident_rate:
                    val *= 1.30
                missing = rng.random() < missing_congestion
                cong_rows.append((day, float(h), rt, None if missing else round(max(val, 0.5), 4)))
    return dem_rows, cong_rows


def write_case(out_dir, seed: int = 2026, **kwargs) -> Path:
    """Escribe el caso completo (CSV + parametros.json + verdad.json) en ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    params = truth_parameters(seed)
    dem_rows, cong_rows = generate_records(params, seed=seed, **kwargs)
    with open(out / "nodos.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "nombre", "x_km", "y_km", "tipo", "peso_demanda"])
        for row in NODES:
            w.writerow(row)
    with open(out / "arcos.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "origen", "destino", "longitud_km", "capacidad_tph", "tipo_via"])
        for a in build_arcs():
            w.writerow([a.id, a.u, a.v, f"{a.length:.1f}", f"{a.capacity:.1f}", a.road_type])
    with open(out / "demanda_historica.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["dia", "hora", "zona", "tasa_tph"])
        for d, h, z, v in dem_rows:
            w.writerow([d, f"{h:.2f}", z, "" if v is None else f"{v:.4f}"])
    with open(out / "congestion_historica.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["dia", "hora", "tipo_via", "indice_congestion"])
        for d, h, rt, v in cong_rows:
            w.writerow([d, f"{h:.2f}", rt, "" if v is None else f"{v:.4f}"])
    with open(out / "parametros.json", "w", encoding="utf-8") as fh:
        json.dump({"kappa": KAPPA, "t_inicio": T_START, "t_fin": T_END, "moneda": "S/",
                   "descripcion": "Caso sintético inspirado en Arequipa Metropolitana"}, fh, indent=2,
                  ensure_ascii=False)
    with open(out / "verdad.json", "w", encoding="utf-8") as fh:
        json.dump(params, fh, indent=2)
    return out


def grid_network(m: int, resistance: float = 1.0) -> Network:
    """Rejilla (m+2)×(m+2) con depósitos en el borde y m² zonas interiores.

    Con resistencias unitarias la matriz es la laplaciana de 5 puntos con
    condiciones de Dirichlet, para la cual ρ_J = cos(π/(m+1)) exactamente.
    """
    nodes, arcs = [], []
    N = m + 2

    def nid(i, j):
        return f"n{i}_{j}"

    for i in range(N):
        for j in range(N):
            border = i in (0, N - 1) or j in (0, N - 1)
            nodes.append(Node(nid(i, j), nid(i, j), float(j), float(-i), "deposito" if border else "zona", 1.0))
    k = 0
    for i in range(N):
        for j in range(N):
            for di, dj in ((0, 1), (1, 0)):
                ii, jj = i + di, j + dj
                if ii < N and jj < N:
                    b1 = i in (0, N - 1) or j in (0, N - 1)
                    b2 = ii in (0, N - 1) or jj in (0, N - 1)
                    if b1 and b2:
                        continue
                    arcs.append(Arc(f"a{k}", nid(i, j), nid(ii, jj), resistance, 1.0, "urbana"))
                    k += 1
    return Network(nodes, arcs, kappa=1.0)
