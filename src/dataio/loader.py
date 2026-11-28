"""Lectura y validación de los archivos CSV del caso de estudio.

Formatos (encabezado obligatorio, UTF-8; se aceptan ',' o ';' como
separador y coma decimal cuando el separador es ';', como exporta Excel
en configuración regional de Perú):

* nodos.csv: id, nombre, x_km, y_km, tipo (deposito|zona), peso_demanda
* arcos.csv: id, origen, destino, longitud_km, capacidad_tph, tipo_via (urbana|periferica)
* demanda_historica.csv: dia, hora, zona, tasa_tph (tasa media de la franja; vacío = faltante)
* congestion_historica.csv: dia, hora, tipo_via, indice_congestion (vacío = faltante)
* parametros.json (opcional): kappa, t_inicio, t_fin

Todos los errores encontrados se reportan juntos con archivo y número de línea.
"""

from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from ..models.network import NODE_KINDS, ROAD_TYPES, Arc, Network, Node

MISSING = {"", "na", "nan", "null", "-", "s/d", "none"}
MAX_ERRORS = 12


class DataValidationError(ValueError):
    """Errores de formato o contenido en los archivos de entrada."""

    def __init__(self, errors):
        self.errors = list(errors)
        shown = self.errors[:MAX_ERRORS]
        extra = len(self.errors) - len(shown)
        msg = "\n".join(shown) + (f"\n… y {extra} error(es) más." if extra > 0 else "")
        super().__init__(msg)


def _read_rows(path: Path, required: list) -> tuple[list, list]:
    if not path.exists():
        raise DataValidationError([f"No se encontró el archivo {path.name}."])
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise DataValidationError([f"{path.name}: el archivo está vacío."])
    header = lines[0]
    delim = ";" if header.count(";") > header.count(",") else ","
    reader = csv.reader(io.StringIO("\n".join(lines)), delimiter=delim)
    rows = list(reader)
    cols = [c.strip().lower() for c in rows[0]]
    missing_cols = [c for c in required if c not in cols]
    if missing_cols:
        raise DataValidationError([f"{path.name}: faltan las columnas {missing_cols}. "
                                   f"Columnas encontradas: {cols}."])
    out = []
    errors = []
    for k, row in enumerate(rows[1:], start=2):
        if len(row) != len(cols):
            errors.append(f"{path.name}, línea {k}: se esperaban {len(cols)} campos y hay {len(row)}.")
            continue
        rec = {c: v.strip() for c, v in zip(cols, row)}
        if delim == ";":
            rec = {c: (v.replace(",", ".") if c not in ("id", "nombre", "zona", "tipo", "tipo_via",
                                                          "origen", "destino") else v)
                   for c, v in rec.items()}
        out.append((k, rec))
    if not out and not errors:
        errors.append(f"{path.name}: no contiene filas de datos.")
    return out, errors


def _num(rec, key, fname, line, errors, allow_missing=False, cond=None, cond_msg=""):
    val = rec.get(key, "")
    if val.lower() in MISSING:
        if allow_missing:
            return math.nan
        errors.append(f"{fname}, línea {line}: el campo '{key}' está vacío.")
        return None
    try:
        x = float(val)
    except ValueError:
        errors.append(f"{fname}, línea {line}: '{key}' = '{val}' no es numérico.")
        return None
    if not math.isfinite(x):
        errors.append(f"{fname}, línea {line}: '{key}' no es finito.")
        return None
    if cond is not None and not cond(x):
        errors.append(f"{fname}, línea {line}: '{key}' = {val} {cond_msg}.")
        return None
    return x


def load_nodes(path) -> list:
    path = Path(path)
    rows, errors = _read_rows(path, ["id", "nombre", "x_km", "y_km", "tipo", "peso_demanda"])
    nodes, seen = [], set()
    for line, r in rows:
        if not r["id"]:
            errors.append(f"{path.name}, línea {line}: id vacío.")
            continue
        if r["id"] in seen:
            errors.append(f"{path.name}, línea {line}: id '{r['id']}' duplicado.")
            continue
        seen.add(r["id"])
        kind = r["tipo"].lower()
        if kind not in NODE_KINDS:
            errors.append(f"{path.name}, línea {line}: tipo '{r['tipo']}' inválido (deposito o zona).")
            continue
        x = _num(r, "x_km", path.name, line, errors)
        y = _num(r, "y_km", path.name, line, errors)
        w = _num(r, "peso_demanda", path.name, line, errors, cond=lambda v: v >= 0, cond_msg="debe ser ≥ 0")
        if None not in (x, y, w):
            nodes.append(Node(r["id"], r["nombre"] or r["id"], x, y, kind, w))
    if errors:
        raise DataValidationError(errors)
    return nodes


def load_arcs(path, node_ids=None) -> list:
    path = Path(path)
    rows, errors = _read_rows(path, ["id", "origen", "destino", "longitud_km", "capacidad_tph", "tipo_via"])
    arcs, seen = [], set()
    for line, r in rows:
        if r["id"] in seen or not r["id"]:
            errors.append(f"{path.name}, línea {line}: id de arco vacío o duplicado ('{r['id']}').")
            continue
        seen.add(r["id"])
        if node_ids is not None:
            for key in ("origen", "destino"):
                if r[key] not in node_ids:
                    errors.append(f"{path.name}, línea {line}: el nodo '{r[key]}' no existe en nodos.csv.")
        if r["origen"] == r["destino"]:
            errors.append(f"{path.name}, línea {line}: origen y destino iguales.")
        rt = r["tipo_via"].lower()
        if rt not in ROAD_TYPES:
            errors.append(f"{path.name}, línea {line}: tipo_via '{r['tipo_via']}' inválido (urbana o periferica).")
        L = _num(r, "longitud_km", path.name, line, errors, cond=lambda v: v > 0, cond_msg="debe ser > 0")
        Q = _num(r, "capacidad_tph", path.name, line, errors, cond=lambda v: v > 0, cond_msg="debe ser > 0")
        if L is not None and Q is not None and rt in ROAD_TYPES:
            arcs.append(Arc(r["id"], r["origen"], r["destino"], L, Q, rt))
    if errors:
        raise DataValidationError(errors)
    return arcs


def load_demand_records(path, zone_ids) -> list:
    path = Path(path)
    rows, errors = _read_rows(path, ["dia", "hora", "zona", "tasa_tph"])
    recs = []
    zone_ids = set(zone_ids)
    for line, r in rows:
        if r["zona"] not in zone_ids:
            errors.append(f"{path.name}, línea {line}: la zona '{r['zona']}' no existe o es un depósito.")
            continue
        d = _num(r, "dia", path.name, line, errors, cond=lambda v: v >= 1 and v == int(v), cond_msg="debe ser entero ≥ 1")
        h = _num(r, "hora", path.name, line, errors, cond=lambda v: 0 <= v <= 24, cond_msg="debe estar en [0, 24]")
        y = _num(r, "tasa_tph", path.name, line, errors, allow_missing=True,
                 cond=lambda v: v >= 0, cond_msg="no puede ser negativo")
        if None not in (d, h, y):
            recs.append((int(d), h, r["zona"], y))
    if errors:
        raise DataValidationError(errors)
    return recs


def load_congestion_records(path) -> list:
    path = Path(path)
    rows, errors = _read_rows(path, ["dia", "hora", "tipo_via", "indice_congestion"])
    recs = []
    for line, r in rows:
        rt = r["tipo_via"].lower()
        if rt not in ROAD_TYPES:
            errors.append(f"{path.name}, línea {line}: tipo_via '{r['tipo_via']}' inválido.")
            continue
        d = _num(r, "dia", path.name, line, errors, cond=lambda v: v >= 1 and v == int(v), cond_msg="debe ser entero ≥ 1")
        h = _num(r, "hora", path.name, line, errors, cond=lambda v: 0 <= v <= 24, cond_msg="debe estar en [0, 24]")
        g = _num(r, "indice_congestion", path.name, line, errors, allow_missing=True,
                 cond=lambda v: 0 < v < 10, cond_msg="debe estar en (0, 10)")
        if None not in (d, h, g):
            recs.append((int(d), h, rt, g))
    if errors:
        raise DataValidationError(errors)
    return recs


@dataclass
class CaseData:
    folder: Path
    nodes: list
    arcs: list
    demand_records: list
    congestion_records: list
    params: dict = field(default_factory=dict)

    @property
    def kappa(self) -> float:
        return float(self.params.get("kappa", 8.0))

    @property
    def horizon(self) -> tuple:
        return float(self.params.get("t_inicio", 6.0)), float(self.params.get("t_fin", 20.0))

    def network(self) -> Network:
        return Network(self.nodes, self.arcs, self.kappa)

    def missing_fraction(self) -> tuple:
        def frac(recs):
            return sum(1 for r in recs if math.isnan(r[3])) / max(len(recs), 1)
        return frac(self.demand_records), frac(self.congestion_records)


def load_case(folder) -> CaseData:
    """Carga y valida un caso completo desde una carpeta. Lanza DataValidationError o NetworkError."""
    folder = Path(folder)
    if not folder.is_dir():
        raise DataValidationError([f"La carpeta {folder} no existe."])
    nodes = load_nodes(folder / "nodos.csv")
    arcs = load_arcs(folder / "arcos.csv", {n.id for n in nodes})
    zones = [n.id for n in nodes if n.kind == "zona"]
    dem = load_demand_records(folder / "demanda_historica.csv", zones)
    cong = load_congestion_records(folder / "congestion_historica.csv")
    params = {}
    pfile = folder / "parametros.json"
    if pfile.exists():
        try:
            params = json.loads(pfile.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise DataValidationError([f"parametros.json inválido: {exc}"]) from exc
        k = params.get("kappa", 8.0)
        if not isinstance(k, (int, float)) or k <= 0:
            raise DataValidationError(["parametros.json: 'kappa' debe ser un número positivo."])
        t0, t1 = params.get("t_inicio", 6.0), params.get("t_fin", 20.0)
        if not (isinstance(t0, (int, float)) and isinstance(t1, (int, float)) and 0 <= t0 < t1 <= 24):
            raise DataValidationError(["parametros.json: se requiere 0 ≤ t_inicio < t_fin ≤ 24."])
    case = CaseData(folder, nodes, arcs, dem, cong, params)
    case.network()
    return case
