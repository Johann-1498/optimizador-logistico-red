import math
import shutil

import pytest

from src.dataio.loader import DataValidationError, load_case
from src.models.network import NetworkError


@pytest.fixture()
def copy_case(case_dir, tmp_path):
    dst = tmp_path / "caso"
    shutil.copytree(case_dir, dst)
    return dst


def test_carga_caso_valido(case):
    assert len(case.nodes) == 17
    assert len(case.arcs) == 28
    dm, dc = case.missing_fraction()
    assert 0.05 < dm < 0.11 and 0.07 < dc < 0.13
    assert case.network().n_unknowns == 16


def test_separador_punto_y_coma_y_coma_decimal(copy_case):
    p = copy_case / "arcos.csv"
    lines = p.read_text(encoding="utf-8").splitlines()
    converted = [lines[0].replace(",", ";")]
    for ln in lines[1:]:
        f = ln.split(",")
        converted.append(";".join(f[:3] + [f[3].replace(".", ","), f[4].replace(".", ","), f[5]]))
    p.write_text("﻿" + "\n".join(converted), encoding="utf-8")
    case = load_case(copy_case)
    assert case.arcs[0].length == pytest.approx(5.5)


def test_columna_faltante(copy_case):
    p = copy_case / "nodos.csv"
    p.write_text(p.read_text().replace("peso_demanda", "peso"), encoding="utf-8")
    with pytest.raises(DataValidationError, match="peso_demanda"):
        load_case(copy_case)


def test_valor_no_numerico_reporta_linea(copy_case):
    p = copy_case / "arcos.csv"
    lines = p.read_text().splitlines()
    f = lines[3].split(",")
    f[3] = "cinco"
    lines[3] = ",".join(f)
    p.write_text("\n".join(lines))
    with pytest.raises(DataValidationError, match="línea 4"):
        load_case(copy_case)


def test_capacidad_negativa_y_nodo_inexistente(copy_case):
    p = copy_case / "arcos.csv"
    lines = p.read_text().splitlines()
    f = lines[1].split(",")
    f[4] = "-2"
    lines[1] = ",".join(f)
    lines.append("E99,CD,XYZ,3.0,2.0,urbana")
    p.write_text("\n".join(lines))
    with pytest.raises(DataValidationError) as exc:
        load_case(copy_case)
    assert len(exc.value.errors) == 2


def test_archivo_vacio(copy_case):
    (copy_case / "congestion_historica.csv").write_text("")
    with pytest.raises(DataValidationError, match="vacío"):
        load_case(copy_case)


def test_demanda_negativa_y_hora_fuera_de_rango(copy_case):
    p = copy_case / "demanda_historica.csv"
    lines = p.read_text().splitlines()
    lines.append("1,25.00,CER,0.5")
    lines.append("1,8.25,CER,-0.3")
    lines.append("1,8.25,CD,0.3")
    p.write_text("\n".join(lines))
    with pytest.raises(DataValidationError) as exc:
        load_case(copy_case)
    assert len(exc.value.errors) == 3


def test_faltantes_se_leen_como_nan(case):
    missing = [r for r in case.demand_records if math.isnan(r[3])]
    assert len(missing) > 0


def test_carpeta_inexistente(tmp_path):
    with pytest.raises(DataValidationError):
        load_case(tmp_path / "no_existe")


def test_red_sin_deposito(copy_case):
    p = copy_case / "nodos.csv"
    p.write_text(p.read_text().replace("deposito", "zona"))
    with pytest.raises(NetworkError):
        load_case(copy_case)


def test_parametros_json_invalido(copy_case):
    (copy_case / "parametros.json").write_text('{"kappa": -3}')
    with pytest.raises(DataValidationError, match="kappa"):
        load_case(copy_case)
