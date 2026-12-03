"""Pruebas automatizadas de usabilidad y manejo de errores de la GUI.

Ejecutar con un servidor X (en Linux sin pantalla: xvfb-run):
    xvfb-run -s "-screen 0 1400x900x24" python tools/qa_gui.py SALIDA_DIR

Recorre el flujo normal y los casos borde, registra el mensaje que la GUI
muestra en cada caso, mide la latencia de las operaciones largas y guarda
capturas de pantalla.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tkinter import messagebox  # noqa: E402

from src.ui import app as appmod  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "qa"
OUT.mkdir(parents=True, exist_ok=True)
log = []
shown = []


def fake_error(title, msg, **kw):
    shown.append((title, msg))


messagebox.showerror = fake_error
appmod.messagebox.showerror = fake_error


def shot(app, name):
    app.update_idletasks()
    app.update()
    time.sleep(0.3)
    app.update()
    subprocess.run(["import", "-window", "root", str(OUT / f"{name}.png")], check=False)


def case(app, cid, desc, action, expect_error: bool, setup=None):
    shown.clear()
    if setup:
        setup()
    t0 = time.perf_counter()
    try:
        action()
        raised = None
    except Exception as exc:  # error no capturado por la GUI
        raised = f"{type(exc).__name__}: {exc}"
    dt = time.perf_counter() - t0
    app.update()
    msg = shown[-1][1].splitlines()[0] if shown else (raised or "")
    ok = (bool(shown) == expect_error) and raised is None
    log.append({"id": cid, "caso": desc, "esperado": "mensaje de error" if expect_error else "sin error",
                "observado": ("excepción no capturada: " + raised) if raised else (msg or "sin error"),
                "segundos": round(dt, 3), "resultado": "OK" if ok else "FALLA"})


def main():
    app = appmod.App()
    app.update()
    g = app._guard

    case(app, "U01", "Resolver flujo sin datos cargados", lambda: g(app.solve_instant), True)
    case(app, "U02", "Calcular costo diario sin modelos", lambda: g(app.run_daily), True)
    bad = OUT / "caso_corrupto"
    if bad.exists():
        shutil.rmtree(bad)
    shutil.copytree(ROOT / "data" / "arequipa", bad)
    p = bad / "arcos.csv"
    lines = p.read_text().splitlines()
    lines[2] = lines[2].replace("5.0", "-5.0")
    lines.append("E99,CD,ZZZ,abc,2.0,urbana")
    p.write_text("\n".join(lines))
    case(app, "U03", "Cargar carpeta con CSV corrupto (capacidad negativa, nodo y longitud inválidos)",
         lambda: g(lambda: app.load(bad)), True)
    case(app, "U04", "Cargar caso de ejemplo", lambda: g(lambda: app.load(app.data_dir)), False)
    shot(app, "01_datos")
    app.deg_var.set("0")
    case(app, "U05", "Grado de polinomio fuera de rango (0)", lambda: g(app.fit_models), True)
    app.deg_var.set("ocho")
    case(app, "U06", "Grado no numérico ('ocho')", lambda: g(app.fit_models), True)
    app.deg_var.set("8")
    app.harm_var.set("8")
    case(app, "U07", "Ajustar modelos (grado 8, K = 8, QR)", lambda: g(app.fit_models), False)
    app.nb.select(1)
    shot(app, "02_minimos_cuadrados")
    app.nb.select(2)
    for cid, desc, var, val in [("U08", "Tolerancia = 0", app.tol_var, "0"),
                                ("U09", "Tolerancia no numérica ('abc')", app.tol_var, "abc"),
                                ("U10", "ω = 2 (fuera de (0, 2))", app.omega_var, "2"),
                                ("U11", "ω = −0.5", app.omega_var, "-0.5"),
                                ("U12", "Máx. iteraciones = 0", app.maxit_var, "0")]:
        app.tol_var.set("1e-10")
        app.omega_var.set("auto")
        app.maxit_var.set("20000")
        var.set(val)
        case(app, cid, desc, lambda: g(app.solve_instant), True)
    app.tol_var.set("1e-10")
    app.omega_var.set("auto")
    app.maxit_var.set("20000")
    app.solver_var.set("Jacobi")
    app.maxit_var.set("50")
    case(app, "U13", "Jacobi con 50 iteraciones (no converge)", lambda: g(app.solve_instant), True)
    app.maxit_var.set("20000")
    app.solver_var.set("SOR")
    app.hour_var.set(18.25)
    case(app, "U14", "Resolver flujo a las 18:15 con SOR y ω*", lambda: g(app.solve_instant), False)
    shot(app, "03_red")
    app.nb.select(3)
    app.quad_var.set("Simpson 1/3")
    app.n_var.set("7")
    case(app, "U15", "Simpson 1/3 con n impar (7)", lambda: g(app.run_daily), True)
    app.quad_var.set("Gauss-Legendre")
    app.n_var.set("4")
    app.t0_var.set("20")
    app.t1_var.set("6")
    case(app, "U16", "Horizonte invertido (inicio 20 h, fin 6 h)", lambda: g(app.run_daily), True)
    app.t0_var.set("6")
    app.t1_var.set("20")
    app.factor_var.set("-1")
    case(app, "U17", "Factor de demanda negativo", lambda: g(app.run_daily), True)
    app.factor_var.set("1.0")
    app.shift_var.set("-8")
    case(app, "U18", "Desplazamiento que saca el turno del día (τ = −8 h)", lambda: g(app.run_daily), True)
    app.shift_var.set("0")
    case(app, "U19", "Costo diario con Gauss-Legendre 4×4", lambda: g(app.run_daily), False)
    shot(app, "04_integracion")
    app.arc_combo.set("E01")
    case(app, "U20", "Cerrar arco E01 (Av. principal del CD)", lambda: g(app.run_daily), False)
    app.arc_combo.set(appmod.NONE)
    case(app, "U21", "Ranking del 2.º CD (Gauss-Legendre, SOR)", lambda: g(app.run_ranking), False)
    shot(app, "05_ranking")
    case(app, "U22", "Barrido del turno τ", lambda: g(app.run_shift), False)
    shot(app, "06_turno")
    app.quad_var.set("Romberg")
    app.rtol_var.set("1e-12")
    app.solver_var.set("Gauss-Seidel")
    case(app, "U23", "Ranking del 2.º CD con Romberg (tol 1e-12) y Gauss-Seidel: latencia de la GUI",
         lambda: g(app.run_ranking), False)
    app.quad_var.set("Gauss-Legendre")
    app.solver_var.set("SOR")
    app.rtol_var.set("1e-9")
    (OUT / "qa_gui.json").write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    for r in log:
        print(f"{r['id']} [{r['resultado']}] {r['segundos']:7.3f}s  {r['caso']} -> {r['observado'][:110]}")
    app.destroy()


if __name__ == "__main__":
    main()
