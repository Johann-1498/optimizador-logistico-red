"""Pruebas automatizadas de usabilidad y manejo de errores de la GUI (v1.0).

Ejecutar con un servidor X (en Linux sin pantalla: xvfb-run):
    xvfb-run -s "-screen 0 1400x900x24" python tools/qa_gui.py SALIDA_DIR

Recorre el flujo normal y los casos borde, registra el mensaje que la GUI
muestra en cada caso, mide la latencia y el bloqueo máximo de la ventana en
las operaciones largas y guarda capturas de pantalla.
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

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "qa_v1"
OUT.mkdir(parents=True, exist_ok=True)
log = []
shown = []


def fake(title, msg, **kw):
    shown.append((title, msg))


messagebox.showerror = fake
messagebox.showinfo = fake
appmod.messagebox.showerror = fake
appmod.messagebox.showinfo = fake


def shot(app, name):
    app.update_idletasks()
    app.update()
    time.sleep(0.4)
    app.update()
    subprocess.run(["import", "-window", "root", str(OUT / f"{name}.png")], check=False)


def case(app, cid, desc, action, expect_error: bool, check=None):
    shown.clear()
    app.max_block = 0.0
    t0 = time.perf_counter()
    try:
        action()
        app.wait_idle()
        raised = None
    except Exception as exc:
        raised = f"{type(exc).__name__}: {exc}"
    dt = time.perf_counter() - t0
    app.update()
    msg = shown[-1][1].splitlines()[0] if shown else (raised or "")
    ok = (bool(shown) == expect_error) and raised is None
    if ok and check is not None:
        ok = bool(check())
    log.append({"id": cid, "caso": desc, "esperado": "mensaje de error" if expect_error else "sin error",
                "observado": ("excepción no capturada: " + raised) if raised else (msg or "sin error"),
                "segundos": round(dt, 3), "bloqueo_max_s": round(app.max_block, 3),
                "resultado": "OK" if ok else "FALLA"})


def main():
    app = appmod.App()
    app.update()
    g = app._guard

    case(app, "U01", "Resolver flujo sin datos cargados", lambda: g(app.solve_instant), True)
    case(app, "U02", "Calcular costo diario sin modelos", lambda: g(app.run_daily), True)
    bad = OUT / "caso_corrupto"
    if bad.exists():
        shutil.rmtree(bad)
    shutil.copytree(ROOT / "data" / "pruebas" / "corrupto", bad)
    case(app, "U03", "Cargar carpeta con CSV corrupto (capacidad negativa, nodo y longitud inválidos)",
         lambda: g(lambda: app.load(bad)), True)
    case(app, "U04", "Cargar caso de ejemplo", lambda: g(lambda: app.load(app.data_dir)), False)
    shot(app, "01_datos")
    app.deg_var.set("0")
    case(app, "U05", "Grado de polinomio fuera de rango (0)", lambda: g(app.fit_models), True)
    app.deg_var.set("ocho")
    case(app, "U06", "Grado no numérico ('ocho')", lambda: g(app.fit_models), True)
    app.deg_var.set("8")
    app.harm_var.set("9")
    case(app, "U07", "Ajustar modelos (grado 8, K = 9, QR)", lambda: g(app.fit_models), False)
    app.nb.select(1)
    shot(app, "02_minimos_cuadrados")
    case(app, "U24", "Selección automática por validación cruzada (en segundo plano)", lambda: g(app.auto_select), False,
         check=lambda: app.deg_var.get() == "8")
    shot(app, "02b_seleccion_modelo")
    if getattr(app, "sel_window", None):
        app.sel_window.destroy()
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
    app.solver_var.set("Jacobi")
    app.maxit_var.set("50")
    case(app, "U13", "Jacobi con 50 iteraciones (no converge)", lambda: g(app.solve_instant), True)
    app.maxit_var.set("20000")
    app.solver_var.set("SOR")
    app.hour_var.set(18.25)
    app.compare_var.set(True)
    case(app, "U14", "Resolver a las 18:15 comparando los cuatro métodos", lambda: g(app.solve_instant), False)
    shot(app, "03_red")
    case(app, "U25", "Barrido de ω para SOR (en segundo plano)", lambda: g(app.omega_scan), False)
    shot(app, "03b_barrido_omega")
    app.compare_var.set(False)
    app.nb.select(3)
    app.quad_var.set("Simpson 1/3")
    app.n_var.set("7")
    case(app, "U15", "Simpson 1/3 con n impar (7)", lambda: g(app.run_daily), True)
    app.quad_var.set("Gauss-Legendre")
    app.n_var.set("8")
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
    app.est_var.set(True)
    case(app, "U19", "Costo diario con Gauss-Legendre 8×4 y estimación de error", lambda: g(app.run_daily), False,
         check=lambda: app.last_daily is not None and app.last_daily.quad.error_estimate is not None)
    shot(app, "04_integracion")
    app.est_var.set(False)
    app.arc_combo.set("E01")
    case(app, "U20", "Cerrar arco E01 (vía principal del CD)", lambda: g(app.run_daily), False)
    app.arc_combo.set(appmod.NONE)
    case(app, "U21", "Ranking del 2.º CD (en segundo plano)", lambda: g(app.run_ranking), False)
    shot(app, "05_ranking")
    case(app, "U22", "Barrido del turno τ (en segundo plano)", lambda: g(app.run_shift), False)
    shot(app, "06_turno")
    case(app, "U26", "Criticidad de vías: cierre de cada arco (en segundo plano)", lambda: g(app.run_closures), False)
    shot(app, "07_criticidad")
    app.quad_var.set("Romberg")
    app.rtol_var.set("1e-12")
    app.solver_var.set("Gauss-Seidel")
    case(app, "U23", "Ranking del 2.º CD con Romberg (tol 1e-12) y Gauss-Seidel: bloqueo de la ventana",
         lambda: g(app.run_ranking), False, check=lambda: app.max_block < 0.5)
    app.quad_var.set("Gauss-Legendre")
    app.solver_var.set("SOR")
    app.rtol_var.set("1e-9")
    exp = OUT / "exportacion"
    if exp.exists():
        shutil.rmtree(exp)
    case(app, "U27", "Exportar todo (CSV y PNG) a una carpeta", lambda: g(lambda: app.export_all(exp)), False,
         check=lambda: len(list(exp.glob("*.csv"))) >= 5 and len(list(exp.glob("*.png"))) >= 4)
    app.nb.select(4)
    shot(app, "08_exportar")
    case(app, "U28", "Cargar otro caso limpia los resultados anteriores",
         lambda: g(lambda: app.load(ROOT / "data" / "pruebas" / "faltantes_20")), False,
         check=lambda: app.opt is None and app.last_daily is None and not app.fig_int.axes)
    (OUT / "qa_gui.json").write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    for r in log:
        print(f"{r['id']} [{r['resultado']}] {r['segundos']:7.3f}s bloqueo {r['bloqueo_max_s']:.3f}s  "
              f"{r['caso']} -> {r['observado'][:90]}")
    app.destroy()


if __name__ == "__main__":
    main()
