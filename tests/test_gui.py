"""Prueba de humo de la GUI; se omite si no hay servidor X (use xvfb-run en Linux)."""

import os

import pytest

pytestmark = pytest.mark.gui


@pytest.fixture(scope="module")
def app():
    if not os.environ.get("DISPLAY"):
        pytest.skip("sin servidor X")
    tk = pytest.importorskip("tkinter")
    from src.ui import app as appmod
    msgs = []
    appmod.messagebox.showerror = lambda title, msg, **kw: msgs.append(msg)
    appmod.messagebox.showinfo = lambda title, msg, **kw: msgs.append(msg)
    try:
        a = appmod.App()
    except tk.TclError:
        pytest.skip("no se pudo abrir la ventana")
    a.messages = msgs
    yield a
    a.destroy()


def test_flujo_completo_en_la_gui(app, tmp_path):
    app._guard(lambda: app.load(app.data_dir))
    app._guard(app.fit_models)
    app._guard(app.solve_instant)
    app._guard(app.run_daily)
    app.wait_idle()
    assert app.last_daily is not None and app.last_daily.J > 0
    app._guard(app.run_ranking)
    app.wait_idle()
    assert "ranking_cd" in app.tables
    files = app.export_all(tmp_path)
    assert len(files) >= 6
    assert not app.messages


def test_errores_se_muestran_sin_cerrar_la_gui(app):
    app.tol_var.set("cero")
    app._guard(app.solve_instant)
    app.tol_var.set("1e-10")
    assert app.messages and "Tolerancia" in app.messages[-1]
