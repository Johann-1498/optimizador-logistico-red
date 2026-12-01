import numpy as np
import pytest

from src.models.network import Arc, Network, NetworkError, Node


def small_net(r1=2.0, r2=3.0):
    nodes = [Node("D", "Depósito", 0, 0, "deposito"), Node("A", "A", 1, 0, "zona", 1),
             Node("B", "B", 2, 0, "zona", 1)]
    arcs = [Arc("a1", "D", "A", r1, 1.0, "urbana"), Arc("a2", "A", "B", r2, 1.0, "urbana")]
    return Network(nodes, arcs, kappa=1.0)


def test_serie_solucion_analitica():
    net = small_net(2.0, 3.0)
    sol = net.solve(np.array([0.0, 4.0]), net.base_resistance, method="cg", tol=1e-14)
    assert sol.potentials == pytest.approx([8.0, 20.0])
    assert sol.flows == pytest.approx([4.0, 4.0])
    assert sol.cost == pytest.approx(0.5 * (2 * 16 + 3 * 16))


def test_paralelo_reparte_inverso_a_la_resistencia():
    nodes = [Node("D", "D", 0, 0, "deposito"), Node("A", "A", 1, 0, "zona", 1)]
    arcs = [Arc("x", "D", "A", 1.0, 1.0, "urbana"), Arc("y", "D", "A", 3.0, 1.0, "periferica")]
    net = Network(nodes, arcs, kappa=1.0)
    sol = net.solve(np.array([8.0]), net.base_resistance, method="sor", omega=1.0, tol=1e-14)
    assert sol.flows == pytest.approx([6.0, 2.0])


@pytest.mark.parametrize("t", [7.0, 10.0, 13.5, 18.3])
def test_conservacion_dualidad_y_salida_del_deposito(optimizer, t):
    sol = optimizer.solve_at(t)
    net = optimizer.base
    assert net.conservation_residual(sol) < 1e-8
    assert sol.duality_gap < 1e-8
    assert sum(sol.depot_output.values()) == pytest.approx(sol.demand.sum(), rel=1e-9)
    assert np.all(sol.potentials > 0)


def test_optimalidad_frente_a_circulaciones(optimizer):
    sol = optimizer.solve_at(18.3)
    net = optimizer.base
    idx = {a.id: k for k, a in enumerate(net.arcs)}
    c = np.zeros(len(net.arcs))
    c[idx["E15"]], c[idx["E16"]], c[idx["E14"]] = 1.0, 1.0, -1.0
    r = sol.resistances
    assert abs(float(np.dot(r * sol.flows, c))) < 1e-7
    for eps in (-0.3, -0.01, 0.01, 0.3):
        f = sol.flows + eps * c
        assert 0.5 * np.dot(r, f * f) > sol.cost


def test_escala_cuadratica_con_la_demanda(optimizer):
    net = optimizer.base
    r = optimizer.resistances(net, 12.0)
    d = optimizer.demand.rates(net.unknowns, 12.0)
    s1 = net.solve(d, r, method="cg", tol=1e-13)
    s2 = net.solve(1.7 * d, r, method="cg", tol=1e-13)
    assert s2.cost == pytest.approx(1.7 ** 2 * s1.cost, rel=1e-10)


def test_monotonia_de_rayleigh(optimizer):
    net = optimizer.base
    r = optimizer.resistances(net, 9.0)
    d = optimizer.demand.rates(net.unknowns, 9.0)
    base = net.solve(d, r, method="cg", tol=1e-13).cost
    rng = np.random.default_rng(0)
    for _ in range(10):
        r2 = r * (1.0 + rng.random(r.size))
        assert net.solve(d, r2, method="cg", tol=1e-13).cost >= base - 1e-9
    closed = net.variant(closed_arcs=("E17",))
    d_c = optimizer.demand.rates(closed.unknowns, 9.0)
    assert closed.solve(d_c, optimizer.resistances(closed, 9.0), method="cg", tol=1e-13).cost > base
    dep = net.variant(extra_depots=("CER",))
    d_d = optimizer.demand.rates(dep.unknowns, 9.0)
    assert dep.solve(d_d, optimizer.resistances(dep, 9.0), method="cg", tol=1e-13).cost < base


def test_red_desconectada_se_detecta(case):
    net = case.network()
    with pytest.raises(NetworkError, match="Characato"):
        net.variant(closed_arcs=("E09", "E10"))


def test_matriz_es_spd_y_dominante(optimizer):
    net = optimizer.base
    A = net.assemble(optimizer.resistances(net, 8.0))
    assert A.is_symmetric()
    assert A.diagonal_dominance() == "debil"
    eig = np.linalg.eigvalsh(A.to_dense())
    assert eig.min() > 0


@pytest.mark.parametrize("bad", [
    lambda n, a: (n + [Node("A", "otra", 0, 0, "zona")], a),
    lambda n, a: (n, a + [Arc("z", "A", "X", 1.0, 1.0, "urbana")]),
    lambda n, a: (n, [Arc("z", "D", "A", -1.0, 1.0, "urbana")]),
    lambda n, a: (n, [Arc("z", "D", "A", 1.0, 0.0, "urbana")]),
    lambda n, a: (n, [Arc("z", "A", "A", 1.0, 1.0, "urbana")]),
    lambda n, a: (n, [Arc("z", "D", "A", 1.0, 1.0, "autopista")]),
    lambda n, a: ([Node("A", "A", 0, 0, "zona"), Node("B", "B", 0, 0, "zona")],
                  [Arc("z", "A", "B", 1.0, 1.0, "urbana")]),
])
def test_datos_de_red_invalidos(bad):
    nodes = [Node("D", "D", 0, 0, "deposito"), Node("A", "A", 1, 0, "zona", 1)]
    arcs = [Arc("a", "D", "A", 1.0, 1.0, "urbana")]
    n, a = bad(nodes, arcs)
    with pytest.raises(NetworkError):
        Network(n, a)


def test_demanda_negativa_rechazada():
    net = small_net()
    with pytest.raises(ValueError):
        net.solve(np.array([1.0, -1.0]), net.base_resistance)
