"""Estilo y funciones de graficación compartidas por la GUI y los experimentos.

Paleta categórica validada (orden fijo): azul, naranja, aguamarina, amarillo.
Rampa secuencial azul para magnitudes (utilización de arcos). Rejilla y ejes
en líneas finas y tenues; las series se rotulan directamente.
"""

from __future__ import annotations

import numpy as np
from matplotlib import colors as mcolors
from matplotlib.lines import Line2D

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ_CMAP = mcolors.LinearSegmentedColormap.from_list("azul", SEQ)
ROAD_COLORS = {"urbana": SERIES[0], "periferica": SERIES[1]}
ROAD_LABELS = {"urbana": "Urbana", "periferica": "Periférica"}
METHOD_COLORS = {"Jacobi": SERIES[0], "Gauss-Seidel": SERIES[1], "SOR": SERIES[2], "Gradiente conjugado": SERIES[3]}
METHOD_STYLES = {"Jacobi": "-", "Gauss-Seidel": "--", "SOR": "-.", "Gradiente conjugado": ":"}
LABEL_OFFSETS = {"YAN": (-25, 3), "CER": (-4, -14), "MIR": (6, 3), "ASA": (4, 6), "CAY": (2, 7), "HUN": (-27, -3),
                 "JLB": (6, 4), "CCO": (8, 5), "SAC": (6, 2), "TIA": (7, -10), "SOC": (6, -4), "CHA": (-6, -13)}

RC = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "axes.titlecolor": INK,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "grid.linestyle": "-",
    "xtick.color": INK2,
    "ytick.color": INK2,
    "lines.linewidth": 1.6,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 200,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def style_axes(ax):
    """Aplica el estilo sobrio: sin bordes superior/derecho, rejilla fina."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK2, length=3, width=0.6)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    return ax


def draw_network(ax, net, flows=None, potentials=None, show_labels=True, closed_arcs=(), title=None,
                 flow_scale=None, util_max=None, colorbar_fig=None, label_potentials=False):
    """Dibuja la red: arcos por tipo de vía o, si hay flujos, por utilización |f|/Q.

    Parámetros
    ----------
    flows : arreglo por arco activo de ``net`` (t/h, con signo u→v) o None.
    potentials : dict nodo → costo marginal (S/ por t) para rotular.
    closed_arcs : arcos cerrados a dibujar en gris discontinuo.
    """
    pos = {n.id: (n.x, n.y) for n in net.nodes}
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(False)
    allarcs = getattr(net, "all_arcs", net.arcs)
    for a in allarcs:
        if a.id in set(closed_arcs) or a.id in set(getattr(net, "closed_arcs", ())):
            (x1, y1), (x2, y2) = pos[a.u], pos[a.v]
            ax.plot([x1, x2], [y1, y2], color=AXIS, lw=1.2, ls=(0, (3, 2)), zorder=1)
    handles = []
    if flows is None:
        for a in net.arcs:
            (x1, y1), (x2, y2) = pos[a.u], pos[a.v]
            ax.plot([x1, x2], [y1, y2], color=ROAD_COLORS[a.road_type], lw=2.0, solid_capstyle="round", zorder=2)
        handles = [Line2D([0], [0], color=ROAD_COLORS[k], lw=2.0, label=f"Vía {ROAD_LABELS[k].lower()}")
                   for k in ROAD_COLORS]
    else:
        flows = np.asarray(flows, float)
        util = np.array([abs(f) / a.capacity for f, a in zip(flows, net.arcs)])
        umax = util_max or max(float(util.max()), 1e-9)
        fmax = flow_scale or max(float(np.abs(flows).max()), 1e-9)
        norm = mcolors.Normalize(0.0, umax)
        for f, u, a in zip(flows, util, net.arcs):
            (x1, y1), (x2, y2) = pos[a.u], pos[a.v]
            lw = 0.8 + 6.0 * abs(f) / fmax
            col = SEQ_CMAP(norm(u))
            ax.plot([x1, x2], [y1, y2], color=col, lw=lw, solid_capstyle="round", zorder=2)
            if abs(f) > 0.02 * fmax:
                sx, sy = (x1, y1) if f >= 0 else (x2, y2)
                ex, ey = (x2, y2) if f >= 0 else (x1, y1)
                mx, my = 0.5 * (sx + ex), 0.5 * (sy + ey)
                dx, dy = ex - sx, ey - sy
                L = np.hypot(dx, dy)
                ax.annotate("", xy=(mx + 0.18 * dx / L, my + 0.18 * dy / L), xytext=(mx - 0.18 * dx / L, my - 0.18 * dy / L),
                            arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, mutation_scale=9), zorder=3)
        if colorbar_fig is not None:
            from matplotlib.cm import ScalarMappable
            mappable = ScalarMappable(norm=norm, cmap=SEQ_CMAP)
            cb = colorbar_fig.colorbar(mappable, ax=ax, fraction=0.035, pad=0.01)
            cb.set_label("Utilización |f|/Q", color=INK2)
            cb.outline.set_visible(False)
            cb.ax.tick_params(colors=INK2, labelsize=7)
    depots = set(net.depots)
    for n in net.nodes:
        x, y = pos[n.id]
        if n.id in depots:
            ax.scatter([x], [y], marker="s", s=110, color=INK, zorder=5, edgecolors="white", linewidths=1.5)
        else:
            ax.scatter([x], [y], marker="o", s=30 + 6 * n.weight, color="white", edgecolors=INK, linewidths=1.2,
                       zorder=5)
        if show_labels:
            txt = n.id
            if label_potentials and potentials is not None and n.id in potentials:
                txt += f"\n{potentials[n.id]:.0f}"
            off = LABEL_OFFSETS.get(n.id, (5, 4))
            ax.annotate(txt, (x, y), xytext=off, textcoords="offset points", fontsize=7, color=INK, zorder=6,
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))
    handles.append(Line2D([0], [0], marker="s", color="w", markerfacecolor=INK, markersize=8, label="Depósito"))
    handles.append(Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=INK,
                          markersize=7, label="Zona (tamaño ∝ demanda)"))
    if closed_arcs or getattr(net, "closed_arcs", ()):
        handles.append(Line2D([0], [0], color=AXIS, lw=1.2, ls=(0, (3, 2)), label="Arco cerrado"))
    ax.legend(handles=handles, loc="lower left", fontsize=7)
    if title:
        ax.set_title(title, loc="left")
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - 1.2, max(xs) + 1.9)
    ax.set_ylim(min(ys) - 1.6, max(ys) + 1.0)


def label_line_end(ax, x, y, text, color=INK, dx=4, dy=0):
    """Rótulo directo al final de una serie (texto en tinta, no en el color de la serie)."""
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, color=INK,
                va="center")
