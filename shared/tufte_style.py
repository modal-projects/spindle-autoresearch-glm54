"""Shared Edward Tufte matplotlib style for all GLM-5.4 dogfooding figures."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt

TUFTE_COLORS = {
    "bg": "#fffff8",
    "text": "#111111",
    "text_secondary": "#444444",
    "text_tertiary": "#595959",
    "axis": "#aaaaaa",
    "grid": "#e6e6de",
    "default": "#595959",
    "muted": "#767676",
    "blue": "#35618f",
    "orange": "#b85d00",
    "red": "#b53335",
    "teal": "#2f746f",
    "highlight": "#a82424",
}

TUFTE_RC = {
    "font.family": "serif",
    "font.serif": ["Palatino", "Palatino Linotype", "Georgia", "DejaVu Serif"],
    "font.size": 11.5,
    "figure.facecolor": TUFTE_COLORS["bg"],
    "figure.figsize": (9.0, 5.8),
    "figure.dpi": 160,
    "axes.facecolor": TUFTE_COLORS["bg"],
    "axes.edgecolor": TUFTE_COLORS["axis"],
    "axes.linewidth": 0.6,
    "axes.labelcolor": TUFTE_COLORS["text_secondary"],
    "axes.labelsize": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "normal",
    "axes.titlepad": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "xtick.color": TUFTE_COLORS["text_secondary"],
    "ytick.color": TUFTE_COLORS["text_secondary"],
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.6,
    "lines.markersize": 5.0,
    "legend.frameon": False,
    "savefig.facecolor": TUFTE_COLORS["bg"],
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.25,
}


def apply_tufte_style() -> None:
    """Apply canonical Tufte rcParams globally."""
    mpl.rcParams.update(TUFTE_RC)


def range_frame(
    ax: plt.Axes,
    x_bounds: tuple[float, float] | None = None,
    y_bounds: tuple[float, float] | None = None,
    *,
    show_bottom: bool = True,
    show_left: bool = True,
) -> plt.Axes:
    """Apply Tufte range-frame spines spanning only the data range."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(show_bottom)
    ax.spines["left"].set_visible(show_left)
    if show_bottom and x_bounds is not None:
        ax.spines["bottom"].set_bounds(x_bounds[0], x_bounds[1])
    if show_left and y_bounds is not None:
        ax.spines["left"].set_bounds(y_bounds[0], y_bounds[1])
    ax.tick_params(direction="in", length=3.5, width=0.6)
    return ax


def set_tufte_title(
    fig: plt.Figure,
    title: str,
    subtitle: str,
    *,
    x: float = 0.06,
    y_title: float = 0.96,
    y_subtitle: float = 0.905,
) -> None:
    """Place a left-aligned serif finding title and muted subtitle."""
    fig.text(
        x,
        y_title,
        title,
        fontsize=15.5,
        fontfamily="serif",
        color=TUFTE_COLORS["text"],
        va="top",
        ha="left",
    )
    fig.text(
        x,
        y_subtitle,
        subtitle,
        fontsize=11.0,
        fontfamily="serif",
        color=TUFTE_COLORS["text_secondary"],
        va="top",
        ha="left",
    )


def direct_label(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    *,
    color: str | None = None,
    dx: float = 7.0,
    dy: float = 0.0,
    ha: str = "left",
    va: str = "center",
    fontsize: float = 10.5,
    italic: bool = False,
) -> None:
    """Directly label a data series endpoint or point with zero legend box."""
    ax.annotate(
        text,
        xy=(x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=fontsize,
        fontfamily="serif",
        fontstyle="italic" if italic else "normal",
        color=color or TUFTE_COLORS["text"],
        ha=ha,
        va=va,
    )


def add_source_note(fig: plt.Figure, text: str, *, x: float = 0.06, y: float = 0.01) -> None:
    """Add a quiet bottom-left source/method caption."""
    fig.text(
        x,
        y,
        text,
        fontsize=9.0,
        fontfamily="sans-serif",
        color=TUFTE_COLORS["text_tertiary"],
        va="bottom",
        ha="left",
    )


def save_figure(fig: plt.Figure, path: str) -> None:
    """Save a crisp Tufte figure to PNG and close it."""
    fig.savefig(path, dpi=160, facecolor=TUFTE_COLORS["bg"], bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def horizontal_light_grid(ax: plt.Axes, values: Sequence[float] | None = None) -> None:
    """Optional ultra-faint horizontal reference gridlines (<= 0.12 opacity)."""
    if values is not None:
        for v in values:
            ax.axhline(v, color=TUFTE_COLORS["text"], alpha=0.08, linewidth=0.5, zorder=0)
    else:
        ax.yaxis.grid(True, color=TUFTE_COLORS["text"], alpha=0.08, linewidth=0.5)
        ax.set_axisbelow(True)
