"""SD Huesca corporate dark tactical theme and matplotlib helpers."""

from __future__ import annotations

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt

from src.config import PROJECT_ROOT

OUTPUTS_VIZ_DIR = PROJECT_ROOT / "outputs" / "viz"

# SD Huesca corporate + tactical dark palette
HUESCA_BLUE = "#004D98"
HUESCA_BLUE_BRIGHT = "#2B7DE9"
HUESCA_GARNET = "#A50044"
HUESCA_GARNET_BRIGHT = "#E0316C"

BG_DARK = "#0B1220"
BG_PANEL = "#121C2E"
PITCH_COLOR = "#0F1A2B"
PITCH_LINE = "#3B4D6B"
GRID_COLOR = "#22304A"

TEXT_PRIMARY = "#F3F6FC"
TEXT_SECONDARY = "#9FB0CC"
TEXT_MUTED = "#6D7F9E"

ACCENT_GOLD = "#F5B700"
ACCENT_GREEN = "#2ECC71"
ACCENT_RED = "#E74C3C"
ACCENT_CYAN = "#38BDF8"
ACCENT_ORANGE = "#F97316"
ACCENT_SLATE = "#94A3B8"

# 3 tactical block colors for Pizza Plots
PIZZA_BLOCK_COLORS = {
    "attack": HUESCA_GARNET_BRIGHT,     # Ataque / Finalización
    "progression": HUESCA_BLUE_BRIGHT,  # Progresión / Pase / Creación
    "defense": ACCENT_GOLD,             # Defensa PAdj / Duelos / Portería
}


def ensure_viz_dir(out_dir: Path = OUTPUTS_VIZ_DIR) -> Path:
    """Create outputs/viz directory if needed and return it."""
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def apply_huesca_theme() -> None:
    """Configure matplotlib rcParams for a clean, dark SD Huesca analytical style."""
    mpl.rcParams.update(
        {
            "figure.facecolor": BG_DARK,
            "axes.facecolor": BG_PANEL,
            "axes.edgecolor": PITCH_LINE,
            "axes.labelcolor": TEXT_PRIMARY,
            "text.color": TEXT_PRIMARY,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "grid.color": GRID_COLOR,
            "grid.linestyle": "--",
            "grid.alpha": 0.45,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial"],
            "savefig.facecolor": BG_DARK,
            "savefig.edgecolor": BG_DARK,
            "savefig.dpi": 220,
        }
    )


def add_header_and_footer(
    fig: plt.Figure,
    title: str,
    subtitle: str,
    footer_left: str = "SD Huesca Scouting & Analytics | Primera Federación Grupo 2 (26/27)",
    footer_right: str = "Datos: Opta / SofaScore | DuckDB + mplsoccer",
    title_y: float = 0.965,
    subtitle_y: float = 0.922,
) -> None:
    """Add consistent title, subtitle, accent rule, and attribution footer."""
    fig.text(
        0.04,
        title_y,
        title,
        fontsize=17,
        fontweight="bold",
        color=TEXT_PRIMARY,
        ha="left",
        va="top",
    )
    fig.text(
        0.04,
        subtitle_y,
        subtitle,
        fontsize=10.5,
        color=TEXT_SECONDARY,
        ha="left",
        va="top",
    )
    fig.text(
        0.04,
        0.018,
        footer_left,
        fontsize=8.5,
        color=TEXT_MUTED,
        ha="left",
        va="bottom",
    )
    fig.text(
        0.96,
        0.018,
        footer_right,
        fontsize=8.5,
        color=TEXT_MUTED,
        ha="right",
        va="bottom",
    )
