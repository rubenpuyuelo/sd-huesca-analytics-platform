"""Team evolution dashboard: 5-match rolling NPxG/NPxGA + cumulative Pts vs xPts."""

from __future__ import annotations

from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np

from src.config import DB_PATH, HUESCA_TEAM_ID
from src.viz.theme import (
    ACCENT_GOLD,
    ACCENT_GREEN,
    ACCENT_RED,
    BG_DARK,
    BG_PANEL,
    HUESCA_BLUE_BRIGHT,
    HUESCA_GARNET_BRIGHT,
    OUTPUTS_VIZ_DIR,
    PITCH_LINE,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    add_header_and_footer,
    apply_huesca_theme,
    ensure_viz_dir,
)


def plot_team_trends(
    team_id: int = HUESCA_TEAM_ID,
    output_path: Path | None = None,
    db_path: Path = DB_PATH,
) -> Path:
    """Render 2-panel seasonal evolution: rolling-5 NPxG/NPxGA (top) and cumulative Pts vs xPts (bottom)."""
    apply_huesca_theme()

    with duckdb.connect(str(db_path), read_only=True) as con:
        df = con.execute(
            """
            SELECT round_number, match_date, team_name, opp_team_name, is_home,
                   gf, ga, pts, xpts, npxg, npxga, rolling_5_npxg, rolling_5_npxga
            FROM v_team_match_wide
            WHERE team_id = ?
            ORDER BY match_date, round_number, match_id
            """,
            [team_id],
        ).df()

    if df.empty:
        raise ValueError(f"No matches found for team_id={team_id}.")

    df = df.copy()
    df["cum_pts"] = df["pts"].cumsum()
    df["cum_xpts"] = df["xpts"].cumsum()
    x = np.arange(1, len(df) + 1)
    team_name = str(df.iloc[0]["team_name"])

    # Build concise 3-line match labels so 16 matchdays have generous horizontal breathing room
    x_labels = []
    for row in df.itertuples(index=False):
        venue_tag = "C" if row.is_home else "F"
        short_opp = (
            str(row.opp_team_name)
            .replace("Real ", "R.")
            .replace("Atlético ", "At.")
            .replace("Juventud ", "Juv.")
            .replace("Gimnàstic de Tarragona", "Nàstic")
            .replace("Villarreal B U23", "Vill. B")
            .replace("Rayo Majadahonda", "Rayo M.")
            .replace("UE Sant Andreu", "S. Andreu")
            .replace("CDA Águilas FC", "Águilas")
            .replace("AD Alcorcón", "Alcorcón")
            .replace("CD Teruel", "Teruel")
            .replace("CE Europa", "Europa")
            .replace("UD Ibiza", "Ibiza")
            .replace("Algeciras CF", "Algecir.")
        )
        if len(short_opp) > 9:
            short_opp = short_opp[:8] + "."
        x_labels.append(f"J{int(row.round_number)} ({venue_tag})\n{short_opp}")

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(14.0, 9.2),
        sharex=True,
        facecolor=BG_DARK,
        gridspec_kw={"height_ratios": [1.05, 1.0], "hspace": 0.16},
    )
    fig.subplots_adjust(left=0.065, right=0.95, top=0.86, bottom=0.115)

    # --- TOP PANEL: Rolling 5-match NPxG vs NPxGA ---
    ax1.set_facecolor(BG_PANEL)
    r_npxg = df["rolling_5_npxg"].to_numpy(dtype=float)
    r_npxga = df["rolling_5_npxga"].to_numpy(dtype=float)

    ax1.plot(x, r_npxg, color=HUESCA_BLUE_BRIGHT, lw=2.6, marker="o", ms=5.5, label="NPxG (media móvil 5J)", zorder=4)
    ax1.plot(x, r_npxga, color=HUESCA_GARNET_BRIGHT, lw=2.6, marker="o", ms=5.5, label="NPxGA (media móvil 5J)", zorder=4)

    ax1.fill_between(
        x,
        r_npxg,
        r_npxga,
        where=(r_npxg >= r_npxga),
        interpolate=True,
        color=ACCENT_GREEN,
        alpha=0.22,
        label="Saldo NPxGD positivo",
        zorder=2,
    )
    ax1.fill_between(
        x,
        r_npxg,
        r_npxga,
        where=(r_npxg < r_npxga),
        interpolate=True,
        color=ACCENT_RED,
        alpha=0.22,
        label="Saldo NPxGD negativo",
        zorder=2,
    )

    ax1.set_ylabel("NPxG / partido (media 5J)", fontsize=10.5, fontweight="bold", color=TEXT_PRIMARY)
    ax1.set_title("Tendencia de Juego sin Penaltis: NPxG vs. NPxGA (media móvil 5 jornadas)", fontsize=11.5, fontweight="bold", color=TEXT_PRIMARY, loc="left", pad=8)
    ax1.grid(True, axis="y")
    ax1.set_ylim(0.0, max(float(np.max(r_npxg)), float(np.max(r_npxga))) * 1.22)

    leg1 = ax1.legend(loc="upper left", ncol=4, frameon=True, facecolor=BG_DARK, edgecolor=PITCH_LINE, fontsize=8.8)
    for txt in leg1.get_texts():
        txt.set_color(TEXT_PRIMARY)

    # --- BOTTOM PANEL: Cumulative Actual Pts vs xPts (HOME vs AWAY markers) ---
    ax2.set_facecolor(BG_PANEL)
    cum_pts = df["cum_pts"].to_numpy(dtype=float)
    cum_xpts = df["cum_xpts"].to_numpy(dtype=float)
    is_home = df["is_home"].to_numpy(dtype=bool)

    ax2.plot(x, cum_xpts, color=ACCENT_GOLD, lw=2.4, ls="--", label="xPts acumulados (Monte Carlo 10k)", zorder=3)
    ax2.plot(x, cum_pts, color=TEXT_PRIMARY, lw=2.4, label="Puntos reales acumulados", zorder=4)

    # Distinguish Home vs Away on actual points curve
    ax2.scatter(
        x[is_home],
        cum_pts[is_home],
        s=68,
        color=HUESCA_BLUE_BRIGHT,
        edgecolors=TEXT_PRIMARY,
        linewidth=1.3,
        marker="o",
        zorder=5,
        label="Partido en Casa (C)",
    )
    ax2.scatter(
        x[~is_home],
        cum_pts[~is_home],
        s=68,
        color=HUESCA_GARNET_BRIGHT,
        edgecolors=TEXT_PRIMARY,
        linewidth=1.3,
        marker="D",
        zorder=5,
        label="Partido Fuera (F)",
    )

    # End-of-season value annotations
    ax2.annotate(
        f"{int(cum_pts[-1])} pts",
        xy=(x[-1], cum_pts[-1]),
        xytext=(8, -4),
        textcoords="offset points",
        color=TEXT_PRIMARY,
        fontsize=10,
        fontweight="bold",
        va="center",
    )
    ax2.annotate(
        f"{cum_xpts[-1]:.1f} xPts",
        xy=(x[-1], cum_xpts[-1]),
        xytext=(8, 8),
        textcoords="offset points",
        color=ACCENT_GOLD,
        fontsize=10,
        fontweight="bold",
        va="center",
    )

    ax2.set_ylabel("Puntos acumulados", fontsize=10.5, fontweight="bold", color=TEXT_PRIMARY)
    ax2.set_title("Rendimiento Real vs. Esperado: Puntos Reales vs. xPts Acumulados (Casa / Fuera)", fontsize=11.5, fontweight="bold", color=TEXT_PRIMARY, loc="left", pad=8)
    ax2.grid(True, axis="y")
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=7.6, color=TEXT_SECONDARY)
    ax2.set_xlim(0.5, len(df) + 1.15)
    ax2.set_ylim(0, max(float(cum_pts[-1]), float(cum_xpts[-1])) * 1.18)

    leg2 = ax2.legend(loc="upper left", ncol=4, frameon=True, facecolor=BG_DARK, edgecolor=PITCH_LINE, fontsize=8.8)
    for txt in leg2.get_texts():
        txt.set_color(TEXT_PRIMARY)

    for ax in (ax1, ax2):
        for spine in ax.spines.values():
            spine.set_color(PITCH_LINE)
            spine.set_linewidth(0.9)

    title = f"{team_name} — Evolución Táctica y Rendimiento (J1–J{int(df['round_number'].max())})"
    subtitle = (
        f"Primera Federación Grupo 2 (26/27) | Saldo actual: {int(cum_pts[-1])} pts vs. {cum_xpts[-1]:.2f} xPts "
        f"({cum_pts[-1] - cum_xpts[-1]:+.2f}) | NPxG total: {df['npxg'].sum():.2f} vs. NPxGA: {df['npxga'].sum():.2f}"
    )
    add_header_and_footer(fig, title=title, subtitle=subtitle)

    ensure_viz_dir()
    if output_path is None:
        slug = team_name.lower().replace(" ", "_")
        output_path = OUTPUTS_VIZ_DIR / f"trends_{slug}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path
