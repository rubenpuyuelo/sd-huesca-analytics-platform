"""Tactical player heatmap (smooth KDE + zone distribution) on Opta pitch."""

from __future__ import annotations

from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from mplsoccer import Pitch

from src.config import DB_PATH, HUESCA_TEAM_ID
from src.viz.theme import (
    ACCENT_GOLD,
    BG_DARK,
    BG_PANEL,
    HUESCA_BLUE,
    HUESCA_BLUE_BRIGHT,
    HUESCA_GARNET,
    HUESCA_GARNET_BRIGHT,
    OUTPUTS_VIZ_DIR,
    PITCH_COLOR,
    PITCH_LINE,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    add_header_and_footer,
    apply_huesca_theme,
    ensure_viz_dir,
)

HUESCA_HEAT_CMAP = LinearSegmentedColormap.from_list(
    "huesca_heat",
    [PITCH_COLOR, HUESCA_BLUE, HUESCA_BLUE_BRIGHT, HUESCA_GARNET, HUESCA_GARNET_BRIGHT, ACCENT_GOLD],
)


def plot_player_heatmap(
    player_name: str,
    match_id: int | None = None,
    output_path: Path | None = None,
    db_path: Path = DB_PATH,
    team_id: int = HUESCA_TEAM_ID,
) -> Path:
    """Render smooth KDE + 6x4 tactical zone grid heatmap for a player (season or single match)."""
    apply_huesca_theme()

    with duckdb.connect(str(db_path), read_only=True) as con:
        p_meta = con.execute(
            """
            SELECT p.player_id, p.player_name, p.team_name, r.tactical_role,
                   p.matches_played, p.minutes_played
            FROM v_player_season_p90 p
            LEFT JOIN player_tactical_roles r ON r.player_id = p.player_id
            WHERE LOWER(p.player_name) = LOWER(?) AND p.team_id = ?
            """,
            [player_name, team_id],
        ).fetchone()
        if not p_meta:
            raise ValueError(f"Player '{player_name}' not found for team_id={team_id}.")
        pid, pname, tname, role, pj, mins = p_meta

        if match_id is not None:
            hm_df = con.execute(
                "SELECT x, y FROM heatmaps WHERE player_id = ? AND match_id = ?",
                [pid, match_id],
            ).df()
            m_info = con.execute(
                """
                SELECT m.round_number, th.name, ta.name, m.home_score, m.away_score
                FROM matches m
                JOIN dim_teams_g2 th ON th.team_id = m.home_team_id
                JOIN dim_teams_g2 ta ON ta.team_id = m.away_team_id
                WHERE m.match_id = ?
                """,
                [match_id],
            ).fetchone()
            scope_str = (
                f"J{m_info[0]}: {m_info[1]} {m_info[3]}-{m_info[4]} {m_info[2]}"
                if m_info
                else f"Partido {match_id}"
            )
        else:
            hm_df = con.execute(
                "SELECT x, y FROM heatmaps WHERE player_id = ?",
                [pid],
            ).df()
            scope_str = f"Temporada J1–J16 ({int(pj)} PJ | {int(mins)} min)"

    if hm_df.empty:
        raise ValueError(f"No heatmap points found for {pname} (match_id={match_id}).")

    # Verified direct Opta orientation: x (0 own -> 100 opp), y (100 left flank -> 0 right flank)
    x = hm_df["x"].astype(float).to_numpy()
    y = hm_df["y"].astype(float).to_numpy()

    fig, ax = plt.subplots(figsize=(12.2, 8.0), facecolor=BG_DARK)
    fig.subplots_adjust(left=0.04, right=0.96, top=0.86, bottom=0.10)

    pitch = Pitch(
        pitch_type="opta",
        pitch_color=PITCH_COLOR,
        line_color=PITCH_LINE,
        linewidth=1.4,
        line_zorder=4,
    )
    pitch.draw(ax=ax)

    # Smooth KDE layer
    pitch.kdeplot(
        x,
        y,
        ax=ax,
        fill=True,
        levels=70,
        thresh=0.06,
        cmap=HUESCA_HEAT_CMAP,
        alpha=0.88,
        zorder=2,
    )

    # Subtle 6x4 tactical zone grid + % of actions in top zones
    bin_stat = pitch.bin_statistic(x, y, statistic="count", bins=(6, 4), normalize=True)
    # Draw subtle zone lines
    for gx in np.linspace(0, 100, 7)[1:-1]:
        ax.plot([gx, gx], [0, 100], color=TEXT_SECONDARY, lw=0.6, ls=":", alpha=0.35, zorder=3)
    for gy in np.linspace(0, 100, 5)[1:-1]:
        ax.plot([0, 100], [gy, gy], color=TEXT_SECONDARY, lw=0.6, ls=":", alpha=0.35, zorder=3)

    # Annotate zone percentages where >= 6%
    stat_grid = bin_stat["statistic"]
    cx_grid = bin_stat["cx"]
    cy_grid = bin_stat["cy"]
    for r_idx in range(stat_grid.shape[0]):
        for c_idx in range(stat_grid.shape[1]):
            pct = stat_grid[r_idx, c_idx] * 100.0
            if pct >= 6.0:
                ax.text(
                    cx_grid[r_idx, c_idx],
                    cy_grid[r_idx, c_idx],
                    f"{pct:.0f}%",
                    color=TEXT_PRIMARY,
                    fontsize=8.5,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    alpha=0.85,
                    zorder=5,
                )

    # Average position marker
    avg_x, avg_y = float(np.mean(x)), float(np.mean(y))
    ax.scatter(
        [avg_x],
        [avg_y],
        s=150,
        color=TEXT_PRIMARY,
        edgecolors=HUESCA_GARNET,
        linewidth=2.4,
        zorder=6,
        label=f"Posición media ({avg_x:.1f}, {avg_y:.1f})",
    )

    # Clear attack direction arrow below pitch
    ax.annotate(
        "",
        xy=(68, -5.5),
        xytext=(32, -5.5),
        arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.5", color=ACCENT_GOLD, lw=2.2),
        annotation_clip=False,
    )
    ax.text(
        50,
        -9.5,
        "DIRECCIÓN DE ATAQUE",
        color=ACCENT_GOLD,
        fontsize=9.5,
        fontweight="bold",
        ha="center",
        va="center",
    )

    leg = ax.legend(
        loc="upper right",
        frameon=True,
        facecolor=BG_PANEL,
        edgecolor=PITCH_LINE,
        fontsize=9.0,
    )
    for txt in leg.get_texts():
        txt.set_color(TEXT_PRIMARY)

    title = f"{pname} ({role or '?'}) — Mapa de Calor Táctico"
    subtitle = f"{tname} | {scope_str} | {len(hm_df):,} acciones registradas (KDE + zonas 6×4)".replace(",", ".")
    add_header_and_footer(fig, title=title, subtitle=subtitle)

    ensure_viz_dir()
    if output_path is None:
        slug = pname.lower().replace(" ", "_")
        suffix = f"_m{match_id}" if match_id is not None else "_season"
        output_path = OUTPUTS_VIZ_DIR / f"heatmap_{slug}{suffix}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path
