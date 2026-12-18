"""Combined vertical half-pitch shotmap + frontal goal-mouth xG/xGOT visualization."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import duckdb
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mplsoccer import VerticalPitch

from src.config import DB_PATH, HUESCA_TEAM_ID
from src.viz.theme import (
    ACCENT_GOLD,
    ACCENT_GREEN,
    ACCENT_ORANGE,
    ACCENT_SLATE,
    BG_DARK,
    BG_PANEL,
    HUESCA_BLUE_BRIGHT,
    HUESCA_GARNET_BRIGHT,
    OUTPUTS_VIZ_DIR,
    PITCH_COLOR,
    PITCH_LINE,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    add_header_and_footer,
    apply_huesca_theme,
    ensure_viz_dir,
)

# Verified SofaScore goal-mouth coordinates (in frontal x_goal = 100 - goal_mouth_y space)
GOAL_LEFT_POST = 45.2
GOAL_RIGHT_POST = 54.8
GOAL_CROSSBAR = 36.0


def _load_shots(
    db_path: Path,
    team_id: int | None = HUESCA_TEAM_ID,
    mode: Literal["for", "against"] = "for",
    player_name: str | None = None,
    player_id: int | None = None,
) -> tuple[pd.DataFrame, str, str]:
    """Load non-own-goal shots from DuckDB for a team (for/against) or a single player."""
    with duckdb.connect(str(db_path), read_only=True) as con:
        if player_id is not None or player_name is not None:
            if player_id is not None:
                p_meta = con.execute(
                    "SELECT player_id, player_name, team_name, minutes_played FROM v_player_season_p90 WHERE player_id = ?",
                    [player_id],
                ).fetchone()
            else:
                p_meta = con.execute(
                    "SELECT player_id, player_name, team_name, minutes_played FROM v_player_season_p90 WHERE LOWER(player_name) = LOWER(?)",
                    [player_name],
                ).fetchone()
            if not p_meta:
                raise ValueError(f"Player not found: {player_id or player_name}")
            pid, pname, tname, mins = p_meta
            df = con.execute(
                """
                SELECT s.*
                FROM shots s
                WHERE s.player_id = ?
                  AND NOT COALESCE(s.is_own_goal, FALSE)
                """,
                [pid],
            ).df()
            title = f"{pname} — Mapa de Tiros y Portería (xG / xGOT)"
            subtitle = f"{tname} | Primera Federación Grupo 2 (J1–J16) | {int(mins)} min jugados"
            return df, title, subtitle

        if team_id is None:
            raise ValueError("Either team_id or player_id/player_name must be provided.")

        t_meta = con.execute(
            "SELECT name FROM dim_teams_g2 WHERE team_id = ?",
            [team_id],
        ).fetchone()
        team_name = t_meta[0] if t_meta else f"Team {team_id}"

        if mode == "for":
            df = con.execute(
                """
                SELECT s.*
                FROM shots s
                WHERE s.team_id = ?
                  AND NOT COALESCE(s.is_own_goal, FALSE)
                """,
                [team_id],
            ).df()
            title = f"{team_name} — Mapa de Tiros a Favor (xG / xGOT)"
            subtitle = "Primera Federación Grupo 2 (J1–J16) | Todos los remates generados (excl. goles en propia)"
        else:
            df = con.execute(
                """
                SELECT s.*
                FROM shots s
                JOIN matches m ON m.match_id = s.match_id
                WHERE (m.home_team_id = ? OR m.away_team_id = ?)
                  AND s.team_id != ?
                  AND NOT COALESCE(s.is_own_goal, FALSE)
                """,
                [team_id, team_id, team_id],
            ).df()
            title = f"{team_name} — Mapa de Tiros Recibidos (xGA / xGOTA)"
            subtitle = "Primera Federación Grupo 2 (J1–J16) | Todos los remates concedidos (excl. goles en propia)"

        return df, title, subtitle


def _draw_goal_frame(ax: plt.Axes) -> None:
    """Draw a clean frontal view of the goal frame (posts at 45.2–54.8, crossbar at 36.0)."""
    ax.set_facecolor(PITCH_COLOR)
    ax.set_xlim(40.5, 59.5)
    ax.set_ylim(-1.5, 52.0)

    # Pitch turf line
    ax.axhline(0.0, color=PITCH_LINE, linewidth=1.8, zorder=1)
    ax.fill_between([40.5, 59.5], -1.5, 0.0, color="#0C1726", zorder=0)

    # Subtle net background inside the goal
    net_rect = patches.Rectangle(
        (GOAL_LEFT_POST, 0.0),
        GOAL_RIGHT_POST - GOAL_LEFT_POST,
        GOAL_CROSSBAR,
        facecolor="#16243B",
        edgecolor="none",
        alpha=0.55,
        zorder=1,
    )
    ax.add_patch(net_rect)

    # Net grid lines
    for gx in np.linspace(GOAL_LEFT_POST, GOAL_RIGHT_POST, 11):
        ax.plot([gx, gx], [0, GOAL_CROSSBAR], color=PITCH_LINE, lw=0.5, alpha=0.4, zorder=2)
    for gz in np.linspace(0, GOAL_CROSSBAR, 7):
        ax.plot([GOAL_LEFT_POST, GOAL_RIGHT_POST], [gz, gz], color=PITCH_LINE, lw=0.5, alpha=0.4, zorder=2)

    # Goalposts & crossbar
    ax.plot(
        [GOAL_LEFT_POST, GOAL_LEFT_POST, GOAL_RIGHT_POST, GOAL_RIGHT_POST],
        [0.0, GOAL_CROSSBAR, GOAL_CROSSBAR, 0.0],
        color=TEXT_PRIMARY,
        linewidth=3.2,
        solid_capstyle="round",
        zorder=3,
    )

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(PITCH_LINE)
        spine.set_linewidth(0.8)


def plot_shotmap_and_goal(
    output_path: Path | None = None,
    db_path: Path = DB_PATH,
    team_id: int | None = HUESCA_TEAM_ID,
    mode: Literal["for", "against"] = "for",
    player_name: str | None = None,
    player_id: int | None = None,
) -> Path:
    """Render combined half-pitch shotmap + frontal goal-mouth view and save as PNG."""
    apply_huesca_theme()
    df, title, subtitle = _load_shots(
        db_path=db_path,
        team_id=team_id,
        mode=mode,
        player_name=player_name,
        player_id=player_id,
    )
    if df.empty:
        raise ValueError("No shots found for the requested filter.")

    # Verified SofaScore -> Opta coordinate transforms
    df = df.copy()
    df["x_opta"] = 100.0 - df["x"].astype(float)
    df["y_opta"] = 100.0 - df["y"].astype(float)
    df["x_goal"] = 100.0 - df["goal_mouth_y"].astype(float)
    df["z_goal"] = df["goal_mouth_z"].astype(float)
    df["xg_clean"] = df["xg"].fillna(0.0).astype(float)
    df["xgot_clean"] = df["xgot"].fillna(0.0).astype(float)
    df["is_pen"] = df["situation"].fillna("") == "penalty"

    # Summary KPIs
    n_shots = len(df)
    n_goals = int(df["is_goal"].sum())
    n_pens = int(df["is_pen"].sum())
    n_pen_goals = int((df["is_pen"] & df["is_goal"]).sum())
    total_xg = float(df["xg_clean"].sum())
    npxg = float(df.loc[~df["is_pen"], "xg_clean"].sum())
    total_xgot = float(df["xgot_clean"].sum())
    xg_per_shot = total_xg / n_shots if n_shots else 0.0

    fig = plt.figure(figsize=(14.5, 8.2), facecolor=BG_DARK)
    gs = gridspec.GridSpec(
        2,
        2,
        width_ratios=[1.22, 1.0],
        height_ratios=[1.0, 0.28],
        left=0.04,
        right=0.96,
        top=0.86,
        bottom=0.07,
        wspace=0.14,
        hspace=0.14,
    )

    ax_pitch = fig.add_subplot(gs[:, 0])
    ax_goal = fig.add_subplot(gs[0, 1])
    ax_kpi = fig.add_subplot(gs[1, 1])

    # --- LEFT PANEL: Half-Pitch Shotmap ---
    pitch = VerticalPitch(
        pitch_type="opta",
        half=True,
        pitch_color=PITCH_COLOR,
        line_color=PITCH_LINE,
        linewidth=1.3,
        pad_bottom=2,
        pad_top=2,
        pad_left=2,
        pad_right=2,
    )
    pitch.draw(ax=ax_pitch)
    ax_pitch.set_title("Mapa de Remates (tamaño ∝ xG)", fontsize=11.5, fontweight="bold", color=TEXT_PRIMARY, pad=8)

    styles = [
        ("miss", "Fuera", TEXT_MUTED, "o", 0.38, 1.0, 4),
        ("block", "Bloqueado", ACCENT_SLATE, "s", 0.48, 1.0, 5),
        ("post", "Palo", ACCENT_ORANGE, "^", 0.85, 1.1, 6),
        ("save", "Parada", HUESCA_BLUE_BRIGHT, "o", 0.80, 1.1, 7),
        ("goal", "Gol", ACCENT_GREEN if mode == "for" else HUESCA_GARNET_BRIGHT, "o", 0.95, 1.4, 9),
    ]

    for stype, label, color, marker, alpha, lw, zord in styles:
        sub = df[(df["shot_type"] == stype) & (~df["is_pen"])]
        if not sub.empty:
            sizes = 35 + sub["xg_clean"] * 480
            edge = TEXT_PRIMARY if stype in ("goal", "post") else BG_DARK
            pitch.scatter(
                sub["x_opta"],
                sub["y_opta"],
                s=sizes,
                c=color,
                marker=marker,
                alpha=alpha,
                edgecolors=edge,
                linewidth=lw,
                zorder=zord,
                ax=ax_pitch,
                label=f"{label} ({len(sub)})",
            )

    # Penalties plotted distinctly as diamonds
    pens = df[df["is_pen"]]
    if not pens.empty:
        pen_colors = [
            (ACCENT_GREEN if mode == "for" else HUESCA_GARNET_BRIGHT) if g else ACCENT_GOLD
            for g in pens["is_goal"]
        ]
        # Slight horizontal jitter so overlapping penalties at (88.5, 50) remain countable
        rng = np.random.default_rng(7)
        jitter_y = rng.uniform(-1.3, 1.3, size=len(pens))
        pitch.scatter(
            pens["x_opta"],
            pens["y_opta"] + jitter_y,
            s=190,
            c=pen_colors,
            marker="D",
            alpha=0.95,
            edgecolors=ACCENT_GOLD,
            linewidth=1.8,
            zorder=10,
            ax=ax_pitch,
            label=f"Penalti ({n_pen_goals}/{n_pens})",
        )

    leg = ax_pitch.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=3,
        frameon=True,
        facecolor=BG_PANEL,
        edgecolor=PITCH_LINE,
        fontsize=8.5,
        markerscale=0.72,
    )
    for txt in leg.get_texts():
        txt.set_color(TEXT_PRIMARY)

    # --- TOP-RIGHT PANEL: Frontal Goal-Mouth View ---
    _draw_goal_frame(ax_goal)
    ax_goal.set_title(
        "Vista Frontal de Portería (tiros a puerta / palo, tamaño ∝ xGOT)",
        fontsize=11.0,
        fontweight="bold",
        color=TEXT_PRIMARY,
        pad=8,
    )

    on_frame = df[df["shot_type"].isin(["goal", "save", "post"]) & df["x_goal"].notna() & df["z_goal"].notna()]
    for stype, color, marker, alpha, zord in [
        ("post", ACCENT_ORANGE, "^", 0.85, 5),
        ("save", HUESCA_BLUE_BRIGHT, "o", 0.72, 6),
        ("goal", ACCENT_GREEN if mode == "for" else HUESCA_GARNET_BRIGHT, "o", 0.95, 8),
    ]:
        sub = on_frame[on_frame["shot_type"] == stype]
        if not sub.empty:
            val = np.where(sub["xgot_clean"] > 0, sub["xgot_clean"], sub["xg_clean"])
            sizes = 40 + val * 420
            edge = TEXT_PRIMARY if stype == "goal" else BG_DARK
            ax_goal.scatter(
                sub["x_goal"],
                sub["z_goal"],
                s=sizes,
                c=color,
                marker=marker,
                alpha=alpha,
                edgecolors=edge,
                linewidth=1.2,
                zorder=zord,
            )

    ax_goal.text(
        GOAL_LEFT_POST,
        GOAL_CROSSBAR + 2.5,
        "Poste izq.",
        color=TEXT_MUTED,
        fontsize=8,
        ha="center",
    )
    ax_goal.text(
        GOAL_RIGHT_POST,
        GOAL_CROSSBAR + 2.5,
        "Poste der.",
        color=TEXT_MUTED,
        fontsize=8,
        ha="center",
    )

    # --- BOTTOM-RIGHT PANEL: KPI Cards ---
    ax_kpi.set_facecolor(BG_PANEL)
    ax_kpi.set_xticks([])
    ax_kpi.set_yticks([])
    for spine in ax_kpi.spines.values():
        spine.set_color(PITCH_LINE)
        spine.set_linewidth(0.9)

    kpis = [
        ("TIROS", f"{n_shots}"),
        ("GOLES", f"{n_goals}"),
        ("xG", f"{total_xg:.2f}"),
        ("NPxG", f"{npxg:.2f}"),
        ("xGOT", f"{total_xgot:.2f}"),
        ("xG / TIRO", f"{xg_per_shot:.3f}"),
    ]
    xs = np.linspace(0.08, 0.92, len(kpis))
    for x_pos, (k_lbl, k_val) in zip(xs, kpis):
        ax_kpi.text(x_pos, 0.64, k_val, fontsize=14, fontweight="bold", color=TEXT_PRIMARY, ha="center", va="center", transform=ax_kpi.transAxes)
        ax_kpi.text(x_pos, 0.25, k_lbl, fontsize=8.2, color=TEXT_SECONDARY, ha="center", va="center", transform=ax_kpi.transAxes)

    add_header_and_footer(fig, title=title, subtitle=subtitle)

    ensure_viz_dir()
    if output_path is None:
        slug = (player_name or f"team_{team_id}_{mode}").lower().replace(" ", "_")
        output_path = OUTPUTS_VIZ_DIR / f"shotmap_{slug}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path
