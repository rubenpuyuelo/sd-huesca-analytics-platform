"""Match-center tactical figures: momentum + incidents curve and full-pitch match shotmap."""

from __future__ import annotations

from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
from mplsoccer import Pitch

from src.config import DB_PATH, HUESCA_TEAM_ID
from src.viz.theme import (
    ACCENT_GOLD,
    ACCENT_GREEN,
    ACCENT_RED,
    BG_DARK,
    BG_PANEL,
    HUESCA_BLUE_BRIGHT,
    HUESCA_GARNET_BRIGHT,
    PITCH_COLOR,
    PITCH_LINE,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    apply_huesca_theme,
)


def build_momentum_figure(match_id: int, db_path: Path = DB_PATH) -> plt.Figure:
    """Build match momentum curve with goals and red cards annotated from `incidents`."""
    apply_huesca_theme()

    with duckdb.connect(str(db_path), read_only=True) as con:
        m = con.execute(
            """
            SELECT m.round_number, m.match_date, m.home_team_id, m.away_team_id,
                   th.name AS home_name, ta.name AS away_name, m.home_score, m.away_score
            FROM matches m
            JOIN dim_teams_g2 th ON th.team_id = m.home_team_id
            JOIN dim_teams_g2 ta ON ta.team_id = m.away_team_id
            WHERE m.match_id = ?
            """,
            [match_id],
        ).fetchone()
        mom_df = con.execute(
            "SELECT minute, value FROM match_momentum WHERE match_id = ? ORDER BY minute",
            [match_id],
        ).df()
        inc_df = con.execute(
            """
            SELECT i.incident_type, i.incident_class, i.time, i.added_time, i.is_home,
                   dp.short_name AS player_name
            FROM incidents i
            LEFT JOIN dim_players dp ON dp.player_id = i.player_id
            WHERE i.match_id = ?
              AND (i.incident_type = 'goal' OR (i.incident_type = 'card' AND i.incident_class IN ('red', 'yellowRed')))
            ORDER BY i.time, i.added_time
            """,
            [match_id],
        ).df()

    if not m or mom_df.empty:
        raise ValueError(f"Momentum data not found for match_id={match_id}.")

    rnd, mdate, home_id, away_id, home_name, away_name, h_sc, a_sc = m
    home_color = HUESCA_BLUE_BRIGHT if home_id == HUESCA_TEAM_ID else "#64748B"
    away_color = HUESCA_GARNET_BRIGHT if away_id == HUESCA_TEAM_ID else "#94A3B8"
    if home_id == HUESCA_TEAM_ID:
        away_color = HUESCA_GARNET_BRIGHT
    elif away_id == HUESCA_TEAM_ID:
        home_color = "#64748B"
        away_color = HUESCA_BLUE_BRIGHT

    fig, ax = plt.subplots(figsize=(12.5, 4.2), facecolor=BG_DARK)
    ax.set_facecolor(BG_PANEL)

    mins = mom_df["minute"].to_numpy(dtype=float)
    vals = mom_df["value"].to_numpy(dtype=float)

    ax.axhline(0, color=PITCH_LINE, lw=1.2, zorder=2)
    ax.axvline(45, color=PITCH_LINE, lw=1.0, ls="--", alpha=0.7, zorder=2)

    ax.fill_between(mins, 0, vals, where=(vals >= 0), interpolate=True, color=home_color, alpha=0.65, label=f"{home_name} (Local)")
    ax.fill_between(mins, 0, vals, where=(vals < 0), interpolate=True, color=away_color, alpha=0.65, label=f"{away_name} (Visitante)")
    ax.plot(mins, vals, color=TEXT_PRIMARY, lw=0.8, alpha=0.5)

    max_abs = max(100.0, float(np.max(np.abs(vals))) * 1.18)
    ax.set_ylim(-max_abs, max_abs)
    ax.set_xlim(0, max(92.0, float(np.max(mins)) + 1.5))

    # Mark goals & red cards
    for row in inc_df.itertuples(index=False):
        t = float(row.time or 0)
        y_sign = 1.0 if row.is_home else -1.0
        if row.incident_type == "goal":
            y_pos = y_sign * max_abs * 0.80
            ax.axvline(t, color=ACCENT_GOLD, lw=1.0, ls=":", alpha=0.7, zorder=3)
            ax.scatter([t], [y_pos], s=85, color=ACCENT_GOLD, edgecolors=BG_DARK, lw=1.2, zorder=5)
            lbl = f"⚽ {int(t)}' {row.player_name or ''}".strip()
            ax.text(t + 0.8, y_pos, lbl, color=ACCENT_GOLD, fontsize=8.0, fontweight="bold", va="center", ha="left", zorder=6)
        else:
            y_pos = y_sign * max_abs * 0.62
            ax.scatter([t], [y_pos], s=70, marker="s", color=ACCENT_RED, edgecolors=TEXT_PRIMARY, lw=1.0, zorder=5)
            lbl = f"🟥 {int(t)}' {row.player_name or ''}".strip()
            ax.text(t + 0.8, y_pos, lbl, color=ACCENT_RED, fontsize=7.8, fontweight="bold", va="center", ha="left", zorder=6)

    ax.set_xlabel("Minuto", fontsize=9.5, color=TEXT_SECONDARY)
    ax.set_ylabel("Momentum", fontsize=9.5, color=TEXT_SECONDARY)
    ax.set_title(
        f"J{rnd} ({mdate}) — {home_name} {h_sc}-{a_sc} {away_name} | Momentum e Incidencias Clave",
        fontsize=11.5,
        fontweight="bold",
        color=TEXT_PRIMARY,
        loc="left",
        pad=10,
    )
    ax.grid(True, axis="x", alpha=0.25)
    leg = ax.legend(loc="upper right", frameon=True, facecolor=BG_DARK, edgecolor=PITCH_LINE, fontsize=8.5)
    for txt in leg.get_texts():
        txt.set_color(TEXT_PRIMARY)

    for spine in ax.spines.values():
        spine.set_color(PITCH_LINE)

    fig.tight_layout()
    return fig


def build_match_shotmap_figure(match_id: int, db_path: Path = DB_PATH) -> plt.Figure:
    """Build full-pitch match shotmap with home attacking right (x->100) and away attacking left (x->0)."""
    apply_huesca_theme()

    with duckdb.connect(str(db_path), read_only=True) as con:
        m = con.execute(
            """
            SELECT m.home_team_id, m.away_team_id, th.name, ta.name, m.home_score, m.away_score
            FROM matches m
            JOIN dim_teams_g2 th ON th.team_id = m.home_team_id
            JOIN dim_teams_g2 ta ON ta.team_id = m.away_team_id
            WHERE m.match_id = ?
            """,
            [match_id],
        ).fetchone()
        df = con.execute(
            """
            SELECT s.*, dp.short_name AS player_name
            FROM shots s
            LEFT JOIN dim_players dp ON dp.player_id = s.player_id
            WHERE s.match_id = ? AND NOT COALESCE(s.is_own_goal, FALSE)
            """,
            [match_id],
        ).df()

    if not m:
        raise ValueError(f"Match {match_id} not found.")

    home_id, away_id, home_name, away_name, h_sc, a_sc = m
    home_color = HUESCA_BLUE_BRIGHT if home_id == HUESCA_TEAM_ID else HUESCA_GARNET_BRIGHT
    away_color = HUESCA_BLUE_BRIGHT if away_id == HUESCA_TEAM_ID else HUESCA_GARNET_BRIGHT

    fig, ax = plt.subplots(figsize=(11.5, 6.8), facecolor=BG_DARK)
    pitch = Pitch(pitch_type="opta", pitch_color=PITCH_COLOR, line_color=PITCH_LINE, linewidth=1.3)
    pitch.draw(ax=ax)

    if not df.empty:
        df = df.copy()
        df["xg_clean"] = df["xg"].fillna(0.0).astype(float)
        # Home attacks right -> x_opta = 100 - x, y_opta = 100 - y
        # Away attacks left  -> x_opta = x, y_opta = y
        df["plot_x"] = np.where(df["is_home"], 100.0 - df["x"], df["x"])
        df["plot_y"] = np.where(df["is_home"], 100.0 - df["y"], df["y"])

        for is_h, team_lbl, color in ((True, home_name, home_color), (False, away_name, away_color)):
            sub = df[df["is_home"] == is_h]
            if sub.empty:
                continue
            non_g = sub[~sub["is_goal"]]
            goals = sub[sub["is_goal"]]
            if not non_g.empty:
                pitch.scatter(
                    non_g["plot_x"],
                    non_g["plot_y"],
                    s=45 + non_g["xg_clean"] * 450,
                    c=color,
                    alpha=0.55,
                    edgecolors=BG_DARK,
                    lw=1.0,
                    zorder=4,
                    ax=ax,
                    label=f"{team_lbl} ({len(sub)} tiros | {sub['xg_clean'].sum():.2f} xG)",
                )
            if not goals.empty:
                pitch.scatter(
                    goals["plot_x"],
                    goals["plot_y"],
                    s=95 + goals["xg_clean"] * 500,
                    c=ACCENT_GOLD if (is_h and home_id == HUESCA_TEAM_ID) or ((not is_h) and away_id == HUESCA_TEAM_ID) else ACCENT_GREEN,
                    marker="*",
                    edgecolors=TEXT_PRIMARY,
                    lw=1.0,
                    zorder=6,
                    ax=ax,
                    label=f"Gol {team_lbl} ({len(goals)})" if non_g.empty else None,
                )

    ax.text(25, 102, f"← {away_name} ataca izquierda", color=away_color, fontsize=9.5, fontweight="bold", ha="center")
    ax.text(75, 102, f"{home_name} ataca derecha →", color=home_color, fontsize=9.5, fontweight="bold", ha="center")

    leg = ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.04), ncol=2, frameon=True, facecolor=BG_PANEL, edgecolor=PITCH_LINE, fontsize=9.0)
    for txt in leg.get_texts():
        txt.set_color(TEXT_PRIMARY)

    ax.set_title(f"Mapa de Tiros del Partido: {home_name} {h_sc}-{a_sc} {away_name}", fontsize=11.5, fontweight="bold", color=TEXT_PRIMARY, pad=18)
    fig.tight_layout()
    return fig


def build_stint_momentum_figure(
    match_id: int,
    min_in: float | None,
    min_out: float | None,
    entity_label: str,
    db_path: Path = DB_PATH,
) -> plt.Figure:
    """Build Huesca-oriented match momentum curve highlighting the exact [min_in, min_out] stint ON pitch."""
    apply_huesca_theme()

    with duckdb.connect(str(db_path), read_only=True) as con:
        m = con.execute(
            """
            SELECT m.round_number, m.match_date, m.home_team_id, m.away_team_id,
                   th.name AS home_name, ta.name AS away_name, m.home_score, m.away_score
            FROM matches m
            JOIN dim_teams_g2 th ON th.team_id = m.home_team_id
            JOIN dim_teams_g2 ta ON ta.team_id = m.away_team_id
            WHERE m.match_id = ?
            """,
            [match_id],
        ).fetchone()
        mom_df = con.execute(
            "SELECT minute, value FROM match_momentum WHERE match_id = ? ORDER BY minute",
            [match_id],
        ).df()
        inc_df = con.execute(
            """
            SELECT i.incident_type, i.incident_class, i.time, i.added_time, i.is_home,
                   dp.short_name AS player_name
            FROM incidents i
            LEFT JOIN dim_players dp ON dp.player_id = i.player_id
            WHERE i.match_id = ?
              AND (i.incident_type = 'goal' OR (i.incident_type = 'card' AND i.incident_class IN ('red', 'yellowRed')))
            ORDER BY i.time, i.added_time
            """,
            [match_id],
        ).df()

    rnd, mdate, home_id, away_id, home_name, away_name, h_sc, a_sc = m
    huesca_is_home = home_id == HUESCA_TEAM_ID
    opp_name = away_name if huesca_is_home else home_name

    fig, ax = plt.subplots(figsize=(12.2, 4.3), facecolor=BG_DARK)
    ax.set_facecolor(BG_PANEL)

    mins = mom_df["minute"].to_numpy(dtype=float)
    # Orient so POSITIVE = Huesca dominance, NEGATIVE = Opponent dominance
    vals = mom_df["value"].to_numpy(dtype=float)
    if not huesca_is_home:
        vals = -vals

    max_abs = max(100.0, float(np.max(np.abs(vals))) * 1.22)
    max_min = max(92.0, float(np.max(mins)) + 1.5)

    # Shaded stint band where player/duo was ON the pitch
    if min_in is not None and min_out is not None and min_out > min_in:
        ax.axvspan(
            min_in,
            min_out if min_out < 90 else max_min,
            color=ACCENT_GOLD,
            alpha=0.13,
            zorder=1,
            label=f"{entity_label} EN EL CAMPO ({int(min_in)}'–{int(min_out)}')",
        )
        if min_in > 0:
            ax.axvline(min_in, color=ACCENT_GREEN, lw=2.0, ls="--", zorder=4)
            ax.text(min_in + 0.7, max_abs * 0.90, f"⬆ ENTRÓ ({int(min_in)}')", color=ACCENT_GREEN, fontsize=8.8, fontweight="bold", va="top", zorder=6)
        if min_out < 90:
            ax.axvline(min_out, color=ACCENT_RED, lw=2.0, ls="--", zorder=4)
            ax.text(min_out + 0.7, max_abs * 0.90, f"⬇ SALIÓ ({int(min_out)}')", color=ACCENT_RED, fontsize=8.8, fontweight="bold", va="top", zorder=6)

    ax.axhline(0, color=PITCH_LINE, lw=1.2, zorder=2)
    ax.axvline(45, color=PITCH_LINE, lw=1.0, ls=":", alpha=0.7, zorder=2)

    ax.fill_between(mins, 0, vals, where=(vals >= 0), interpolate=True, color=HUESCA_BLUE_BRIGHT, alpha=0.72, label="Dominio SD Huesca", zorder=3)
    ax.fill_between(mins, 0, vals, where=(vals < 0), interpolate=True, color=HUESCA_GARNET_BRIGHT, alpha=0.68, label=f"Dominio {opp_name}", zorder=3)
    ax.plot(mins, vals, color=TEXT_PRIMARY, lw=0.7, alpha=0.45, zorder=3)

    for row in inc_df.itertuples(index=False):
        t = float(row.time or 0)
        is_huesca_evt = bool(row.is_home) if huesca_is_home else (not bool(row.is_home))
        y_sign = 1.0 if is_huesca_evt else -1.0
        if row.incident_type == "goal":
            y_pos = y_sign * max_abs * 0.68
            ax.scatter([t], [y_pos], s=85, color=ACCENT_GOLD, edgecolors=BG_DARK, lw=1.2, zorder=6)
            ax.text(t + 0.8, y_pos, f"⚽ {int(t)}' {row.player_name or ''}".strip(), color=ACCENT_GOLD, fontsize=8.0, fontweight="bold", va="center", zorder=7)
        else:
            y_pos = y_sign * max_abs * 0.52
            ax.scatter([t], [y_pos], s=70, marker="s", color=ACCENT_RED, edgecolors=TEXT_PRIMARY, lw=1.0, zorder=6)
            ax.text(t + 0.8, y_pos, f"🟥 {int(t)}' {row.player_name or ''}".strip(), color=ACCENT_RED, fontsize=7.8, fontweight="bold", va="center", zorder=7)

    ax.set_ylim(-max_abs, max_abs)
    ax.set_xlim(0, max_min)
    ax.set_xlabel("Minuto del partido", fontsize=9.5, color=TEXT_SECONDARY)
    ax.set_ylabel("Momentum (+ Huesca / − Rival)", fontsize=9.5, color=TEXT_SECONDARY)
    stint_txt = f"EN EL CAMPO {int(min_in)}'–{int(min_out)}'" if (min_in is not None and min_out is not None and min_out > min_in) else "NO JUGÓ ESTE PARTIDO"
    ax.set_title(
        f"J{rnd} ({'Casa' if huesca_is_home else 'Fuera'}) — {home_name} {h_sc}-{a_sc} {away_name} | {entity_label}: {stint_txt}",
        fontsize=11.0,
        fontweight="bold",
        color=TEXT_PRIMARY,
        loc="left",
        pad=10,
    )
    ax.grid(True, axis="x", alpha=0.22)
    leg = ax.legend(loc="lower right", frameon=True, facecolor=BG_DARK, edgecolor=PITCH_LINE, fontsize=8.2, ncol=3)
    for txt in leg.get_texts():
        txt.set_color(TEXT_PRIMARY)
    for spine in ax.spines.values():
        spine.set_color(PITCH_LINE)

    fig.tight_layout()
    return fig

