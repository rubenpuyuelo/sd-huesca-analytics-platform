"""High-resolution broadcast-ready matplotlib charts for the SD Huesca TV PowerPoint deck."""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import DB_PATH, HUESCA_TEAM_ID
from src.viz.pizza_plots import build_comparison_pizza_figure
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
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    apply_huesca_theme,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

TV_CHARTS_DIR = OUTPUTS_VIZ_DIR / "tv_deck"


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, facecolor=BG_DARK)
    plt.close(fig)
    return path


def chart_simple_vs_xg(con: duckdb.DuckDBPyConnection, out_dir: Path) -> Path:
    """Slide 2: Tiros/p vs xG/p colored by % outside-box shots across all 20 teams."""
    apply_huesca_theme()
    df = con.execute(
        """
        SELECT team_id, team_name,
               AVG(shots) AS tiros_p,
               AVG(xg) AS xg_p,
               AVG(shots_outside_box) * 100.0 / NULLIF(AVG(shots_inside_box) + AVG(shots_outside_box), 0) AS pct_out
        FROM v_team_match_wide
        GROUP BY team_id, team_name
        """
    ).df()

    fig, ax = plt.subplots(figsize=(9.5, 5.8), facecolor=BG_DARK)
    ax.set_facecolor(BG_PANEL)

    sc = ax.scatter(
        df["tiros_p"],
        df["xg_p"],
        c=df["pct_out"],
        cmap="RdYlGn_r",
        s=np.where(df["team_id"] == HUESCA_TEAM_ID, 240, 120),
        edgecolors=np.where(df["team_id"] == HUESCA_TEAM_ID, "#FFFFFF", BG_DARK),
        linewidths=np.where(df["team_id"] == HUESCA_TEAM_ID, 2.4, 0.9),
        zorder=4,
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02, shrink=0.85)
    cbar.set_label("% de tiros desde FUERA del área", color=TEXT_SECONDARY, fontsize=9.5)
    cbar.ax.yaxis.set_tick_params(color=TEXT_SECONDARY)
    plt.setp(cbar.ax.get_yticklabels(), color=TEXT_SECONDARY, fontsize=8.5)

    ax.axvline(df["tiros_p"].median(), color=PITCH_LINE, ls="--", lw=1.1, zorder=2)
    ax.axhline(df["xg_p"].median(), color=PITCH_LINE, ls="--", lw=1.1, zorder=2)

    for r in df.itertuples(index=False):
        is_h = r.team_id == HUESCA_TEAM_ID
        short = r.team_name.replace("Real Madrid Castilla U21", "Castilla").replace("Gimnàstic de Tarragona", "Nàstic").replace("Juventud Torremolinos CF", "Torremolinos").replace("Rayo Majadahonda", "Rayo M.").replace("Atlético Madrileño", "At. Madrileño").replace("Villarreal B U23", "Villarreal B")
        ax.annotate(
            short,
            (r.tiros_p, r.xg_p),
            xytext=(0, 8 if not is_h else 11),
            textcoords="offset points",
            ha="center",
            fontsize=8.8 if is_h else 7.6,
            fontweight="bold" if is_h else "normal",
            color="#FFFFFF" if is_h else TEXT_SECONDARY,
            zorder=6 if is_h else 5,
        )

    ax.set_xlabel("Dato Simple: Tiros totales por partido", fontsize=10.5, fontweight="bold", color=TEXT_PRIMARY)
    ax.set_ylabel("Dato Avanzado: xG (Goles Esperados) por partido", fontsize=10.5, fontweight="bold", color=TEXT_PRIMARY)
    ax.set_title("Tiros por Partido vs. Peligro Real (xG/p) — Grupo 2 (J1–J16)", fontsize=12.5, fontweight="bold", color=TEXT_PRIMARY, pad=10)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return _save(fig, out_dir / "tv_01_simple_vs_xg.png")


def chart_league_efficiency(con: duckdb.DuckDBPyConnection, out_dir: Path) -> Path:
    """Slide 3: NPxG/p vs NPxGA/p (inverted Y) efficiency map of Grupo 2."""
    apply_huesca_theme()
    df = con.execute(
        "SELECT team_id, team_name, npxg_pm, npxga_pm, pts, xpts FROM v_team_season_summary WHERE split = 'ALL'"
    ).df()

    fig, ax = plt.subplots(figsize=(9.5, 5.8), facecolor=BG_DARK)
    ax.set_facecolor(BG_PANEL)

    for r in df.itertuples(index=False):
        is_h = r.team_id == HUESCA_TEAM_ID
        col = HUESCA_GARNET_BRIGHT if is_h else HUESCA_BLUE_BRIGHT
        ax.scatter(
            r.npxg_pm,
            r.npxga_pm,
            s=260 if is_h else 110,
            color=col,
            alpha=1.0 if is_h else 0.72,
            edgecolors="#FFFFFF" if is_h else BG_DARK,
            linewidths=2.4 if is_h else 0.9,
            zorder=6 if is_h else 4,
        )
        short = r.team_name.replace("Real Madrid Castilla U21", "Castilla").replace("Gimnàstic de Tarragona", "Nàstic").replace("Juventud Torremolinos CF", "Torremolinos").replace("Rayo Majadahonda", "Rayo M.").replace("Atlético Madrileño", "At. Madrileño").replace("Villarreal B U23", "Villarreal B")
        ax.annotate(
            short,
            (r.npxg_pm, r.npxga_pm),
            xytext=(0, 9 if is_h else 7),
            textcoords="offset points",
            ha="center",
            fontsize=9.2 if is_h else 7.6,
            fontweight="bold" if is_h else "normal",
            color="#FFFFFF" if is_h else TEXT_SECONDARY,
            zorder=7 if is_h else 5,
        )

    ax.invert_yaxis()
    ax.axvline(df["npxg_pm"].mean(), color=PITCH_LINE, ls="--", lw=1.2)
    ax.axhline(df["npxga_pm"].mean(), color=PITCH_LINE, ls="--", lw=1.2)

    ax.text(0.98, 0.97, "ÉLITE (Ataca mucho, concede poco)", transform=ax.transAxes, ha="right", va="top", fontsize=8.8, fontweight="bold", color=ACCENT_GREEN)
    ax.text(0.02, 0.03, "ZONA PELIGRO (Genera poco, concede mucho)", transform=ax.transAxes, ha="left", va="bottom", fontsize=8.8, fontweight="bold", color=ACCENT_RED)

    ax.set_xlabel("Ataque: NPxG por partido (sin penaltis) →", fontsize=10.5, fontweight="bold", color=TEXT_PRIMARY)
    ax.set_ylabel("Defensa: NPxGA por partido (arriba = mejor defensa) →", fontsize=10.5, fontweight="bold", color=TEXT_PRIMARY)
    ax.set_title("Mapa de Eficiencia Real del Grupo 2 — NPxG vs. NPxGA por Partido", fontsize=12.5, fontweight="bold", color=TEXT_PRIMARY, pad=10)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return _save(fig, out_dir / "tv_02_league_efficiency.png")


def chart_playstyle_radar(con: duckdb.DuckDBPyConnection, out_dir: Path) -> Path:
    """Slide 4: 6-axis Tactical DNA radar — SD Huesca vs Real Zaragoza vs League Mean (50)."""
    apply_huesca_theme()
    df = con.execute(
        "SELECT * FROM v_team_playstyles WHERE team_name IN ('Huesca', 'Real Zaragoza')"
    ).df().set_index("team_name")

    axes = [
        ("idx_possession", "Posesión /\nPosicional"),
        ("idx_pressing", "Presión\nAlta"),
        ("idx_transitions", "Transiciones"),
        ("idx_directness", "Juego\nDirecto"),
        ("idx_set_piece", "Balón\nParado"),
        ("idx_def_solidity", "Solidez\nDefensiva"),
    ]
    labels = [a[1] for a in axes]
    N = len(labels)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    h_vals = [float(df.loc["Huesca", c]) for c, _ in axes] + [float(df.loc["Huesca", axes[0][0]])]
    z_vals = [float(df.loc["Real Zaragoza", c]) for c, _ in axes] + [float(df.loc["Real Zaragoza", axes[0][0]])]
    avg_vals = [50.0] * (N + 1)

    fig, ax = plt.subplots(figsize=(7.2, 6.2), subplot_kw=dict(polar=True), facecolor=BG_DARK)
    ax.set_facecolor(BG_PANEL)

    ax.plot(angles, avg_vals, color=TEXT_MUTED, lw=1.3, ls="--", label="Media Grupo 2 (50)")
    ax.plot(angles, z_vals, color=ACCENT_GOLD, lw=2.2, label="Real Zaragoza (Líder)")
    ax.fill(angles, z_vals, color=ACCENT_GOLD, alpha=0.14)
    ax.plot(angles, h_vals, color=HUESCA_GARNET_BRIGHT, lw=3.0, label="SD Huesca")
    ax.fill(angles, h_vals, color=HUESCA_GARNET_BRIGHT, alpha=0.28)

    ax.set_ylim(0, 100)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, color=TEXT_PRIMARY, fontsize=10, fontweight="bold")
    ax.tick_params(axis="x", pad=16)
    ax.set_yticks([25, 50, 75, 100])
    ax.set_yticklabels(["25", "50", "75", "100"], color=TEXT_MUTED, fontsize=8)
    ax.grid(color=PITCH_LINE, alpha=0.5)
    ax.spines["polar"].set_color(PITCH_LINE)

    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False, fontsize=9.5)
    for txt in leg.get_texts():
        txt.set_color(TEXT_PRIMARY)

    ax.set_title("ADN Táctico (Índices 0–100 en el Grupo 2)", fontsize=12.5, fontweight="bold", color=TEXT_PRIMARY, pad=18)
    fig.tight_layout()
    return _save(fig, out_dir / "tv_03_playstyle_radar.png")


def chart_home_away_situations(con: duckdb.DuckDBPyConnection, out_dir: Path) -> Path:
    """Slide 6: Home vs Away xG balance by shot situation for SD Huesca."""
    apply_huesca_theme()
    df = con.execute(
        "SELECT * FROM v_huesca_shot_situations WHERE venue IN ('HOME', 'AWAY')"
    ).df()
    order = ["Jugada abierta", "Balón parado", "Transición", "Penalti"]
    home_v = [float(df[(df["venue"] == "HOME") & (df["situation_group"] == s)]["xg_diff"].iloc[0]) for s in order]
    away_v = [float(df[(df["venue"] == "AWAY") & (df["situation_group"] == s)]["xg_diff"].iloc[0]) for s in order]

    x = np.arange(len(order))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9.2, 5.4), facecolor=BG_DARK)
    ax.set_facecolor(BG_PANEL)

    b1 = ax.bar(x - w / 2, home_v, w, color=HUESCA_BLUE_BRIGHT, label="En El Alcoraz (Casa)")
    b2 = ax.bar(x + w / 2, away_v, w, color=HUESCA_GARNET_BRIGHT, label="Fuera de Casa (Visitante)")
    ax.axhline(0, color=TEXT_SECONDARY, lw=1.2)

    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            va = "bottom" if v >= 0 else "top"
            off = 0.06 if v >= 0 else -0.06
            ax.text(bar.get_x() + bar.get_width() / 2, v + off, f"{v:+.2f}", ha="center", va=va, color=TEXT_PRIMARY, fontsize=9.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(order, fontsize=10.5, fontweight="bold", color=TEXT_PRIMARY)
    ax.set_ylabel("Saldo xG (Favor − Contra)", fontsize=10.5, fontweight="bold", color=TEXT_PRIMARY)
    ax.set_ylim(-2.1, 2.0)
    ax.set_title("SD Huesca: Saldo xG por Fase de Juego — Casa vs. Fuera (J1–J16)", fontsize=12.5, fontweight="bold", color=TEXT_PRIMARY, pad=10)
    ax.grid(True, axis="y", alpha=0.25)
    leg = ax.legend(loc="upper right", frameon=True, facecolor=BG_DARK, edgecolor=PITCH_LINE, fontsize=9.5)
    for txt in leg.get_texts():
        txt.set_color(TEXT_PRIMARY)
    fig.tight_layout()
    return _save(fig, out_dir / "tv_04_home_away_situations.png")


def chart_time_bands_and_gamestate(con: duckdb.DuckDBPyConnection, out_dir: Path) -> Path:
    """Slide 7: 2-panel chart — 15-min Time Bands (left) + Game State NPxG/NPxGA (right)."""
    apply_huesca_theme()
    tb = con.execute("SELECT * FROM v_huesca_time_bands").df()
    gs = con.execute("SELECT * FROM v_huesca_game_state").df()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 5.2), facecolor=BG_DARK, gridspec_kw={"width_ratios": [1.25, 1.0]})
    for ax in (ax1, ax2):
        ax.set_facecolor(BG_PANEL)

    # Left: Time bands NPxGD
    cols_tb = [ACCENT_GREEN if v >= 0 else ACCENT_RED for v in tb["npxgd"]]
    bars1 = ax1.bar(tb["time_band"], tb["npxgd"], color=cols_tb, width=0.58)
    ax1.axhline(0, color=TEXT_SECONDARY, lw=1.1)
    for b in bars1:
        v = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, v + (0.08 if v >= 0 else -0.10), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", color=TEXT_PRIMARY, fontsize=9.2, fontweight="bold")
    ax1.set_title("Saldo NPxGD por Franja de 15 Minutos", fontsize=11.5, fontweight="bold", color=TEXT_PRIMARY, pad=10)
    ax1.set_ylabel("NPxGD acumulado (J1–J16)", fontsize=9.5, color=TEXT_PRIMARY)
    ax1.set_ylim(-2.8, 1.3)
    ax1.grid(True, axis="y", alpha=0.25)

    # Right: Game State NPxG/90 vs NPxGA/90
    x = np.arange(len(gs))
    w = 0.35
    b_f = ax2.bar(x - w / 2, gs["npxg_p90"], w, color=HUESCA_BLUE_BRIGHT, label="NPxG / 90")
    b_a = ax2.bar(x + w / 2, gs["npxga_p90"], w, color=HUESCA_GARNET_BRIGHT, label="NPxGA / 90")
    for bars in (b_f, b_a):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center", va="bottom", color=TEXT_PRIMARY, fontsize=9.0, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{r.game_state}\n({r.pct_time:.0f}%)" for r in gs.itertuples(index=False)], fontsize=9.5, fontweight="bold", color=TEXT_PRIMARY)
    ax2.set_title("Rendimiento según Marcador (Game State)", fontsize=11.5, fontweight="bold", color=TEXT_PRIMARY, pad=10)
    ax2.set_ylabel("Por 90 minutos", fontsize=9.5, color=TEXT_PRIMARY)
    ax2.set_ylim(0, 2.0)
    ax2.grid(True, axis="y", alpha=0.25)
    leg = ax2.legend(loc="upper left", frameon=True, facecolor=BG_DARK, edgecolor=PITCH_LINE, fontsize=8.8)
    for txt in leg.get_texts():
        txt.set_color(TEXT_PRIMARY)

    fig.tight_layout()
    return _save(fig, out_dir / "tv_05_timebands_gamestate.png")


def chart_strikers_xgot(con: duckdb.DuckDBPyConnection, out_dir: Path) -> Path:
    """Slide 9: NPxG -> NPxGOT -> Actual Goals for the 4 SD Huesca strikers."""
    apply_huesca_theme()
    df = con.execute(
        """
        SELECT p.player_name, ROUND(p.npxg, 2) AS npxg, ROUND(p.np_xgot, 2) AS np_xgot, p.np_goals AS goals
        FROM v_player_season_p90 p
        JOIN player_tactical_roles r ON r.player_id = p.player_id
        WHERE p.team_id = ? AND r.tactical_role = 'ST'
        ORDER BY p.npxg DESC
        """,
        [HUESCA_TEAM_ID],
    ).df()

    x = np.arange(len(df))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9.5, 5.4), facecolor=BG_DARK)
    ax.set_facecolor(BG_PANEL)

    b1 = ax.bar(x - w, df["npxg"], w, color=HUESCA_BLUE_BRIGHT, label="1. NPxG (Ocasiones que tiene)")
    b2 = ax.bar(x, df["np_xgot"], w, color=ACCENT_GOLD, label="2. NPxGOT (Calidad de tiro a puerta)")
    b3 = ax.bar(x + w, df["goals"], w, color=ACCENT_GREEN, label="3. Goles reales (sin penalti)")

    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.2f}" if v != int(v) else f"{int(v)}", ha="center", va="bottom", color=TEXT_PRIMARY, fontsize=9.2, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(df["player_name"], fontsize=10.5, fontweight="bold", color=TEXT_PRIMARY)
    ax.set_ylabel("Goles / Goles Esperados (sin penaltis)", fontsize=10, fontweight="bold", color=TEXT_PRIMARY)
    ax.set_ylim(0, 3.7)
    ax.set_title("Delanteros SD Huesca: Ocasiones (NPxG) vs. Golpeo (NPxGOT) vs. Goles Reales", fontsize=12, fontweight="bold", color=TEXT_PRIMARY, pad=10)
    ax.grid(True, axis="y", alpha=0.25)
    leg = ax.legend(loc="upper right", frameon=True, facecolor=BG_DARK, edgecolor=PITCH_LINE, fontsize=9.0)
    for txt in leg.get_texts():
        txt.set_color(TEXT_PRIMARY)

    fig.tight_layout()
    return _save(fig, out_dir / "tv_06_strikers_xgot.png")


def chart_on_off_neutral(con: duckdb.DuckDBPyConnection, out_dir: Path) -> Path:
    """Slide 10: Diverging bar chart of True On/Off (11v11, NEUTRAL_CLOSE ±1 gol)."""
    apply_huesca_theme()
    df = con.execute(
        """
        SELECT player_name, tactical_role, delta_npxgd_p90, min_on, min_off
        FROM v_huesca_on_off_exact
        WHERE filter_mode = '11v11' AND score_scope = 'NEUTRAL_CLOSE' AND reliable_sample = TRUE
        ORDER BY delta_npxgd_p90 ASC
        """
    ).df()

    fig, ax = plt.subplots(figsize=(9.5, 5.8), facecolor=BG_DARK)
    ax.set_facecolor(BG_PANEL)

    cols = [ACCENT_GREEN if v >= 0 else ACCENT_RED for v in df["delta_npxgd_p90"]]
    labels = [f"{r.player_name} ({r.tactical_role})" for r in df.itertuples(index=False)]
    bars = ax.barh(labels, df["delta_npxgd_p90"], color=cols, height=0.64)
    ax.axvline(0, color=TEXT_PRIMARY, lw=1.2)

    for b in bars:
        v = b.get_width()
        ha = "left" if v >= 0 else "right"
        off = 0.025 if v >= 0 else -0.025
        ax.text(v + off, b.get_y() + b.get_height() / 2, f"{v:+.2f}", ha=ha, va="center", color=TEXT_PRIMARY, fontsize=8.8, fontweight="bold")

    max_abs = max(1.1, float(df["delta_npxgd_p90"].abs().max()) * 1.24)
    ax.set_xlim(-max_abs, max_abs)
    ax.set_xlabel("Δ NPxGD / 90 (Con el jugador ON menos sin él OFF)", fontsize=10, fontweight="bold", color=TEXT_PRIMARY)
    ax.set_title("Impacto Real ON vs. OFF — 11v11 en Marcador Neutro (±1 gol, ≥200' ON y OFF)", fontsize=11.8, fontweight="bold", color=TEXT_PRIMARY, pad=10)
    ax.grid(True, axis="x", alpha=0.25)
    fig.tight_layout()
    return _save(fig, out_dir / "tv_07_on_off_neutral.png")


def chart_scouting_comparison_pizza(con: duckdb.DuckDBPyConnection, out_dir: Path) -> Path:
    """Slide 12: Overlaid PyPizza comparing Víctor García (Huesca) vs Miguel Cuesta (Alcorcón, 88.9% sim)."""
    ids = con.execute(
        """
        SELECT source_player_id, similar_player_id
        FROM huesca_scouting_similarity
        WHERE source_player_name = 'Víctor García' AND similarity_rank = 1
        """
    ).fetchone()
    fig = build_comparison_pizza_figure(int(ids[0]), int(ids[1]), db_path=DB_PATH)
    return _save(fig, out_dir / "tv_08_scouting_comparison_pizza.png")


def generate_all_tv_charts(out_dir: Path = TV_CHARTS_DIR) -> dict[str, Path]:
    """Generate all broadcast-ready charts for the TV presentation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        paths = {
            "simple_vs_xg": chart_simple_vs_xg(con, out_dir),
            "league_efficiency": chart_league_efficiency(con, out_dir),
            "playstyle_radar": chart_playstyle_radar(con, out_dir),
            "home_away_situations": chart_home_away_situations(con, out_dir),
            "timebands_gamestate": chart_time_bands_and_gamestate(con, out_dir),
            "strikers_xgot": chart_strikers_xgot(con, out_dir),
            "on_off_neutral": chart_on_off_neutral(con, out_dir),
            "scouting_pizza": chart_scouting_comparison_pizza(con, out_dir),
        }
    for k, p in paths.items():
        logger.info("Generated TV chart %-22s -> %s", k, p.name)
    return paths


if __name__ == "__main__":
    generate_all_tv_charts()
