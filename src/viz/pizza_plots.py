"""Role-specific percentile Pizza Plots using mplsoccer.PyPizza and v_player_role_percentiles."""

from __future__ import annotations

from pathlib import Path

import duckdb
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from mplsoccer import PyPizza

from src.config import DB_PATH
from src.viz.theme import (
    BG_DARK,
    BG_PANEL,
    OUTPUTS_VIZ_DIR,
    PIZZA_BLOCK_COLORS,
    PITCH_LINE,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    add_header_and_footer,
    apply_huesca_theme,
    ensure_viz_dir,
)

# Role-specific metric definitions: (pct_column, Spanish label, block_key)
# Block keys: "attack", "progression", "defense"
ROLE_PIZZA_SPECS: dict[str, list[tuple[str, str, str]]] = {
    "GK": [
        ("pct_goals_prevented_p90", "Goles\nevitados/90", "defense"),
        ("pct_save_pct", "% Paradas", "defense"),
        ("pct_ball_recovery_padj_p90", "Recup.\nPAdj/90", "defense"),
        ("pct_aerial_won_p90", "Duelos\naéreos/90", "defense"),
        ("pct_accurate_pass_p90", "Pases\nprecisos/90", "progression"),
        ("pct_pass_acc_pct", "% Acierto\npase", "progression"),
        ("pct_acc_long_balls_p90", "Balones\nlargos/90", "progression"),
        ("pct_total_progression_p90", "Progresión\ntotal/90", "progression"),
        ("pct_xa_p90", "xA/90\n(salida)", "attack"),
        ("pct_avg_rating", "Rating\nmedio", "attack"),
    ],
    "CB": [
        ("pct_npxg_p90", "NPxG/90", "attack"),
        ("pct_shots_p90", "Tiros/90", "attack"),
        ("pct_accurate_pass_p90", "Pases\nprecisos/90", "progression"),
        ("pct_pass_acc_pct", "% Acierto\npase", "progression"),
        ("pct_acc_long_balls_p90", "Balones\nlargos/90", "progression"),
        ("pct_prog_carries_p90", "Conduc.\nprog./90", "progression"),
        ("pct_total_progression_p90", "Progresión\ntotal/90", "progression"),
        ("pct_won_tackle_padj_p90", "Entradas\ngan. PAdj", "defense"),
        ("pct_interception_won_padj_p90", "Intercep.\nPAdj/90", "defense"),
        ("pct_total_clearance_padj_p90", "Despejes\nPAdj/90", "defense"),
        ("pct_aerial_win_pct", "% Duelos\naéreos", "defense"),
        ("pct_duel_win_pct", "% Duelos\nganados", "defense"),
    ],
    "FB": [
        ("pct_npxg_p90", "NPxG/90", "attack"),
        ("pct_xa_p90", "xA/90", "attack"),
        ("pct_key_pass_p90", "Pases\nclave/90", "attack"),
        ("pct_acc_cross_p90", "Centros\nprec./90", "progression"),
        ("pct_acc_opp_half_passes_p90", "Pases campo\nrival/90", "progression"),
        ("pct_pass_acc_pct", "% Acierto\npase", "progression"),
        ("pct_prog_carries_p90", "Conduc.\nprog./90", "progression"),
        ("pct_total_progression_p90", "Progresión\ntotal/90", "progression"),
        ("pct_won_contest_p90", "Regates\ncomp./90", "progression"),
        ("pct_won_tackle_padj_p90", "Entradas\ngan. PAdj", "defense"),
        ("pct_interception_won_padj_p90", "Intercep.\nPAdj/90", "defense"),
        ("pct_ball_recovery_padj_p90", "Recup.\nPAdj/90", "defense"),
    ],
    "DM_CM": [
        ("pct_npxg_p90", "NPxG/90", "attack"),
        ("pct_xa_p90", "xA/90", "attack"),
        ("pct_key_pass_p90", "Pases\nclave/90", "attack"),
        ("pct_accurate_pass_p90", "Pases\nprecisos/90", "progression"),
        ("pct_pass_acc_pct", "% Acierto\npase", "progression"),
        ("pct_acc_opp_half_passes_p90", "Pases campo\nrival/90", "progression"),
        ("pct_prog_carries_p90", "Conduc.\nprog./90", "progression"),
        ("pct_total_progression_p90", "Progresión\ntotal/90", "progression"),
        ("pct_won_tackle_padj_p90", "Entradas\ngan. PAdj", "defense"),
        ("pct_interception_won_padj_p90", "Intercep.\nPAdj/90", "defense"),
        ("pct_ball_recovery_padj_p90", "Recup.\nPAdj/90", "defense"),
        ("pct_duel_win_pct", "% Duelos\nganados", "defense"),
    ],
    "AM_W": [
        ("pct_npxg_p90", "NPxG/90", "attack"),
        ("pct_shots_p90", "Tiros/90", "attack"),
        ("pct_xa_p90", "xA/90", "attack"),
        ("pct_key_pass_p90", "Pases\nclave/90", "attack"),
        ("pct_big_chance_created_p90", "Grandes\nocas./90", "attack"),
        ("pct_acc_opp_half_passes_p90", "Pases campo\nrival/90", "progression"),
        ("pct_prog_carries_p90", "Conduc.\nprog./90", "progression"),
        ("pct_total_progression_p90", "Progresión\ntotal/90", "progression"),
        ("pct_won_contest_p90", "Regates\ncomp./90", "progression"),
        ("pct_won_tackle_padj_p90", "Entradas\ngan. PAdj", "defense"),
        ("pct_ball_recovery_padj_p90", "Recup.\nPAdj/90", "defense"),
        ("pct_duel_won_p90", "Duelos\ngan./90", "defense"),
    ],
    "ST": [
        ("pct_npxg_p90", "NPxG/90", "attack"),
        ("pct_shots_p90", "Tiros/90", "attack"),
        ("pct_npxg_xa_p90", "NPxG+xA\n/90", "attack"),
        ("pct_xa_p90", "xA/90", "attack"),
        ("pct_key_pass_p90", "Pases\nclave/90", "progression"),
        ("pct_pass_acc_pct", "% Acierto\npase", "progression"),
        ("pct_prog_carries_p90", "Conduc.\nprog./90", "progression"),
        ("pct_won_contest_p90", "Regates\ncomp./90", "progression"),
        ("pct_aerial_won_p90", "Duelos\naéreos/90", "defense"),
        ("pct_aerial_win_pct", "% Aéreos\nganados", "defense"),
        ("pct_ball_recovery_padj_p90", "Recup.\nPAdj/90", "defense"),
        ("pct_duel_won_p90", "Duelos\ngan./90", "defense"),
    ],
}

ROLE_LABELS_ES = {
    "GK": "Portero (GK)",
    "CB": "Central (CB)",
    "FB": "Lateral / Carrilero (FB)",
    "DM_CM": "Mediocentro (DM/CM)",
    "AM_W": "Mediapunta / Extremo (AM/W)",
    "ST": "Delantero Centro (ST)",
}


def plot_player_pizza(
    player_name: str,
    team_name: str | None = None,
    output_path: Path | None = None,
    db_path: Path = DB_PATH,
) -> Path:
    """Render a role-specific percentile Pizza Plot for a qualified player."""
    apply_huesca_theme()

    with duckdb.connect(str(db_path), read_only=True) as con:
        if team_name:
            df = con.execute(
                """
                SELECT * FROM v_player_role_percentiles
                WHERE LOWER(player_name) = LOWER(?) AND LOWER(team_name) = LOWER(?)
                """,
                [player_name, team_name],
            ).df()
        else:
            df = con.execute(
                "SELECT * FROM v_player_role_percentiles WHERE LOWER(player_name) = LOWER(?)",
                [player_name],
            ).df()

    if df.empty:
        raise ValueError(f"Qualified player '{player_name}' not found in v_player_role_percentiles.")

    row = df.iloc[0]
    role = str(row["tactical_role"])
    spec = ROLE_PIZZA_SPECS.get(role, ROLE_PIZZA_SPECS["DM_CM"])

    params = [lbl for _, lbl, _ in spec]
    values = [int(round(float(row[col]))) if row[col] is not None else 0 for col, _, _ in spec]
    slice_colors = [PIZZA_BLOCK_COLORS[blk] for _, _, blk in spec]
    text_colors = [TEXT_PRIMARY if blk != "defense" else BG_DARK for _, _, blk in spec]

    baker = PyPizza(
        params=params,
        background_color=BG_DARK,
        straight_line_color=PITCH_LINE,
        straight_line_lw=1.0,
        last_circle_color=TEXT_SECONDARY,
        last_circle_lw=1.4,
        other_circle_color=PITCH_LINE,
        other_circle_lw=0.8,
        other_circle_ls="--",
        inner_circle_size=14,
    )

    fig, ax = baker.make_pizza(
        values,
        figsize=(9.8, 10.6),
        param_location=113,
        color_blank_space="same",
        blank_alpha=0.18,
        slice_colors=slice_colors,
        value_colors=text_colors,
        value_bck_colors=slice_colors,
        kwargs_slices=dict(edgecolor=BG_DARK, zorder=2, linewidth=1.3),
        kwargs_params=dict(color=TEXT_PRIMARY, fontsize=9.8, fontweight="bold", va="center"),
        kwargs_values=dict(
            color=TEXT_PRIMARY,
            fontsize=9.5,
            fontweight="bold",
            zorder=3,
            bbox=dict(edgecolor=BG_DARK, facecolor=BG_PANEL, boxstyle="round,pad=0.22", lw=1.0),
        ),
    )
    fig.subplots_adjust(top=0.81, bottom=0.07)

    # Color block legend
    legend_handles = [
        mpatches.Patch(color=PIZZA_BLOCK_COLORS["attack"], label="Ataque / Finalización"),
        mpatches.Patch(color=PIZZA_BLOCK_COLORS["progression"], label="Progresión / Pase / Creación"),
        mpatches.Patch(color=PIZZA_BLOCK_COLORS["defense"], label="Defensa PAdj / Duelos / Portería"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.875),
        ncol=3,
        frameon=False,
        fontsize=9.2,
        labelcolor=TEXT_PRIMARY,
    )

    role_es = ROLE_LABELS_ES.get(role, role)
    title = f"{row['player_name']} — Perfil de Percentiles ({role_es})"
    subtitle = (
        f"{row['team_name']} | {int(row['matches_played'])} PJ, {int(row['minutes_played'])} min, "
        f"Rating {row['avg_rating']:.2f} | Comparado vs. {int(row['role_sample_size'])} {role} cualificados (≥432 min)"
    )
    add_header_and_footer(fig, title=title, subtitle=subtitle, title_y=0.968, subtitle_y=0.925)

    ensure_viz_dir()
    if output_path is None:
        slug = str(row["player_name"]).lower().replace(" ", "_")
        output_path = OUTPUTS_VIZ_DIR / f"pizza_{slug}_{role.lower()}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def build_comparison_pizza_figure(
    player1_id: int,
    player2_id: int,
    db_path: Path = DB_PATH,
) -> plt.Figure:
    """Build an overlaid PyPizza comparison figure for two qualified players in the same role."""
    apply_huesca_theme()

    with duckdb.connect(str(db_path), read_only=True) as con:
        r1 = con.execute(
            "SELECT * FROM v_player_role_percentiles WHERE player_id = ?", [player1_id]
        ).df()
        r2 = con.execute(
            "SELECT * FROM v_player_role_percentiles WHERE player_id = ?", [player2_id]
        ).df()

    if r1.empty or r2.empty:
        raise ValueError("Both players must exist in v_player_role_percentiles.")

    p1 = r1.iloc[0]
    p2 = r2.iloc[0]
    role = str(p1["tactical_role"])
    spec = ROLE_PIZZA_SPECS.get(role, ROLE_PIZZA_SPECS["DM_CM"])

    params = [lbl for _, lbl, _ in spec]
    vals1 = [int(round(float(p1[col]))) if p1[col] is not None else 0 for col, _, _ in spec]
    vals2 = [int(round(float(p2[col]))) if p2[col] is not None else 0 for col, _, _ in spec]

    c1 = PIZZA_BLOCK_COLORS["progression"]  # Bright Huesca Blue
    c2 = PIZZA_BLOCK_COLORS["defense"]      # Gold

    baker = PyPizza(
        params=params,
        background_color=BG_DARK,
        straight_line_color=PITCH_LINE,
        straight_line_lw=1.0,
        last_circle_color=TEXT_SECONDARY,
        last_circle_lw=1.4,
        other_circle_color=PITCH_LINE,
        other_circle_lw=0.8,
        other_circle_ls="--",
        inner_circle_size=14,
    )

    fig, _ax = baker.make_pizza(
        vals1,
        compare_values=vals2,
        figsize=(9.6, 10.4),
        param_location=113,
        kwargs_slices=dict(facecolor=c1, edgecolor=BG_DARK, zorder=2, linewidth=1.2, alpha=0.85),
        kwargs_compare=dict(facecolor=c2, edgecolor=BG_DARK, zorder=2, linewidth=1.2, alpha=0.72),
        kwargs_params=dict(color=TEXT_PRIMARY, fontsize=9.5, fontweight="bold", va="center"),
        kwargs_values=dict(
            color=TEXT_PRIMARY,
            fontsize=9.0,
            fontweight="bold",
            zorder=3,
            bbox=dict(edgecolor=BG_DARK, facecolor=c1, boxstyle="round,pad=0.2", lw=1.0),
        ),
        kwargs_compare_values=dict(
            color=BG_DARK,
            fontsize=9.0,
            fontweight="bold",
            zorder=3,
            bbox=dict(edgecolor=BG_DARK, facecolor=c2, boxstyle="round,pad=0.2", lw=1.0),
        ),
    )
    fig.subplots_adjust(top=0.81, bottom=0.06)

    legend_handles = [
        mpatches.Patch(color=c1, label=f"{p1['player_name']} ({p1['team_name']}, {int(p1['minutes_played'])} min)"),
        mpatches.Patch(color=c2, label=f"{p2['player_name']} ({p2['team_name']}, {int(p2['minutes_played'])} min)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.878),
        ncol=2,
        frameon=False,
        fontsize=9.3,
        labelcolor=TEXT_PRIMARY,
    )

    role_es = ROLE_LABELS_ES.get(role, role)
    add_header_and_footer(
        fig,
        title=f"Comparativa Cara a Cara — {role_es}",
        subtitle=f"{p1['player_name']} vs. {p2['player_name']} | Percentiles vs. {int(p1['role_sample_size'])} {role} cualificados en Grupo 2",
        title_y=0.968,
        subtitle_y=0.925,
    )
    return fig

