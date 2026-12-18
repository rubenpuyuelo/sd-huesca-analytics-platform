"""Team Playstyle & Tactical Identity Engine for Primera Federación Grupo 2.

Computes 6 normalized tactical dimensions (0-100 league percentile indices) for all 20 teams:
  1. idx_possession    : Positional dominance (possession, passes, pass accuracy, field tilt)
  2. idx_directness    : Direct / aerial / crossing play (long ball %, crosses/m, aerial share)
  3. idx_pressing      : Pressing intensity (inverted PPDA proxy + field tilt + recoveries + opp dispossessed)
  4. idx_transitions   : Counter-attacking & carrying threat (fast-break xG/m, fast-break share, prog carries)
  5. idx_set_piece     : Set-piece threat (set-piece xG/m, set-piece share, corners/m)
  6. idx_def_solidity  : Defensive compactness (inverted NPxGA/m, opp big chances/m, opp box shots/m)

Assigns a human-readable Spanish tactical archetype (`playstyle_archetype`) and key identity tags,
materializes `v_team_playstyles` in DuckDB, and exports to data/exports/parquet/ & csv/.
"""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.config import DB_PATH, EXPORTS_DIR
from src.db.schema import get_connection

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _pct_rank_0_100(series: pd.Series, ascending: bool = True) -> pd.Series:
    """Compute 0..100 percentile rank (higher = more of that trait; set ascending=False to invert)."""
    s = pd.to_numeric(series, errors="coerce")
    if ascending:
        return s.rank(pct=True, method="average") * 100.0
    return (-s).rank(pct=True, method="average") * 100.0


def _assign_archetype(row: pd.Series) -> tuple[str, str]:
    """Assign a clear Spanish tactical archetype and concise identity summary from the 6 indices."""
    poss = float(row["idx_possession"])
    direct = float(row["idx_directness"])
    press = float(row["idx_pressing"])
    trans = float(row["idx_transitions"])
    sp = float(row["idx_set_piece"])
    solid = float(row["idx_def_solidity"])

    scores = {
        "Posicional": poss,
        "Presión Alta": press,
        "Transiciones": trans,
        "Juego Directo": direct,
        "Balón Parado": sp,
        "Solidez Defensiva": solid,
    }
    top2 = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:2]
    tags = f"{top2[0][0]} ({top2[0][1]:.0f}) + {top2[1][0]} ({top2[1][1]:.0f})"

    # Primary archetype rules (mutually exclusive, football-intuitive)
    if poss >= 62 and press >= 60:
        return "Posicional y Presión Alta", tags
    if poss >= 62 and direct <= 45:
        return "Posicional / Asociativo", tags
    if trans >= 68 and poss < 58:
        return "Vertical y Transiciones", tags
    if direct >= 65 and sp >= 58:
        return "Juego Directo y Estrategia", tags
    if direct >= 65 and poss < 48:
        return "Bloque Bajo y Juego Directo", tags
    if solid >= 65 and poss < 55:
        return "Bloque Sólido / Reactivo", tags
    if press >= 65 and trans >= 55:
        return "Presión Alta y Verticalidad", tags
    return "Equilibrado / Híbrido", tags


def build_team_playstyles(
    db_path: Path = DB_PATH,
    exports_dir: Path = EXPORTS_DIR,
    export_csv: bool = True,
) -> pd.DataFrame:
    """Compute and materialize `v_team_playstyles` for all 20 Grupo 2 teams."""
    with get_connection(db_path) as con:
        raw_df = con.execute(
            """
            WITH base_match AS (
                SELECT
                    w.team_id,
                    w.team_name,
                    COUNT(*) AS matches,
                    AVG(w.possession) AS possession_avg,
                    AVG(w.passes) AS passes_pm,
                    SUM(w.accurate_passes) * 100.0 / NULLIF(SUM(w.passes), 0) AS pass_acc_pct,
                    SUM(w.opp_half_passes) * 100.0 / NULLIF(SUM(w.opp_half_passes) + SUM(w.opp_opp_half_passes), 0) AS field_tilt_pct,
                    SUM(w.opp_own_half_passes) * 1.0 / NULLIF(SUM(w.total_tackle) + SUM(w.interception_won) + SUM(w.fouls), 0) AS ppda_proxy,
                    AVG(w.ball_recovery) AS recoveries_pm,
                    AVG(w.opp_dispossessed) AS opp_dispossessed_pm,
                    AVG(w.prog_carries) AS prog_carries_pm,
                    AVG(w.total_progression) AS total_progression_pm,
                    AVG(w.corners) AS corners_pm,
                    AVG(w.npxg) AS npxg_pm,
                    AVG(w.npxga) AS npxga_pm,
                    AVG(w.opp_big_chances) AS opp_big_chances_pm,
                    AVG(w.opp_shots_inside_box) AS opp_shots_inside_box_pm,
                    SUM(w.pts) AS pts,
                    ROUND(SUM(w.xpts), 2) AS xpts
                FROM v_team_match_wide w
                GROUP BY w.team_id, w.team_name
            ),
            extra_ts AS (
                SELECT
                    team_id,
                    SUM(COALESCE(total_long_balls, 0)) AS total_long_balls,
                    SUM(COALESCE(total_pass, 0)) AS total_passes,
                    SUM(COALESCE(total_cross, 0)) AS total_crosses,
                    SUM(COALESCE(aerial_won, 0) + COALESCE(aerial_lost, 0)) AS aerial_duels_tot,
                    SUM(COALESCE(duel_won, 0) + COALESCE(duel_lost, 0)) AS all_duels_tot,
                    COUNT(DISTINCT match_id) AS n_m
                FROM player_match_stats
                GROUP BY team_id
            ),
            sit_piv AS (
                SELECT
                    team_id,
                    MAX(CASE WHEN situation_key = 'open_play'  THEN xg_for_pm END) AS open_play_xg_pm,
                    MAX(CASE WHEN situation_key = 'set_piece'  THEN xg_for_pm END) AS set_piece_xg_pm,
                    MAX(CASE WHEN situation_key = 'fast_break' THEN xg_for_pm END) AS fast_break_xg_pm,
                    MAX(CASE WHEN situation_key = 'fast_break' THEN shots_for_pm END) AS fast_break_shots_pm,
                    MAX(CASE WHEN situation_key = 'set_piece'  THEN shots_for_pm END) AS set_piece_shots_pm,
                    SUM(xg_for) AS total_xg_sit
                FROM v_league_shot_situations
                WHERE split = 'ALL'
                GROUP BY team_id
            )
            SELECT
                b.*,
                ROUND(e.total_long_balls * 100.0 / NULLIF(e.total_passes, 0), 2) AS long_ball_pct,
                ROUND(e.total_crosses * 1.0 / NULLIF(e.n_m, 0), 2) AS crosses_pm,
                ROUND(e.aerial_duels_tot * 100.0 / NULLIF(e.all_duels_tot, 0), 2) AS aerial_duel_share_pct,
                COALESCE(s.open_play_xg_pm, 0.0) AS open_play_xg_pm,
                COALESCE(s.set_piece_xg_pm, 0.0) AS set_piece_xg_pm,
                COALESCE(s.fast_break_xg_pm, 0.0) AS fast_break_xg_pm,
                COALESCE(s.fast_break_shots_pm, 0.0) AS fast_break_shots_pm,
                COALESCE(s.set_piece_shots_pm, 0.0) AS set_piece_shots_pm,
                ROUND(COALESCE(s.fast_break_xg_pm, 0.0) * b.matches * 100.0 / NULLIF(s.total_xg_sit, 0), 1) AS fast_break_xg_share_pct,
                ROUND(COALESCE(s.set_piece_xg_pm, 0.0) * b.matches * 100.0 / NULLIF(s.total_xg_sit, 0), 1) AS set_piece_xg_share_pct
            FROM base_match b
            LEFT JOIN extra_ts e ON e.team_id = b.team_id
            LEFT JOIN sit_piv s ON s.team_id = b.team_id
            ORDER BY b.team_name
            """
        ).df()

        df = raw_df.copy()

        # 6 normalized tactical dimensions (0..100 league percentile composite indices)
        idx_poss_raw = (
            0.30 * _pct_rank_0_100(df["possession_avg"])
            + 0.25 * _pct_rank_0_100(df["passes_pm"])
            + 0.20 * _pct_rank_0_100(df["pass_acc_pct"])
            + 0.25 * _pct_rank_0_100(df["field_tilt_pct"])
        )
        idx_direct_raw = (
            0.45 * _pct_rank_0_100(df["long_ball_pct"])
            + 0.30 * _pct_rank_0_100(df["crosses_pm"])
            + 0.25 * _pct_rank_0_100(df["aerial_duel_share_pct"])
        )
        # Pressing combines low PPDA + high Field Tilt (prevents low-block false positives) + recoveries/dispossessed
        idx_press_raw = (
            0.35 * _pct_rank_0_100(df["ppda_proxy"], ascending=False)
            + 0.30 * _pct_rank_0_100(df["field_tilt_pct"])
            + 0.20 * _pct_rank_0_100(df["recoveries_pm"])
            + 0.15 * _pct_rank_0_100(df["opp_dispossessed_pm"])
        )
        idx_trans_raw = (
            0.40 * _pct_rank_0_100(df["fast_break_xg_pm"])
            + 0.25 * _pct_rank_0_100(df["fast_break_shots_pm"])
            + 0.20 * _pct_rank_0_100(df["fast_break_xg_share_pct"])
            + 0.15 * _pct_rank_0_100(df["prog_carries_pm"])
        )
        idx_sp_raw = (
            0.45 * _pct_rank_0_100(df["set_piece_xg_pm"])
            + 0.30 * _pct_rank_0_100(df["set_piece_xg_share_pct"])
            + 0.25 * _pct_rank_0_100(df["corners_pm"])
        )
        idx_solid_raw = (
            0.45 * _pct_rank_0_100(df["npxga_pm"], ascending=False)
            + 0.30 * _pct_rank_0_100(df["opp_big_chances_pm"], ascending=False)
            + 0.25 * _pct_rank_0_100(df["opp_shots_inside_box_pm"], ascending=False)
        )

        # Re-scale each composite to clean 0..100 across the 20 teams
        df["idx_possession"] = _pct_rank_0_100(idx_poss_raw).round(1)
        df["idx_directness"] = _pct_rank_0_100(idx_direct_raw).round(1)
        df["idx_pressing"] = _pct_rank_0_100(idx_press_raw).round(1)
        df["idx_transitions"] = _pct_rank_0_100(idx_trans_raw).round(1)
        df["idx_set_piece"] = _pct_rank_0_100(idx_sp_raw).round(1)
        df["idx_def_solidity"] = _pct_rank_0_100(idx_solid_raw).round(1)

        # Round display metrics cleanly
        for c in ("possession_avg", "passes_pm", "pass_acc_pct", "field_tilt_pct", "ppda_proxy", "npxg_pm", "npxga_pm", "prog_carries_pm", "corners_pm"):
            df[c] = df[c].round(2)

        archetypes = [_assign_archetype(r) for _, r in df.iterrows()]
        df["playstyle_archetype"] = [a[0] for a in archetypes]
        df["top_traits"] = [a[1] for a in archetypes]

        con.register("_tmp_styles", df)
        try:
            con.execute("CREATE OR REPLACE TABLE v_team_playstyles AS SELECT * FROM _tmp_styles")
        finally:
            con.unregister("_tmp_styles")

        parquet_dir = exports_dir / "parquet"
        csv_dir = exports_dir / "csv"
        parquet_dir.mkdir(parents=True, exist_ok=True)
        pq_path = parquet_dir / "v_team_playstyles.parquet"
        con.execute(f"COPY (SELECT * FROM v_team_playstyles) TO '{pq_path.as_posix()}' (FORMAT PARQUET)")
        if export_csv:
            csv_dir.mkdir(parents=True, exist_ok=True)
            csv_path = csv_dir / "v_team_playstyles.csv"
            con.execute(f"COPY (SELECT * FROM v_team_playstyles) TO '{csv_path.as_posix()}' (HEADER, DELIMITER ',')")
        logger.info("Materialized & exported v_team_playstyles : %d teams", len(df))

    return df


if __name__ == "__main__":
    out = build_team_playstyles()
    cols = [
        "team_name", "playstyle_archetype", "idx_possession", "idx_pressing",
        "idx_transitions", "idx_directness", "idx_set_piece", "idx_def_solidity",
    ]
    print(out[cols].sort_values("idx_possession", ascending=False).to_string(index=False))
