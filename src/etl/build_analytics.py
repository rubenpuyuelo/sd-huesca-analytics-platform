"""Analytical layer builder: Monte Carlo xPts, DuckDB SQL views, and BI star-schema exports."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.config import DB_PATH, EXPORTS_DIR, ensure_directories
from src.db.schema import get_connection

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

MONTE_CARLO_SIMS = 10_000
MONTE_CARLO_SEED = 42
QUALIFIED_MIN_MINUTES_RATIO = 0.30  # 30% of max possible league minutes (~432 min at J16)


def compute_match_xpts(
    con: duckdb.DuckDBPyConnection,
    n_sims: int = MONTE_CARLO_SIMS,
    seed: int = MONTE_CARLO_SEED,
) -> pd.DataFrame:
    """Compute Monte Carlo Expected Points (xPts) per (match_id, team_id) from shot xG.

    Excludes own goals (`is_own_goal = TRUE`) and NULL xG values. Uses a fixed seed
    for full reproducibility.
    """
    matches_df = con.execute(
        "SELECT match_id, home_team_id, away_team_id FROM matches ORDER BY match_id"
    ).df()
    shots_df = con.execute(
        """
        SELECT match_id, is_home, xg
        FROM shots
        WHERE NOT COALESCE(is_own_goal, FALSE)
          AND xg IS NOT NULL
        """
    ).df()

    shots_by_match: dict[int, tuple[list[float], list[float]]] = {}
    for row in shots_df.itertuples(index=False):
        mid = int(row.match_id)
        if mid not in shots_by_match:
            shots_by_match[mid] = ([], [])
        xg_clipped = float(np.clip(row.xg, 0.0, 1.0))
        if row.is_home:
            shots_by_match[mid][0].append(xg_clipped)
        else:
            shots_by_match[mid][1].append(xg_clipped)

    rng = np.random.default_rng(seed)
    out_rows: list[dict] = []

    for m in matches_df.itertuples(index=False):
        mid = int(m.match_id)
        home_id = int(m.home_team_id)
        away_id = int(m.away_team_id)
        home_xgs, away_xgs = shots_by_match.get(mid, ([], []))

        if home_xgs:
            h_probs = np.array(home_xgs, dtype=np.float64)[:, None]
            h_goals = (rng.random((len(home_xgs), n_sims)) < h_probs).sum(axis=0)
        else:
            h_goals = np.zeros(n_sims, dtype=np.int32)

        if away_xgs:
            a_probs = np.array(away_xgs, dtype=np.float64)[:, None]
            a_goals = (rng.random((len(away_xgs), n_sims)) < a_probs).sum(axis=0)
        else:
            a_goals = np.zeros(n_sims, dtype=np.int32)

        h_win = float(np.mean(h_goals > a_goals))
        draw = float(np.mean(h_goals == a_goals))
        a_win = float(np.mean(a_goals > h_goals))

        h_xpts = 3.0 * h_win + 1.0 * draw
        a_xpts = 3.0 * a_win + 1.0 * draw

        out_rows.append(
            {
                "match_id": mid,
                "team_id": home_id,
                "is_home": True,
                "win_prob": round(h_win, 5),
                "draw_prob": round(draw, 5),
                "loss_prob": round(a_win, 5),
                "xpts": round(h_xpts, 4),
            }
        )
        out_rows.append(
            {
                "match_id": mid,
                "team_id": away_id,
                "is_home": False,
                "win_prob": round(a_win, 5),
                "draw_prob": round(draw, 5),
                "loss_prob": round(h_win, 5),
                "xpts": round(a_xpts, 4),
            }
        )

    return pd.DataFrame(out_rows)


def materialize_match_xpts(
    con: duckdb.DuckDBPyConnection,
    n_sims: int = MONTE_CARLO_SIMS,
    seed: int = MONTE_CARLO_SEED,
) -> int:
    """Create/refresh `match_xpts` table in DuckDB."""
    df = compute_match_xpts(con, n_sims=n_sims, seed=seed)
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS match_xpts (
            match_id INTEGER NOT NULL,
            team_id INTEGER NOT NULL,
            is_home BOOLEAN NOT NULL,
            win_prob DOUBLE,
            draw_prob DOUBLE,
            loss_prob DOUBLE,
            xpts DOUBLE,
            PRIMARY KEY (match_id, team_id)
        );
        """
    )
    con.execute("DELETE FROM match_xpts")
    if not df.empty:
        con.register("_tmp_xpts", df)
        try:
            con.execute(
                """
                INSERT INTO match_xpts (match_id, team_id, is_home, win_prob, draw_prob, loss_prob, xpts)
                SELECT match_id, team_id, is_home, win_prob, draw_prob, loss_prob, xpts FROM _tmp_xpts
                """
            )
        finally:
            con.unregister("_tmp_xpts")
    return len(df)


ANALYTICS_VIEWS_SQL: list[str] = [
    # 1. Clean dimension of only the 20 Grupo 2 teams present in `matches`
    """
    CREATE OR REPLACE VIEW dim_teams_g2 AS
    WITH active_teams AS (
        SELECT home_team_id AS team_id FROM matches
        UNION
        SELECT away_team_id AS team_id FROM matches
    )
    SELECT
        t.team_id,
        t.unique_tournament_id,
        t.season_id,
        t.tournament_id,
        t.group_name,
        t.name,
        t.short_name,
        t.slug
    FROM dim_teams t
    JOIN active_teams a ON a.team_id = t.team_id
    ORDER BY t.name;
    """,
    # 2. Match-level pivoted team stats (own + opponent, shot aggregates, Field Tilt, PPDA proxy, xPts, rolling 5)
    """
    CREATE OR REPLACE VIEW v_team_match_wide AS
    WITH match_sides AS (
        SELECT
            m.match_id,
            m.unique_tournament_id,
            m.season_id,
            m.tournament_id,
            m.round_number,
            m.match_date,
            m.start_timestamp,
            m.home_team_id AS team_id,
            m.away_team_id AS opp_team_id,
            TRUE AS is_home,
            'HOME' AS venue,
            m.home_score AS gf,
            m.away_score AS ga,
            m.home_score - m.away_score AS gd,
            CASE
                WHEN m.home_score > m.away_score THEN 3
                WHEN m.home_score = m.away_score THEN 1
                ELSE 0
            END AS pts,
            CASE
                WHEN m.home_score > m.away_score THEN 'W'
                WHEN m.home_score = m.away_score THEN 'D'
                ELSE 'L'
            END AS result
        FROM matches m
        UNION ALL
        SELECT
            m.match_id,
            m.unique_tournament_id,
            m.season_id,
            m.tournament_id,
            m.round_number,
            m.match_date,
            m.start_timestamp,
            m.away_team_id AS team_id,
            m.home_team_id AS opp_team_id,
            FALSE AS is_home,
            'AWAY' AS venue,
            m.away_score AS gf,
            m.home_score AS ga,
            m.away_score - m.home_score AS gd,
            CASE
                WHEN m.away_score > m.home_score THEN 3
                WHEN m.away_score = m.home_score THEN 1
                ELSE 0
            END AS pts,
            CASE
                WHEN m.away_score > m.home_score THEN 'W'
                WHEN m.away_score = m.home_score THEN 'D'
                ELSE 'L'
            END AS result
        FROM matches m
    ),
    ts_piv AS (
        SELECT
            match_id,
            team_id,
            MAX(CASE WHEN stat_key = 'ballPossession' THEN value_num END) AS possession,
            MAX(CASE WHEN stat_key = 'passes' THEN value_num END) AS passes,
            MAX(CASE WHEN stat_key = 'accuratePasses' THEN value_num END) AS accurate_passes,
            MAX(CASE WHEN stat_key = 'finalThirdEntries' THEN value_num END) AS final_third_entries,
            MAX(CASE WHEN stat_key = 'accurateCross' THEN value_num END) AS accurate_crosses,
            MAX(CASE WHEN stat_key = 'accurateCross' THEN value_total END) AS total_crosses,
            MAX(CASE WHEN stat_key = 'accurateLongBalls' THEN value_num END) AS accurate_long_balls,
            MAX(CASE WHEN stat_key = 'accurateLongBalls' THEN value_total END) AS total_long_balls,
            MAX(CASE WHEN stat_key = 'expectedGoals' THEN value_num END) AS xg_sofascore,
            MAX(CASE WHEN stat_key = 'expectedGoalsOnTarget' THEN value_num END) AS xgot_sofascore,
            MAX(CASE WHEN stat_key = 'totalShotsOnGoal' THEN value_num END) AS total_shots_stat,
            MAX(CASE WHEN stat_key = 'shotsOnGoal' THEN value_num END) AS shots_on_target_stat,
            MAX(CASE WHEN stat_key = 'shotsOffGoal' THEN value_num END) AS shots_off_target_stat,
            MAX(CASE WHEN stat_key = 'blockedScoringAttempt' THEN value_num END) AS blocked_shots_stat,
            MAX(CASE WHEN stat_key = 'totalShotsInsideBox' THEN value_num END) AS shots_inside_box,
            MAX(CASE WHEN stat_key = 'totalShotsOutsideBox' THEN value_num END) AS shots_outside_box,
            MAX(CASE WHEN stat_key = 'bigChanceCreated' THEN value_num END) AS big_chances,
            MAX(CASE WHEN stat_key = 'bigChanceScored' THEN value_num END) AS big_chances_scored,
            MAX(CASE WHEN stat_key = 'bigChanceMissed' THEN value_num END) AS big_chances_missed,
            MAX(CASE WHEN stat_key = 'hitWoodwork' THEN value_num END) AS hit_woodwork,
            MAX(CASE WHEN stat_key = 'cornerKicks' THEN value_num END) AS corners,
            MAX(CASE WHEN stat_key = 'totalTackle' THEN value_num END) AS total_tackle,
            MAX(CASE WHEN stat_key = 'wonTacklePercent' THEN value_num END) AS won_tackle,
            MAX(CASE WHEN stat_key = 'interceptionWon' THEN value_num END) AS interception_won,
            MAX(CASE WHEN stat_key = 'ballRecovery' THEN value_num END) AS ball_recovery,
            MAX(CASE WHEN stat_key = 'totalClearance' THEN value_num END) AS total_clearance,
            MAX(CASE WHEN stat_key = 'fouls' THEN value_num END) AS fouls,
            MAX(CASE WHEN stat_key = 'fouledFinalThird' THEN value_num END) AS fouled_final_third,
            MAX(CASE WHEN stat_key = 'dispossessed' THEN value_num END) AS dispossessed,
            MAX(CASE WHEN stat_key = 'duelWonPercent' THEN value_num END) AS duels_won,
            MAX(CASE WHEN stat_key = 'duelWonPercent' THEN value_total END) AS duels_total,
            MAX(CASE WHEN stat_key = 'aerialDuelsPercentage' THEN value_num END) AS aerial_won,
            MAX(CASE WHEN stat_key = 'aerialDuelsPercentage' THEN value_total END) AS aerial_total,
            MAX(CASE WHEN stat_key = 'dribblesPercentage' THEN value_num END) AS dribbles_won,
            MAX(CASE WHEN stat_key = 'dribblesPercentage' THEN value_total END) AS dribbles_total,
            MAX(CASE WHEN stat_key = 'goalkeeperSaves' THEN value_num END) AS gk_saves,
            MAX(CASE WHEN stat_key = 'goalsPrevented' THEN value_num END) AS goals_prevented,
            MAX(CASE WHEN stat_key = 'offsides' THEN value_num END) AS offsides,
            MAX(CASE WHEN stat_key = 'yellowCards' THEN value_num END) AS yellow_cards,
            MAX(CASE WHEN stat_key = 'redCards' THEN value_num END) AS red_cards
        FROM team_match_stats
        WHERE period = 'ALL'
        GROUP BY match_id, team_id
    ),
    shot_agg AS (
        SELECT
            match_id,
            team_id,
            COUNT(*) AS shots,
            COUNT(*) FILTER (WHERE COALESCE(situation, '') != 'penalty') AS np_shots,
            COUNT(*) FILTER (WHERE shot_type IN ('goal', 'save')) AS shots_on_target,
            COUNT(*) FILTER (WHERE is_goal) AS shot_goals,
            COUNT(*) FILTER (WHERE is_goal AND COALESCE(situation, '') != 'penalty') AS np_goals,
            COUNT(*) FILTER (WHERE situation = 'penalty') AS penalties_taken,
            COUNT(*) FILTER (WHERE situation = 'penalty' AND is_goal) AS penalties_scored,
            COALESCE(SUM(xg), 0.0) AS xg,
            COALESCE(SUM(CASE WHEN COALESCE(situation, '') != 'penalty' THEN xg ELSE 0.0 END), 0.0) AS npxg,
            COALESCE(SUM(xgot), 0.0) AS xgot
        FROM shots
        WHERE NOT COALESCE(is_own_goal, FALSE)
        GROUP BY match_id, team_id
    ),
    pass_zones AS (
        SELECT
            match_id,
            team_id,
            COALESCE(SUM(total_opp_half_passes), 0) AS opp_half_passes,
            COALESCE(SUM(accurate_opp_half_passes), 0) AS acc_opp_half_passes,
            COALESCE(SUM(total_own_half_passes), 0) AS own_half_passes,
            COALESCE(SUM(accurate_own_half_passes), 0) AS acc_own_half_passes,
            COALESCE(SUM(progressive_ball_carries_count), 0) AS prog_carries,
            COALESCE(SUM(total_progression), 0.0) AS total_progression
        FROM player_match_stats
        GROUP BY match_id, team_id
    ),
    base AS (
        SELECT
            ms.match_id,
            ms.round_number,
            ms.match_date,
            ms.start_timestamp,
            ms.team_id,
            dt.name AS team_name,
            ms.opp_team_id,
            dto.name AS opp_team_name,
            ms.is_home,
            ms.venue,
            ms.gf,
            ms.ga,
            ms.gd,
            ms.pts,
            ms.result,
            -- Expected Points (Monte Carlo)
            COALESCE(xp.xpts, 0.0) AS xpts,
            COALESCE(xp.win_prob, 0.0) AS win_prob,
            COALESCE(xp.draw_prob, 0.0) AS draw_prob,
            COALESCE(xp.loss_prob, 0.0) AS loss_prob,
            ms.pts - COALESCE(xp.xpts, 0.0) AS pts_minus_xpts,
            -- Own shot & xG metrics (excluding own goals)
            COALESCE(sa.shots, 0) AS shots,
            COALESCE(sa.np_shots, 0) AS np_shots,
            COALESCE(sa.shots_on_target, 0) AS shots_on_target,
            COALESCE(sa.shot_goals, 0) AS shot_goals,
            COALESCE(sa.np_goals, 0) AS np_goals,
            COALESCE(sa.penalties_taken, 0) AS penalties_taken,
            COALESCE(sa.penalties_scored, 0) AS penalties_scored,
            COALESCE(sa.xg, 0.0) AS xg,
            COALESCE(sa.npxg, 0.0) AS npxg,
            COALESCE(sa.xgot, 0.0) AS xgot,
            COALESCE(sa.xg, 0.0) / NULLIF(sa.shots, 0) AS xg_per_shot,
            COALESCE(sa.npxg, 0.0) / NULLIF(sa.np_shots, 0) AS npxg_per_shot,
            COALESCE(sa.shot_goals, 0) - COALESCE(sa.xgot, 0.0) AS gf_minus_xgot,
            COALESCE(sa.xgot, 0.0) - COALESCE(sa.shot_goals, 0) AS xgot_minus_goals,
            ms.gf - COALESCE(sa.xg, 0.0) AS gf_minus_xg,
            -- Opponent shot & xG metrics (excluding own goals)
            COALESCE(sao.shots, 0) AS shots_against,
            COALESCE(sao.np_shots, 0) AS np_shots_against,
            COALESCE(sao.shots_on_target, 0) AS shots_on_target_against,
            COALESCE(sao.shot_goals, 0) AS shot_goals_against,
            COALESCE(sao.xg, 0.0) AS xga,
            COALESCE(sao.npxg, 0.0) AS npxga,
            COALESCE(sao.xgot, 0.0) AS xgota,
            COALESCE(sao.xg, 0.0) / NULLIF(sao.shots, 0) AS xga_per_shot,
            COALESCE(sao.npxg, 0.0) / NULLIF(sao.np_shots, 0) AS npxga_per_shot,
            COALESCE(sao.xgot, 0.0) - COALESCE(sao.shot_goals, 0) AS xgota_minus_ga,
            ms.ga - COALESCE(sao.xg, 0.0) AS ga_minus_xga,
            -- Differentials
            COALESCE(sa.xg, 0.0) - COALESCE(sao.xg, 0.0) AS xgd,
            COALESCE(sa.npxg, 0.0) - COALESCE(sao.npxg, 0.0) AS npxgd,
            -- Team stats (own)
            ts.possession,
            ts.passes,
            ts.accurate_passes,
            ts.accurate_passes * 100.0 / NULLIF(ts.passes, 0) AS pass_acc_pct,
            ts.final_third_entries,
            ts.shots_inside_box,
            ts.shots_outside_box,
            ts.blocked_shots_stat AS blocked_shots,
            COALESCE(ts.big_chances, 0) AS big_chances,
            COALESCE(ts.big_chances_scored, 0) AS big_chances_scored,
            COALESCE(ts.big_chances_missed, 0) AS big_chances_missed,
            COALESCE(ts.corners, 0) AS corners,
            COALESCE(ts.total_tackle, 0) AS total_tackle,
            COALESCE(ts.won_tackle, 0) AS won_tackle,
            COALESCE(ts.interception_won, 0) AS interception_won,
            COALESCE(ts.ball_recovery, 0) AS ball_recovery,
            COALESCE(ts.total_clearance, 0) AS total_clearance,
            COALESCE(ts.fouls, 0) AS fouls,
            COALESCE(ts.fouled_final_third, 0) AS fouled_final_third,
            COALESCE(ts.dispossessed, 0) AS dispossessed,
            COALESCE(ts.gk_saves, 0) AS gk_saves,
            COALESCE(ts.goals_prevented, 0.0) AS goals_prevented,
            COALESCE(ts.yellow_cards, 0) AS yellow_cards,
            COALESCE(ts.red_cards, 0) AS red_cards,
            -- Opponent team stats
            tso.possession AS opp_possession,
            tso.passes AS opp_passes,
            tso.final_third_entries AS opp_final_third_entries,
            tso.shots_inside_box AS opp_shots_inside_box,
            COALESCE(tso.dispossessed, 0) AS opp_dispossessed,
            COALESCE(tso.big_chances, 0) AS opp_big_chances,
            -- Pass zones, Field Tilt & PPDA Proxy
            -- NOTE on ppda_proxy: SofaScore 1 RFEF does not expose pitch-zone coordinates for tackles/interceptions,
            -- so ppda_proxy = opp_own_half_passes / (all-pitch tackles + interceptions + fouls).
            -- Always interpret alongside field_tilt_pct, final_third_entries, and possession_avg.
            COALESCE(pz.opp_half_passes, 0) AS opp_half_passes,
            COALESCE(pz.acc_opp_half_passes, 0) AS acc_opp_half_passes,
            COALESCE(pz.own_half_passes, 0) AS own_half_passes,
            COALESCE(pz.prog_carries, 0) AS prog_carries,
            COALESCE(pz.total_progression, 0.0) AS total_progression,
            COALESCE(pzo.opp_half_passes, 0) AS opp_opp_half_passes,
            COALESCE(pzo.own_half_passes, 0) AS opp_own_half_passes,
            COALESCE(pz.opp_half_passes, 0) * 100.0
                / NULLIF(COALESCE(pz.opp_half_passes, 0) + COALESCE(pzo.opp_half_passes, 0), 0)
                AS field_tilt_pct,
            COALESCE(pzo.own_half_passes, 0) * 1.0
                / NULLIF(COALESCE(ts.total_tackle, 0) + COALESCE(ts.interception_won, 0) + COALESCE(ts.fouls, 0), 0)
                AS ppda_proxy
        FROM match_sides ms
        JOIN dim_teams_g2 dt ON dt.team_id = ms.team_id
        JOIN dim_teams_g2 dto ON dto.team_id = ms.opp_team_id
        LEFT JOIN ts_piv ts ON ts.match_id = ms.match_id AND ts.team_id = ms.team_id
        LEFT JOIN ts_piv tso ON tso.match_id = ms.match_id AND tso.team_id = ms.opp_team_id
        LEFT JOIN shot_agg sa ON sa.match_id = ms.match_id AND sa.team_id = ms.team_id
        LEFT JOIN shot_agg sao ON sao.match_id = ms.match_id AND sao.team_id = ms.opp_team_id
        LEFT JOIN pass_zones pz ON pz.match_id = ms.match_id AND pz.team_id = ms.team_id
        LEFT JOIN pass_zones pzo ON pzo.match_id = ms.match_id AND pzo.team_id = ms.opp_team_id
        LEFT JOIN match_xpts xp ON xp.match_id = ms.match_id AND xp.team_id = ms.team_id
    )
    SELECT
        b.*,
        AVG(b.xg) OVER (
            PARTITION BY b.team_id ORDER BY b.match_date, b.round_number, b.match_id
            ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
        ) AS rolling_5_xg,
        AVG(b.xga) OVER (
            PARTITION BY b.team_id ORDER BY b.match_date, b.round_number, b.match_id
            ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
        ) AS rolling_5_xga,
        AVG(b.npxg) OVER (
            PARTITION BY b.team_id ORDER BY b.match_date, b.round_number, b.match_id
            ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
        ) AS rolling_5_npxg,
        AVG(b.npxga) OVER (
            PARTITION BY b.team_id ORDER BY b.match_date, b.round_number, b.match_id
            ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
        ) AS rolling_5_npxga,
        AVG(b.pts) OVER (
            PARTITION BY b.team_id ORDER BY b.match_date, b.round_number, b.match_id
            ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
        ) AS rolling_5_pts,
        AVG(b.xpts) OVER (
            PARTITION BY b.team_id ORDER BY b.match_date, b.round_number, b.match_id
            ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
        ) AS rolling_5_xpts
    FROM base b;
    """,
    # 3. Season team summary with ALL / HOME / AWAY splits and Grupo 2 rankings
    """
    CREATE OR REPLACE VIEW v_team_season_summary AS
    WITH split_rows AS (
        SELECT 'ALL' AS split, * FROM v_team_match_wide
        UNION ALL
        SELECT 'HOME' AS split, * FROM v_team_match_wide WHERE is_home = TRUE
        UNION ALL
        SELECT 'AWAY' AS split, * FROM v_team_match_wide WHERE is_home = FALSE
    ),
    agg AS (
        SELECT
            split,
            team_id,
            team_name,
            COUNT(*) AS matches,
            SUM(CASE WHEN result = 'W' THEN 1 ELSE 0 END) AS wins,
            SUM(CASE WHEN result = 'D' THEN 1 ELSE 0 END) AS draws,
            SUM(CASE WHEN result = 'L' THEN 1 ELSE 0 END) AS losses,
            SUM(pts) AS pts,
            ROUND(SUM(xpts), 2) AS xpts,
            ROUND(SUM(pts) - SUM(xpts), 2) AS pts_minus_xpts,
            SUM(gf) AS gf,
            SUM(ga) AS ga,
            SUM(gd) AS gd,
            ROUND(SUM(xg), 2) AS xg,
            ROUND(SUM(xga), 2) AS xga,
            ROUND(SUM(xg) - SUM(xga), 2) AS xgd,
            ROUND(SUM(npxg), 2) AS npxg,
            ROUND(SUM(npxga), 2) AS npxga,
            ROUND(SUM(npxg) - SUM(npxga), 2) AS npxgd,
            ROUND(SUM(xgot), 2) AS xgot,
            ROUND(SUM(xgota), 2) AS xgota,
            ROUND(SUM(gf) - SUM(xg), 2) AS gf_minus_xg,
            ROUND(SUM(ga) - SUM(xga), 2) AS ga_minus_xga,
            -- Offensive finishing vs rival GKs (positive = outperforming xGOT)
            ROUND(SUM(shot_goals) - SUM(xgot), 2) AS gf_minus_xgot,
            -- Defensive GK shot-stopping (positive = our GKs prevented goals vs xGOT faced)
            ROUND(SUM(xgota) - SUM(shot_goals_against), 2) AS xgota_minus_ga,
            SUM(shots) AS shots,
            SUM(shots_against) AS shots_against,
            SUM(shots_on_target) AS shots_on_target,
            SUM(shots_on_target_against) AS shots_on_target_against,
            SUM(penalties_taken) AS penalties_taken,
            SUM(penalties_scored) AS penalties_scored,
            ROUND(SUM(xg) / NULLIF(SUM(shots), 0), 3) AS xg_per_shot,
            ROUND(SUM(npxg) / NULLIF(SUM(np_shots), 0), 3) AS npxg_per_shot,
            ROUND(SUM(xga) / NULLIF(SUM(shots_against), 0), 3) AS xga_per_shot,
            ROUND(SUM(xg) / COUNT(*), 2) AS xg_pm,
            ROUND(SUM(xga) / COUNT(*), 2) AS xga_pm,
            ROUND(SUM(npxg) / COUNT(*), 2) AS npxg_pm,
            ROUND(SUM(npxga) / COUNT(*), 2) AS npxga_pm,
            ROUND(SUM(xpts) / COUNT(*), 2) AS xpts_pm,
            ROUND(AVG(possession), 1) AS possession_avg,
            ROUND(SUM(accurate_passes) * 100.0 / NULLIF(SUM(passes), 0), 1) AS pass_acc_pct,
            ROUND(SUM(opp_half_passes) * 100.0 / NULLIF(SUM(opp_half_passes) + SUM(opp_opp_half_passes), 0), 1) AS field_tilt_pct,
            ROUND(SUM(opp_own_half_passes) * 1.0 / NULLIF(SUM(total_tackle) + SUM(interception_won) + SUM(fouls), 0), 2) AS ppda_proxy,
            ROUND(AVG(final_third_entries), 1) AS final_third_entries_pm,
            ROUND(AVG(opp_final_third_entries), 1) AS opp_final_third_entries_pm,
            ROUND(AVG(fouled_final_third), 2) AS fouled_final_third_pm,
            ROUND(AVG(shots_inside_box), 2) AS shots_inside_box_pm,
            ROUND(AVG(opp_shots_inside_box), 2) AS opp_shots_inside_box_pm,
            ROUND(AVG(big_chances), 2) AS big_chances_pm,
            ROUND(AVG(opp_big_chances), 2) AS big_chances_against_pm,
            ROUND(SUM(goals_prevented), 2) AS goals_prevented
        FROM split_rows
        GROUP BY split, team_id, team_name
    )
    SELECT
        a.*,
        RANK() OVER (PARTITION BY split ORDER BY pts DESC, gd DESC, gf DESC) AS rank_pts,
        RANK() OVER (PARTITION BY split ORDER BY xpts DESC) AS rank_xpts,
        RANK() OVER (PARTITION BY split ORDER BY xgd DESC) AS rank_xgd,
        RANK() OVER (PARTITION BY split ORDER BY npxgd DESC) AS rank_npxgd,
        RANK() OVER (PARTITION BY split ORDER BY xg DESC) AS rank_xg,
        RANK() OVER (PARTITION BY split ORDER BY xga ASC) AS rank_xga,
        RANK() OVER (PARTITION BY split ORDER BY possession_avg DESC) AS rank_possession,
        RANK() OVER (PARTITION BY split ORDER BY field_tilt_pct DESC) AS rank_field_tilt,
        RANK() OVER (PARTITION BY split ORDER BY ppda_proxy ASC) AS rank_ppda
    FROM agg a;
    """,
    # 4. Player season p90 + possession-adjusted (PAdj) defensive metrics + dynamic qualified sample flag
    f"""
    CREATE OR REPLACE VIEW v_player_season_p90 AS
    WITH league_max AS (
        SELECT MAX(cnt) AS max_team_matches
        FROM (
            SELECT team_id, COUNT(*) AS cnt
            FROM v_team_match_wide
            GROUP BY team_id
        )
    ),
    player_team_pos AS (
        SELECT
            player_id,
            team_id,
            position,
            SUM(minutes_played) AS mins,
            ROW_NUMBER() OVER (PARTITION BY player_id ORDER BY SUM(minutes_played) DESC, COUNT(*) DESC) AS rn
        FROM player_match_stats
        WHERE minutes_played > 0
        GROUP BY player_id, team_id, position
    ),
    player_shots AS (
        SELECT
            player_id,
            COUNT(*) AS shotmap_shots,
            COUNT(*) FILTER (WHERE COALESCE(situation, '') != 'penalty') AS np_shots,
            COUNT(*) FILTER (WHERE is_goal) AS shotmap_goals,
            COUNT(*) FILTER (WHERE is_goal AND COALESCE(situation, '') != 'penalty') AS np_goals,
            COALESCE(SUM(xg), 0.0) AS shotmap_xg,
            COALESCE(SUM(CASE WHEN COALESCE(situation, '') != 'penalty' THEN xg ELSE 0.0 END), 0.0) AS npxg,
            COALESCE(SUM(xgot), 0.0) AS shotmap_xgot,
            COALESCE(SUM(CASE WHEN COALESCE(situation, '') != 'penalty' THEN xgot ELSE 0.0 END), 0.0) AS np_xgot
        FROM shots
        WHERE NOT COALESCE(is_own_goal, FALSE)
          AND player_id IS NOT NULL
        GROUP BY player_id
    ),
    agg AS (
        SELECT
            p.player_id,
            dp.name AS player_name,
            dp.short_name,
            ptp.team_id,
            dt.name AS team_name,
            ptp.position,
            dp.height,
            dp.preferred_foot,
            dp.country_alpha2,
            COUNT(*) AS matches_played,
            SUM(CASE WHEN p.starter THEN 1 ELSE 0 END) AS starts,
            SUM(p.minutes_played) AS minutes_played,
            SUM(p.minutes_played) / 90.0 AS nineties,
            ROUND(AVG(p.rating), 2) AS avg_rating,
            -- Minutes-weighted team possession for PAdj
            SUM(p.minutes_played * tm.possession) / NULLIF(SUM(p.minutes_played), 0) AS weighted_team_poss,
            -- Raw totals
            COALESCE(SUM(p.goals), 0) AS goals,
            COALESCE(SUM(p.assists), 0) AS assists,
            COALESCE(SUM(p.expected_goals), 0.0) AS expected_goals,
            COALESCE(SUM(p.expected_goals_on_target), 0.0) AS expected_goals_on_target,
            COALESCE(SUM(p.expected_assists), 0.0) AS expected_assists,
            COALESCE(SUM(p.total_shots), 0) AS total_shots,
            COALESCE(SUM(p.shots_on_target), 0) AS shots_on_target,
            COALESCE(SUM(p.big_chance_created), 0) AS big_chance_created,
            COALESCE(SUM(p.big_chance_missed), 0) AS big_chance_missed,
            COALESCE(SUM(p.touches), 0) AS touches,
            COALESCE(SUM(p.total_pass), 0) AS total_pass,
            COALESCE(SUM(p.accurate_pass), 0) AS accurate_pass,
            COALESCE(SUM(p.key_pass), 0) AS key_pass,
            COALESCE(SUM(p.total_opp_half_passes), 0) AS total_opp_half_passes,
            COALESCE(SUM(p.accurate_opp_half_passes), 0) AS accurate_opp_half_passes,
            COALESCE(SUM(p.total_long_balls), 0) AS total_long_balls,
            COALESCE(SUM(p.accurate_long_balls), 0) AS accurate_long_balls,
            COALESCE(SUM(p.total_cross), 0) AS total_cross,
            COALESCE(SUM(p.accurate_cross), 0) AS accurate_cross,
            COALESCE(SUM(p.ball_carries_count), 0) AS ball_carries_count,
            COALESCE(SUM(p.progressive_ball_carries_count), 0) AS progressive_ball_carries_count,
            COALESCE(SUM(p.total_ball_carries_distance), 0.0) AS total_ball_carries_distance,
            COALESCE(SUM(p.progressive_ball_carries_distance), 0.0) AS progressive_ball_carries_distance,
            COALESCE(SUM(p.total_progression), 0.0) AS total_progression,
            COALESCE(SUM(p.total_contest), 0) AS total_contest,
            COALESCE(SUM(p.won_contest), 0) AS won_contest,
            COALESCE(SUM(p.possession_lost_ctrl), 0) AS possession_lost_ctrl,
            COALESCE(SUM(p.duel_won), 0) AS duel_won,
            COALESCE(SUM(p.duel_lost), 0) AS duel_lost,
            COALESCE(SUM(p.aerial_won), 0) AS aerial_won,
            COALESCE(SUM(p.aerial_lost), 0) AS aerial_lost,
            COALESCE(SUM(p.fouls), 0) AS fouls,
            COALESCE(SUM(p.was_fouled), 0) AS was_fouled,
            COALESCE(SUM(p.total_tackle), 0) AS total_tackle,
            COALESCE(SUM(p.won_tackle), 0) AS won_tackle,
            COALESCE(SUM(p.interception_won), 0) AS interception_won,
            COALESCE(SUM(p.total_clearance), 0) AS total_clearance,
            COALESCE(SUM(p.outfielder_block), 0) AS outfielder_block,
            COALESCE(SUM(p.ball_recovery), 0) AS ball_recovery,
            COALESCE(SUM(p.saves), 0) AS saves,
            COALESCE(SUM(p.saves_inside_box), 0) AS saves_inside_box,
            COALESCE(SUM(p.goals_conceded), 0) AS goals_conceded,
            COALESCE(SUM(p.goals_prevented), 0.0) AS goals_prevented,
            AVG(p.pass_value_normalized) AS pass_value_avg,
            AVG(p.dribble_value_normalized) AS dribble_value_avg,
            AVG(p.defensive_value_normalized) AS defensive_value_avg,
            AVG(p.shot_value_normalized) AS shot_value_avg,
            AVG(p.goalkeeper_value_normalized) AS goalkeeper_value_avg,
            AVG(p.keeper_save_value) AS keeper_save_value_avg
        FROM player_match_stats p
        JOIN dim_players dp ON dp.player_id = p.player_id
        JOIN player_team_pos ptp ON ptp.player_id = p.player_id AND ptp.rn = 1
        JOIN dim_teams_g2 dt ON dt.team_id = ptp.team_id
        LEFT JOIN v_team_match_wide tm ON tm.match_id = p.match_id AND tm.team_id = p.team_id
        WHERE p.minutes_played > 0
        GROUP BY
            p.player_id, dp.name, dp.short_name, ptp.team_id, dt.name,
            ptp.position, dp.height, dp.preferred_foot, dp.country_alpha2
    ),
    enriched AS (
        SELECT
            a.*,
            lm.max_team_matches,
            CAST(ROUND({QUALIFIED_MIN_MINUTES_RATIO} * lm.max_team_matches * 90.0) AS INTEGER) AS min_minutes_threshold,
            (a.minutes_played >= ({QUALIFIED_MIN_MINUTES_RATIO} * lm.max_team_matches * 90.0)) AS is_qualified_sample,
            -- Shotmap NPxG / xGOT integration (own goals excluded)
            COALESCE(ps.npxg, 0.0) AS npxg,
            COALESCE(ps.np_goals, 0) AS np_goals,
            COALESCE(ps.np_shots, 0) AS np_shots,
            COALESCE(ps.shotmap_xgot, 0.0) AS xgot,
            COALESCE(ps.np_xgot, 0.0) AS np_xgot,
            COALESCE(ps.shotmap_xg, 0.0) / NULLIF(ps.shotmap_shots, 0) AS xg_per_shot,
            COALESCE(ps.npxg, 0.0) / NULLIF(ps.np_shots, 0) AS npxg_per_shot,
            COALESCE(ps.np_goals, 0) - COALESCE(ps.npxg, 0.0) AS npg_minus_npxg,
            COALESCE(ps.np_xgot, 0.0) - COALESCE(ps.npxg, 0.0) AS xgot_minus_npxg,
            COALESCE(ps.np_goals, 0) - COALESCE(ps.np_xgot, 0.0) AS npg_minus_np_xgot,
            COALESCE(ps.shotmap_xgot, 0.0) - COALESCE(ps.shotmap_goals, 0) AS xgot_minus_goals,
            -- Standard p90 metrics
            a.goals / NULLIF(a.nineties, 0) AS goals_p90,
            COALESCE(ps.np_goals, 0) / NULLIF(a.nineties, 0) AS np_goals_p90,
            COALESCE(ps.np_goals, 0) / NULLIF(a.nineties, 0) AS npg_p90,
            a.assists / NULLIF(a.nineties, 0) AS assists_p90,
            (a.goals + a.assists) / NULLIF(a.nineties, 0) AS ga_p90,
            COALESCE(ps.shotmap_xg, 0.0) / NULLIF(a.nineties, 0) AS xg_p90,
            COALESCE(ps.npxg, 0.0) / NULLIF(a.nineties, 0) AS npxg_p90,
            COALESCE(ps.shotmap_xgot, 0.0) / NULLIF(a.nineties, 0) AS xgot_p90,
            COALESCE(ps.np_xgot, 0.0) / NULLIF(a.nineties, 0) AS np_xgot_p90,
            a.expected_assists / NULLIF(a.nineties, 0) AS xa_p90,
            (COALESCE(ps.npxg, 0.0) + a.expected_assists) / NULLIF(a.nineties, 0) AS npxg_xa_p90,
            COALESCE(ps.shotmap_shots, 0) / NULLIF(a.nineties, 0) AS shots_p90,
            COALESCE(ps.shotmap_shots, 0) / NULLIF(a.nineties, 0) AS total_shots_p90,
            a.shots_on_target / NULLIF(a.nineties, 0) AS shots_on_target_p90,
            a.big_chance_created / NULLIF(a.nineties, 0) AS big_chance_created_p90,
            a.big_chance_missed / NULLIF(a.nineties, 0) AS big_chance_missed_p90,
            a.touches / NULLIF(a.nineties, 0) AS touches_p90,
            a.total_pass / NULLIF(a.nineties, 0) AS total_pass_p90,
            a.accurate_pass / NULLIF(a.nineties, 0) AS accurate_pass_p90,
            a.key_pass / NULLIF(a.nineties, 0) AS key_pass_p90,
            a.accurate_opp_half_passes / NULLIF(a.nineties, 0) AS acc_opp_half_passes_p90,
            a.accurate_opp_half_passes / NULLIF(a.nineties, 0) AS accurate_opp_half_passes_p90,
            a.accurate_long_balls / NULLIF(a.nineties, 0) AS acc_long_balls_p90,
            a.accurate_long_balls / NULLIF(a.nineties, 0) AS accurate_long_balls_p90,
            a.accurate_cross / NULLIF(a.nineties, 0) AS acc_cross_p90,
            a.progressive_ball_carries_count / NULLIF(a.nineties, 0) AS prog_carries_p90,
            a.progressive_ball_carries_count / NULLIF(a.nineties, 0) AS progressive_ball_carries_p90,
            a.total_ball_carries_distance / NULLIF(a.nineties, 0) AS total_ball_carries_distance_p90,
            a.progressive_ball_carries_distance / NULLIF(a.nineties, 0) AS prog_carries_dist_p90,
            a.total_progression / NULLIF(a.nineties, 0) AS total_progression_p90,
            a.total_contest / NULLIF(a.nineties, 0) AS total_contest_p90,
            a.won_contest / NULLIF(a.nineties, 0) AS won_contest_p90,
            a.duel_won / NULLIF(a.nineties, 0) AS duel_won_p90,
            (a.duel_won + a.duel_lost) / NULLIF(a.nineties, 0) AS duels_contested_p90,
            a.aerial_won / NULLIF(a.nineties, 0) AS aerial_won_p90,
            (a.aerial_won + a.aerial_lost) / NULLIF(a.nineties, 0) AS aerials_contested_p90,
            a.was_fouled / NULLIF(a.nineties, 0) AS was_fouled_p90,
            a.possession_lost_ctrl / NULLIF(a.nineties, 0) AS possession_lost_p90,
            -- Raw defensive p90
            a.total_tackle / NULLIF(a.nineties, 0) AS total_tackle_p90,
            a.won_tackle / NULLIF(a.nineties, 0) AS won_tackle_p90,
            a.interception_won / NULLIF(a.nineties, 0) AS interception_won_p90,
            a.ball_recovery / NULLIF(a.nineties, 0) AS ball_recovery_p90,
            a.total_clearance / NULLIF(a.nineties, 0) AS total_clearance_p90,
            a.outfielder_block / NULLIF(a.nineties, 0) AS outfielder_block_p90,
            a.fouls / NULLIF(a.nineties, 0) AS fouls_p90,
            -- Possession-adjusted (PAdj) defensive p90: metric_p90 * (50.0 / (100.0 - weighted_team_poss))
            (a.total_tackle / NULLIF(a.nineties, 0)) * (50.0 / NULLIF(100.0 - a.weighted_team_poss, 0)) AS total_tackle_padj_p90,
            (a.won_tackle / NULLIF(a.nineties, 0)) * (50.0 / NULLIF(100.0 - a.weighted_team_poss, 0)) AS won_tackle_padj_p90,
            (a.interception_won / NULLIF(a.nineties, 0)) * (50.0 / NULLIF(100.0 - a.weighted_team_poss, 0)) AS interception_won_padj_p90,
            (a.ball_recovery / NULLIF(a.nineties, 0)) * (50.0 / NULLIF(100.0 - a.weighted_team_poss, 0)) AS ball_recovery_padj_p90,
            ((a.total_tackle + a.interception_won + a.ball_recovery) / NULLIF(a.nineties, 0))
                * (50.0 / NULLIF(100.0 - a.weighted_team_poss, 0)) AS def_actions_padj_p90,
            (a.total_clearance / NULLIF(a.nineties, 0)) * (50.0 / NULLIF(100.0 - a.weighted_team_poss, 0)) AS total_clearance_padj_p90,
            (a.outfielder_block / NULLIF(a.nineties, 0)) * (50.0 / NULLIF(100.0 - a.weighted_team_poss, 0)) AS outfielder_block_padj_p90,
            (a.fouls / NULLIF(a.nineties, 0)) * (50.0 / NULLIF(100.0 - a.weighted_team_poss, 0)) AS fouls_padj_p90,
            -- Goalkeeper p90
            a.saves / NULLIF(a.nineties, 0) AS saves_p90,
            a.goals_prevented / NULLIF(a.nineties, 0) AS goals_prevented_p90,
            a.goals_conceded / NULLIF(a.nineties, 0) AS goals_conceded_p90,
            -- Efficiency percentages
            a.accurate_pass * 100.0 / NULLIF(a.total_pass, 0) AS pass_acc_pct,
            a.accurate_opp_half_passes * 100.0 / NULLIF(a.total_opp_half_passes, 0) AS opp_half_pass_acc_pct,
            a.accurate_long_balls * 100.0 / NULLIF(a.total_long_balls, 0) AS long_ball_acc_pct,
            a.accurate_cross * 100.0 / NULLIF(a.total_cross, 0) AS cross_acc_pct,
            a.won_contest * 100.0 / NULLIF(a.total_contest, 0) AS dribble_success_pct,
            a.won_contest * 100.0 / NULLIF(a.total_contest, 0) AS contest_win_pct,
            a.duel_won * 100.0 / NULLIF(a.duel_won + a.duel_lost, 0) AS duel_win_pct,
            a.aerial_won * 100.0 / NULLIF(a.aerial_won + a.aerial_lost, 0) AS aerial_win_pct,
            a.won_tackle * 100.0 / NULLIF(a.total_tackle, 0) AS tackle_win_pct,
            a.saves * 100.0 / NULLIF(a.saves + a.goals_conceded, 0) AS save_pct
        FROM agg a
        CROSS JOIN league_max lm
        LEFT JOIN player_shots ps ON ps.player_id = a.player_id
    )
    SELECT * FROM enriched;
    """,
    # 5. Positional percentiles (G, D, M, F) strictly over is_qualified_sample = TRUE
    """
    CREATE OR REPLACE VIEW v_player_percentiles AS
    SELECT
        player_id,
        player_name,
        team_id,
        team_name,
        position,
        matches_played,
        starts,
        minutes_played,
        avg_rating,
        weighted_team_poss,
        COUNT(*) OVER (PARTITION BY position) AS position_sample_size,
        -- Attacking & finishing percentiles (COALESCE(..., 0.0) on all volume metrics)
        ROUND(PERCENT_RANK() OVER (PARTITION BY position ORDER BY COALESCE(npxg_p90, 0.0)) * 100.0, 1) AS pct_npxg_p90,
        ROUND(PERCENT_RANK() OVER (PARTITION BY position ORDER BY COALESCE(xa_p90, 0.0)) * 100.0, 1) AS pct_xa_p90,
        ROUND(PERCENT_RANK() OVER (PARTITION BY position ORDER BY COALESCE(npxg_xa_p90, 0.0)) * 100.0, 1) AS pct_npxg_xa_p90,
        ROUND(PERCENT_RANK() OVER (PARTITION BY position ORDER BY COALESCE(shots_p90, 0.0)) * 100.0, 1) AS pct_shots_p90,
        ROUND(PERCENT_RANK() OVER (PARTITION BY position ORDER BY COALESCE(big_chance_created_p90, 0.0)) * 100.0, 1) AS pct_big_chance_created_p90,
        ROUND(PERCENT_RANK() OVER (PARTITION BY position ORDER BY COALESCE(key_pass_p90, 0.0)) * 100.0, 1) AS pct_key_pass_p90,
        -- Passing & progression percentiles
        ROUND(PERCENT_RANK() OVER (PARTITION BY position ORDER BY COALESCE(accurate_pass_p90, 0.0)) * 100.0, 1) AS pct_accurate_pass_p90,
        ROUND(PERCENT_RANK() OVER (PARTITION BY position ORDER BY COALESCE(pass_acc_pct, 0.0)) * 100.0, 1) AS pct_pass_acc_pct,
        ROUND(PERCENT_RANK() OVER (PARTITION BY position ORDER BY COALESCE(acc_opp_half_passes_p90, 0.0)) * 100.0, 1) AS pct_acc_opp_half_passes_p90,
        ROUND(PERCENT_RANK() OVER (PARTITION BY position ORDER BY COALESCE(acc_long_balls_p90, 0.0)) * 100.0, 1) AS pct_acc_long_balls_p90,
        ROUND(PERCENT_RANK() OVER (PARTITION BY position ORDER BY COALESCE(acc_cross_p90, 0.0)) * 100.0, 1) AS pct_acc_cross_p90,
        ROUND(PERCENT_RANK() OVER (PARTITION BY position ORDER BY COALESCE(prog_carries_p90, 0.0)) * 100.0, 1) AS pct_prog_carries_p90,
        ROUND(PERCENT_RANK() OVER (PARTITION BY position ORDER BY COALESCE(total_progression_p90, 0.0)) * 100.0, 1) AS pct_total_progression_p90,
        ROUND(PERCENT_RANK() OVER (PARTITION BY position ORDER BY COALESCE(won_contest_p90, 0.0)) * 100.0, 1) AS pct_won_contest_p90,
        -- Duels & PAdj defending percentiles
        ROUND(PERCENT_RANK() OVER (PARTITION BY position ORDER BY COALESCE(duel_won_p90, 0.0)) * 100.0, 1) AS pct_duel_won_p90,
        ROUND(PERCENT_RANK() OVER (PARTITION BY position ORDER BY COALESCE(duel_win_pct, 0.0)) * 100.0, 1) AS pct_duel_win_pct,
        ROUND(PERCENT_RANK() OVER (PARTITION BY position ORDER BY COALESCE(aerial_won_p90, 0.0)) * 100.0, 1) AS pct_aerial_won_p90,
        ROUND(PERCENT_RANK() OVER (PARTITION BY position ORDER BY COALESCE(aerial_win_pct, 0.0)) * 100.0, 1) AS pct_aerial_win_pct,
        ROUND(PERCENT_RANK() OVER (PARTITION BY position ORDER BY COALESCE(total_tackle_padj_p90, 0.0)) * 100.0, 1) AS pct_total_tackle_padj_p90,
        ROUND(PERCENT_RANK() OVER (PARTITION BY position ORDER BY COALESCE(won_tackle_padj_p90, 0.0)) * 100.0, 1) AS pct_won_tackle_padj_p90,
        ROUND(PERCENT_RANK() OVER (PARTITION BY position ORDER BY COALESCE(interception_won_padj_p90, 0.0)) * 100.0, 1) AS pct_interception_won_padj_p90,
        ROUND(PERCENT_RANK() OVER (PARTITION BY position ORDER BY COALESCE(ball_recovery_padj_p90, 0.0)) * 100.0, 1) AS pct_ball_recovery_padj_p90,
        ROUND(PERCENT_RANK() OVER (PARTITION BY position ORDER BY COALESCE(total_clearance_padj_p90, 0.0)) * 100.0, 1) AS pct_total_clearance_padj_p90,
        ROUND(PERCENT_RANK() OVER (PARTITION BY position ORDER BY COALESCE(outfielder_block_padj_p90, 0.0)) * 100.0, 1) AS pct_outfielder_block_padj_p90,
        -- Fewer fouls committed = higher percentile (inverted)
        ROUND(PERCENT_RANK() OVER (PARTITION BY position ORDER BY COALESCE(fouls_padj_p90, 0.0) DESC) * 100.0, 1) AS pct_fouls_padj_low,
        -- Goalkeeping percentiles
        ROUND(PERCENT_RANK() OVER (PARTITION BY position ORDER BY COALESCE(goals_prevented_p90, 0.0)) * 100.0, 1) AS pct_goals_prevented_p90,
        ROUND(PERCENT_RANK() OVER (PARTITION BY position ORDER BY COALESCE(save_pct, 0.0)) * 100.0, 1) AS pct_save_pct,
        -- Overall rating percentile
        ROUND(PERCENT_RANK() OVER (PARTITION BY position ORDER BY COALESCE(avg_rating, 0.0)) * 100.0, 1) AS pct_avg_rating
    FROM v_player_season_p90
    WHERE is_qualified_sample = TRUE;
    """,
]

BI_EXPORT_OBJECTS: list[str] = [
    "dim_teams_g2",
    "dim_players",
    "matches",
    "shots",
    "v_team_match_wide",
    "v_team_season_summary",
    "v_player_season_p90",
    "v_player_percentiles",
]


def export_star_schema(
    con: duckdb.DuckDBPyConnection,
    exports_dir: Path = EXPORTS_DIR,
    export_csv: bool = True,
) -> None:
    """Export BI star-schema tables & views to Parquet (and optionally CSV)."""
    parquet_dir = exports_dir / "parquet"
    csv_dir = exports_dir / "csv"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    if export_csv:
        csv_dir.mkdir(parents=True, exist_ok=True)

    for obj in BI_EXPORT_OBJECTS:
        pq_path = parquet_dir / f"{obj}.parquet"
        con.execute(f"COPY (SELECT * FROM {obj}) TO '{pq_path.as_posix()}' (FORMAT PARQUET)")
        row_cnt = con.execute(f"SELECT COUNT(*) FROM {obj}").fetchone()[0]
        if export_csv:
            csv_path = csv_dir / f"{obj}.csv"
            con.execute(f"COPY (SELECT * FROM {obj}) TO '{csv_path.as_posix()}' (HEADER, DELIMITER ',')")
        logger.info("Exported %-24s : %6d rows -> parquet%s", obj, row_cnt, " + csv" if export_csv else "")


def build_analytics(
    db_path: Path = DB_PATH,
    exports_dir: Path = EXPORTS_DIR,
    n_sims: int = MONTE_CARLO_SIMS,
    seed: int = MONTE_CARLO_SEED,
    export_csv: bool = True,
) -> None:
    """Run full analytical build: Monte Carlo xPts -> SQL views -> BI exports."""
    ensure_directories()
    with get_connection(db_path) as con:
        n_xpts = materialize_match_xpts(con, n_sims=n_sims, seed=seed)
        logger.info("Materialized match_xpts (%d team-match rows, %d sims, seed=%d).", n_xpts, n_sims, seed)

        for sql in ANALYTICS_VIEWS_SQL:
            con.execute(sql)
        logger.info("Created/refreshed %d analytical views in DuckDB.", len(ANALYTICS_VIEWS_SQL))

        export_star_schema(con, exports_dir=exports_dir, export_csv=export_csv)

    logger.info("Analytical build complete.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build DuckDB analytical layer and BI exports.")
    parser.add_argument("--sims", type=int, default=MONTE_CARLO_SIMS, help="Monte Carlo simulations per match.")
    parser.add_argument("--seed", type=int, default=MONTE_CARLO_SEED, help="Random seed for Monte Carlo.")
    parser.add_argument("--no-csv", action="store_true", help="Export Parquet only (skip CSV).")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_analytics(n_sims=args.sims, seed=args.seed, export_csv=not args.no_csv)
