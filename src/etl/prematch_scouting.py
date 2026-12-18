"""League-wide tactical generalization for Pre-Match Opponent Scouting (v2.5).

Builds and exports to DuckDB + data/exports/parquet/:
  - v_league_shot_situations : 20 teams x splits (ALL, HOME, AWAY) x 4 situations
                               (open_play, set_piece, fast_break, penalty) with 1st-20th rankings
  - v_league_time_bands      : 20 teams x 6 15-min bands (0-15 ... 76-90+) with NPxG/NPxGA/NPxGD & rankings
"""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb

from src.config import DB_PATH, EXPORTS_DIR
from src.db.schema import get_connection

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

LEAGUE_PREMATCH_VIEWS_SQL: list[str] = [
    # 1. League-wide shot situations across ALL 20 teams x (ALL, HOME, AWAY) x (open_play, set_piece, fast_break, penalty)
    """
    CREATE OR REPLACE VIEW v_league_shot_situations AS
    WITH team_matches AS (
        SELECT 'ALL' AS split, team_id, team_name, COUNT(*) AS matches
        FROM v_team_match_wide
        GROUP BY team_id, team_name
        UNION ALL
        SELECT 'HOME' AS split, team_id, team_name, COUNT(*) AS matches
        FROM v_team_match_wide
        WHERE is_home = TRUE
        GROUP BY team_id, team_name
        UNION ALL
        SELECT 'AWAY' AS split, team_id, team_name, COUNT(*) AS matches
        FROM v_team_match_wide
        WHERE is_home = FALSE
        GROUP BY team_id, team_name
    ),
    situations AS (
        SELECT * FROM (VALUES
            ('open_play',  'Jugada abierta', 1),
            ('set_piece',  'Balón parado',   2),
            ('fast_break', 'Transición',     3),
            ('penalty',    'Penalti',        4)
        ) AS t(situation_key, situation_label, sort_order)
    ),
    shots_clean AS (
        SELECT
            s.match_id,
            s.team_id AS shooter_team_id,
            CASE WHEN s.team_id = m.home_team_id THEN m.away_team_id ELSE m.home_team_id END AS defender_team_id,
            CASE WHEN s.team_id = m.home_team_id THEN 'HOME' ELSE 'AWAY' END AS shooter_venue,
            CASE WHEN s.team_id = m.home_team_id THEN 'AWAY' ELSE 'HOME' END AS defender_venue,
            CASE
                WHEN LOWER(COALESCE(s.situation, '')) IN ('assisted', 'regular') THEN 'open_play'
                WHEN LOWER(COALESCE(s.situation, '')) IN ('corner', 'set-piece', 'free-kick', 'throw-in-set-piece') THEN 'set_piece'
                WHEN LOWER(COALESCE(s.situation, '')) = 'fast-break' THEN 'fast_break'
                WHEN LOWER(COALESCE(s.situation, '')) = 'penalty' THEN 'penalty'
                ELSE 'open_play'
            END AS situation_key,
            COALESCE(s.xg, 0.0) AS xg,
            CASE WHEN s.is_goal THEN 1 ELSE 0 END AS is_goal
        FROM shots s
        JOIN matches m ON m.match_id = s.match_id
        WHERE NOT COALESCE(s.is_own_goal, FALSE)
    ),
    for_agg AS (
        SELECT 'ALL' AS split, shooter_team_id AS team_id, situation_key,
               COUNT(*) AS shots_for, SUM(xg) AS xg_for, SUM(is_goal) AS goals_for
        FROM shots_clean GROUP BY shooter_team_id, situation_key
        UNION ALL
        SELECT shooter_venue AS split, shooter_team_id AS team_id, situation_key,
               COUNT(*) AS shots_for, SUM(xg) AS xg_for, SUM(is_goal) AS goals_for
        FROM shots_clean GROUP BY shooter_venue, shooter_team_id, situation_key
    ),
    against_agg AS (
        SELECT 'ALL' AS split, defender_team_id AS team_id, situation_key,
               COUNT(*) AS shots_against, SUM(xg) AS xg_against, SUM(is_goal) AS goals_against
        FROM shots_clean GROUP BY defender_team_id, situation_key
        UNION ALL
        SELECT defender_venue AS split, defender_team_id AS team_id, situation_key,
               COUNT(*) AS shots_against, SUM(xg) AS xg_against, SUM(is_goal) AS goals_against
        FROM shots_clean GROUP BY defender_venue, defender_team_id, situation_key
    ),
    joined AS (
        SELECT
            tm.split,
            tm.team_id,
            tm.team_name,
            tm.matches,
            sit.situation_key,
            sit.situation_label,
            sit.sort_order,
            COALESCE(f.shots_for, 0) AS shots_for,
            ROUND(COALESCE(f.shots_for, 0) * 1.0 / NULLIF(tm.matches, 0), 2) AS shots_for_pm,
            ROUND(COALESCE(f.xg_for, 0.0), 2) AS xg_for,
            ROUND(COALESCE(f.xg_for, 0.0) / NULLIF(tm.matches, 0), 3) AS xg_for_pm,
            COALESCE(f.goals_for, 0) AS goals_for,
            COALESCE(a.shots_against, 0) AS shots_against,
            ROUND(COALESCE(a.shots_against, 0) * 1.0 / NULLIF(tm.matches, 0), 2) AS shots_against_pm,
            ROUND(COALESCE(a.xg_against, 0.0), 2) AS xg_against,
            ROUND(COALESCE(a.xg_against, 0.0) / NULLIF(tm.matches, 0), 3) AS xg_against_pm,
            COALESCE(a.goals_against, 0) AS goals_against,
            ROUND(COALESCE(f.xg_for, 0.0) - COALESCE(a.xg_against, 0.0), 2) AS xg_diff,
            ROUND((COALESCE(f.xg_for, 0.0) - COALESCE(a.xg_against, 0.0)) / NULLIF(tm.matches, 0), 3) AS xg_diff_pm
        FROM team_matches tm
        CROSS JOIN situations sit
        LEFT JOIN for_agg f
               ON f.split = tm.split AND f.team_id = tm.team_id AND f.situation_key = sit.situation_key
        LEFT JOIN against_agg a
               ON a.split = tm.split AND a.team_id = tm.team_id AND a.situation_key = sit.situation_key
    )
    SELECT
        j.*,
        RANK() OVER (PARTITION BY split, situation_key ORDER BY xg_for_pm DESC) AS rank_xg_for,
        RANK() OVER (PARTITION BY split, situation_key ORDER BY xg_against_pm ASC) AS rank_xg_against,
        RANK() OVER (PARTITION BY split, situation_key ORDER BY xg_diff_pm DESC) AS rank_xg_diff
    FROM joined j;
    """,
    # 2. League-wide 15-minute time bands across ALL 20 teams (NPxG, NPxGA, NPxGD + 1st-20th rankings)
    """
    CREATE OR REPLACE VIEW v_league_time_bands AS
    WITH team_matches AS (
        SELECT team_id, team_name, COUNT(*) AS matches
        FROM v_team_match_wide
        GROUP BY team_id, team_name
    ),
    bands AS (
        SELECT * FROM (VALUES
            ('0-15',   1),
            ('16-30',  2),
            ('31-45+', 3),
            ('46-60',  4),
            ('61-75',  5),
            ('76-90+', 6)
        ) AS t(time_band, sort_order)
    ),
    shots_np AS (
        SELECT
            s.team_id AS shooter_team_id,
            CASE WHEN s.team_id = m.home_team_id THEN m.away_team_id ELSE m.home_team_id END AS defender_team_id,
            CASE
                WHEN s.time <= 15 THEN '0-15'
                WHEN s.time <= 30 THEN '16-30'
                WHEN s.time <= 45 THEN '31-45+'
                WHEN s.time <= 60 THEN '46-60'
                WHEN s.time <= 75 THEN '61-75'
                ELSE '76-90+'
            END AS time_band,
            COALESCE(s.xg, 0.0) AS xg,
            CASE WHEN s.is_goal THEN 1 ELSE 0 END AS is_goal
        FROM shots s
        JOIN matches m ON m.match_id = s.match_id
        WHERE NOT COALESCE(s.is_own_goal, FALSE)
          AND COALESCE(s.situation, '') != 'penalty'
    ),
    for_agg AS (
        SELECT shooter_team_id AS team_id, time_band,
               COUNT(*) AS shots_for, SUM(xg) AS npxg, SUM(is_goal) AS goals_for
        FROM shots_np GROUP BY shooter_team_id, time_band
    ),
    against_agg AS (
        SELECT defender_team_id AS team_id, time_band,
               COUNT(*) AS shots_against, SUM(xg) AS npxga, SUM(is_goal) AS goals_against
        FROM shots_np GROUP BY defender_team_id, time_band
    ),
    joined AS (
        SELECT
            tm.team_id,
            tm.team_name,
            tm.matches,
            b.time_band,
            b.sort_order,
            ROUND(COALESCE(f.npxg, 0.0), 2) AS npxg,
            ROUND(COALESCE(a.npxga, 0.0), 2) AS npxga,
            ROUND(COALESCE(f.npxg, 0.0) - COALESCE(a.npxga, 0.0), 2) AS npxgd,
            ROUND(COALESCE(f.npxg, 0.0) / NULLIF(tm.matches, 0), 3) AS npxg_pm,
            ROUND(COALESCE(a.npxga, 0.0) / NULLIF(tm.matches, 0), 3) AS npxga_pm,
            ROUND((COALESCE(f.npxg, 0.0) - COALESCE(a.npxga, 0.0)) / NULLIF(tm.matches, 0), 3) AS npxgd_pm,
            COALESCE(f.shots_for, 0) AS shots_for,
            COALESCE(a.shots_against, 0) AS shots_against,
            COALESCE(f.goals_for, 0) AS goals_for,
            COALESCE(a.goals_against, 0) AS goals_against
        FROM team_matches tm
        CROSS JOIN bands b
        LEFT JOIN for_agg f ON f.team_id = tm.team_id AND f.time_band = b.time_band
        LEFT JOIN against_agg a ON a.team_id = tm.team_id AND a.time_band = b.time_band
    )
    SELECT
        j.*,
        RANK() OVER (PARTITION BY time_band ORDER BY npxg DESC) AS rank_npxg,
        RANK() OVER (PARTITION BY time_band ORDER BY npxga ASC) AS rank_npxga,
        RANK() OVER (PARTITION BY time_band ORDER BY npxgd DESC) AS rank_npxgd
    FROM joined j;
    """,
]


def run_prematch_scouting(
    db_path: Path = DB_PATH,
    exports_dir: Path = EXPORTS_DIR,
    export_csv: bool = True,
) -> None:
    """Create league-wide pre-match scouting views in DuckDB and export to Parquet/CSV."""
    with get_connection(db_path) as con:
        for sql in LEAGUE_PREMATCH_VIEWS_SQL:
            con.execute(sql)

        parquet_dir = exports_dir / "parquet"
        csv_dir = exports_dir / "csv"
        parquet_dir.mkdir(parents=True, exist_ok=True)
        if export_csv:
            csv_dir.mkdir(parents=True, exist_ok=True)

        for obj in ("v_league_shot_situations", "v_league_time_bands"):
            pq_path = parquet_dir / f"{obj}.parquet"
            con.execute(f"COPY (SELECT * FROM {obj}) TO '{pq_path.as_posix()}' (FORMAT PARQUET)")
            cnt = con.execute(f"SELECT COUNT(*) FROM {obj}").fetchone()[0]
            if export_csv:
                csv_path = csv_dir / f"{obj}.csv"
                con.execute(f"COPY (SELECT * FROM {obj}) TO '{csv_path.as_posix()}' (HEADER, DELIMITER ',')")
            logger.info("Created & exported %-26s : %4d rows", obj, cnt)


if __name__ == "__main__":
    run_prematch_scouting()
