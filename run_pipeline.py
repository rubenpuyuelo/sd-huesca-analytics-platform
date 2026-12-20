"""Production pipeline orchestrator for SD Huesca Scouting & Analytics.

Sequentially runs:
  1. ingest_league.py       (incremental SofaScore Playwright scraper -> data/raw/)
  2. load_raw_to_db.py      (idempotent Raw JSON -> DuckDB)
  3. build_analytics.py     (Monte Carlo xPts + SQL views + BI Parquet/CSV exports)
  4. scouting_engine.py     (tactical roles + role percentiles + cosine similarity)
  5. generate_report_pack.py (SD Huesca mplsoccer PNG report pack -> outputs/viz/)

Followed by an automatic post-run DuckDB integrity audit.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import duckdb

from src.config import COMPETITIONS, DB_PATH
from src.etl.build_analytics import build_analytics
from src.etl.deep_analysis import run_deep_analysis
from src.etl.load_raw_to_db import load_competition_to_db
from src.etl.prematch_scouting import run_prematch_scouting
from src.etl.team_styles import build_team_playstyles
from src.etl.scouting_engine import run_scouting_engine
from src.scraper.ingest_league import run_ingestion
from src.viz.build_tv_onoff_html import build_offline_tv_html
from src.viz.generate_report_pack import generate_huesca_pack

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pipeline")


def _count_matches_in_db(db_path: Path) -> int:
    if not db_path.exists():
        return 0
    try:
        with duckdb.connect(str(db_path), read_only=True) as con:
            tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
            if "matches" not in tables:
                return 0
            return int(con.execute("SELECT COUNT(*) FROM matches").fetchone()[0])
    except Exception:
        return 0


def run_integrity_audit(db_path: Path, matches_before: int, elapsed_sec: float) -> bool:
    """Run final DuckDB integrity checks and print a concise production summary."""
    with duckdb.connect(str(db_path), read_only=True) as con:
        total_matches, min_r, max_r = con.execute(
            "SELECT COUNT(*), MIN(round_number), MAX(round_number) FROM matches"
        ).fetchone()

        shots_check = con.execute(
            """
            WITH s AS (
                SELECT match_id,
                       COUNT(*) FILTER (WHERE NOT COALESCE(is_own_goal, FALSE)) AS non_og_shots,
                       COUNT(*) FILTER (WHERE is_goal) AS shotmap_goals
                FROM shots GROUP BY match_id
            ),
            ts AS (
                SELECT match_id, SUM(value_num) AS team_shots
                FROM team_match_stats
                WHERE period = 'ALL' AND stat_key = 'totalShotsOnGoal'
                GROUP BY match_id
            )
            SELECT COUNT(*) AS checked,
                   SUM(CASE WHEN s.non_og_shots = ts.team_shots THEN 1 ELSE 0 END) AS exact_shots,
                   SUM(CASE WHEN s.shotmap_goals = (m.home_score + m.away_score) THEN 1 ELSE 0 END) AS exact_goals
            FROM matches m
            JOIN s ON s.match_id = m.match_id
            JOIN ts ON ts.match_id = m.match_id
            """
        ).fetchone()

        unmapped_keys = int(
            con.execute(
                "SELECT COUNT(*) FROM player_match_stats WHERE extra_stats_json IS NOT NULL"
            ).fetchone()[0]
        )
        qualified_players = int(
            con.execute("SELECT COUNT(*) FROM v_player_role_percentiles").fetchone()[0]
        )
        sim_rows = int(
            con.execute("SELECT COUNT(*) FROM huesca_scouting_similarity").fetchone()[0]
        )

    new_matches = int(total_matches) - matches_before
    checked, exact_shots, exact_goals = int(shots_check[0]), int(shots_check[1]), int(shots_check[2])
    shots_ok = (checked == int(total_matches)) and (exact_shots == checked) and (exact_goals == checked)

    print("\n" + "=" * 68)
    print("  SD HUESCA SCOUTING PIPELINE — RESUMEN DE EJECUCIÓN E INTEGRIDAD")
    print("=" * 68)
    print(f"  Partidos totales en DuckDB     : {total_matches} (J{min_r}–J{max_r})")
    print(f"  Partidos nuevos ingestados     : {new_matches:+d}")
    print(f"  Reconciliación shots vs Opta   : {exact_shots}/{checked} exactos | goles: {exact_goals}/{checked}")
    print(f"  Claves Opta sin mapear (extra) : {unmapped_keys}")
    print(f"  Jugadores cualificados (roles) : {qualified_players} | filas similitud Huesca: {sim_rows}")
    print(f"  Tiempo total de ejecución      : {elapsed_sec:.2f} s")
    print(f"  Estado de integridad           : {'OK' if shots_ok else 'REVISAR DISCREPANCIAS'}")
    print("=" * 68 + "\n")
    return shots_ok


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end SD Huesca Scouting & Analytics pipeline orchestrator."
    )
    parser.add_argument(
        "--competition",
        default="1rfef_2627",
        choices=list(COMPETITIONS.keys()),
        help="Competition key from src.config.COMPETITIONS.",
    )
    parser.add_argument(
        "--skip-scrape",
        action="store_true",
        help="Skip Playwright scraping step and reprocess existing data/raw/.",
    )
    parser.add_argument(
        "--skip-viz",
        action="store_true",
        help="Skip generating static PNG report pack in outputs/viz/.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max pending matches to scrape in this run.",
    )
    parser.add_argument(
        "--use-cached-calendar",
        action="store_true",
        help="Reuse cached standings/events JSON when scraping.",
    )
    parser.add_argument(
        "--no-csv",
        action="store_true",
        help="Export Parquet only (skip CSV copies).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    comp = COMPETITIONS[args.competition]
    t0 = time.perf_counter()
    matches_before = _count_matches_in_db(DB_PATH)

    if not args.skip_scrape:
        logger.info("[1/5] Running incremental SofaScore scraper...")
        run_ingestion(
            comp=comp,
            limit=args.limit,
            use_cached_calendar=args.use_cached_calendar,
        )
    else:
        logger.info("[1/5] Skipping scrape (--skip-scrape).")

    logger.info("[2/5] Loading Raw JSON -> DuckDB...")
    load_competition_to_db(comp=comp, db_path=DB_PATH)

    logger.info("[3/5] Building Monte Carlo xPts, SQL views, and BI exports...")
    build_analytics(db_path=DB_PATH, export_csv=not args.no_csv)

    logger.info("[4/6] Running tactical role classifier and scouting similarity engine...")
    run_scouting_engine(comp=comp, db_path=DB_PATH, export_csv=not args.no_csv)

    logger.info("[5/7] Running deep tactical & On/Off analysis (v2.5)...")
    run_deep_analysis(db_path=DB_PATH, export_csv=not args.no_csv)

    logger.info("[6/8] Building league-wide pre-match scouting views...")
    run_prematch_scouting(db_path=DB_PATH, export_csv=not args.no_csv)

    logger.info("[7/8] Building team playstyle & tactical identity profiles...")
    build_team_playstyles(db_path=DB_PATH, export_csv=not args.no_csv)

    if not args.skip_viz:
        logger.info("[8/8] Generating SD Huesca tactical visual pack & offline TV HTML...")
        generate_huesca_pack()
        build_offline_tv_html(db_path=DB_PATH)
    else:
        logger.info("[8/8] Skipping visual pack (--skip-viz).")

    elapsed = time.perf_counter() - t0
    ok = run_integrity_audit(DB_PATH, matches_before=matches_before, elapsed_sec=elapsed)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
