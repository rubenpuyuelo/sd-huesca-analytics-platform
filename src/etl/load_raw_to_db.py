"""Idempotent ETL loader: transforms Raw SofaScore JSON files into DuckDB tables."""

from __future__ import annotations

import argparse
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from src.config import COMPETITIONS, CompetitionConfig, DB_PATH
from src.db.schema import FLOAT_PLAYER_COLS, PLAYER_STAT_COLUMN_MAP, get_connection, init_db
from src.scraper.sofascore_client import read_json_if_valid

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        cleaned = val.strip().replace("%", "").replace(",", ".")
        try:
            return float(cleaned)
        except ValueError:
            return None
    return None


def _to_int(val: Any) -> int | None:
    f = _to_float(val)
    return int(round(f)) if f is not None else None


def _slugify_key(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")


def _upsert_df(con: duckdb.DuckDBPyConnection, table: str, df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    cols = ", ".join(df.columns)
    con.register("_tmp_upsert_df", df)
    try:
        con.execute(f"INSERT OR REPLACE INTO {table} ({cols}) SELECT {cols} FROM _tmp_upsert_df")
    finally:
        con.unregister("_tmp_upsert_df")
    return len(df)


def parse_standings(
    standings_data: dict[str, Any],
    comp: CompetitionConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract dim_competitions and dim_teams rows from standings_total.json."""
    comp_rows: list[dict[str, Any]] = []
    team_rows: dict[int, dict[str, Any]] = {}

    for block in standings_data.get("standings", []):
        t = block.get("tournament") or {}
        ut = t.get("uniqueTournament") or {}
        t_id = t.get("id")
        group_name = t.get("name")
        if t_id is not None:
            comp_rows.append(
                {
                    "unique_tournament_id": comp.unique_tournament_id,
                    "season_id": comp.season_id,
                    "tournament_id": int(t_id),
                    "competition_name": ut.get("name") or comp.name,
                    "group_name": group_name,
                    "season_year": None,
                }
            )
        for row in block.get("rows", []):
            team = row.get("team") or {}
            tid = team.get("id")
            if tid is None:
                continue
            team_rows[int(tid)] = {
                "team_id": int(tid),
                "unique_tournament_id": comp.unique_tournament_id,
                "season_id": comp.season_id,
                "tournament_id": int(t_id) if t_id is not None else None,
                "group_name": group_name,
                "name": team.get("name") or "",
                "short_name": team.get("shortName"),
                "slug": team.get("slug"),
            }

    return comp_rows, list(team_rows.values())


def load_competition_to_db(comp: CompetitionConfig, db_path: Path = DB_PATH) -> None:
    """Load all raw JSON data for a competition/season into DuckDB idempotently."""
    init_db(db_path)
    season_dir = comp.raw_season_dir
    matches_root = season_dir / "matches"

    if not matches_root.exists():
        logger.warning("No raw matches directory found at %s", matches_root)
        return

    comp_rows: list[dict[str, Any]] = []
    team_rows: list[dict[str, Any]] = []

    standings_data = read_json_if_valid(season_dir / "standings_total.json")
    if standings_data:
        comp_rows, team_rows = parse_standings(standings_data, comp)

    match_rows: list[dict[str, Any]] = []
    team_stat_rows: list[dict[str, Any]] = []
    player_dim_map: dict[int, dict[str, Any]] = {}
    player_stat_rows: list[dict[str, Any]] = []
    shot_rows: list[dict[str, Any]] = []
    heatmap_rows: list[dict[str, Any]] = []
    incident_rows: list[dict[str, Any]] = []
    momentum_rows: list[dict[str, Any]] = []

    match_dirs = sorted(
        [d for d in matches_root.iterdir() if d.is_dir() and d.name.isdigit()],
        key=lambda p: int(p.name),
    )
    logger.info("Parsing %d raw match folders from %s ...", len(match_dirs), matches_root)

    for m_dir in match_dirs:
        ev = read_json_if_valid(m_dir / "event.json")
        if not ev:
            logger.warning("Skipping %s: missing or invalid event.json", m_dir.name)
            continue

        match_id = int(ev["id"])
        home_team = ev.get("homeTeam") or {}
        away_team = ev.get("awayTeam") or {}
        home_team_id = int(home_team["id"])
        away_team_id = int(away_team["id"])
        tournament = ev.get("tournament") or {}
        ut_id = int((tournament.get("uniqueTournament") or {}).get("id") or comp.unique_tournament_id)
        season_id = int((ev.get("season") or {}).get("id") or comp.season_id)
        tournament_id = tournament.get("id")
        start_ts = ev.get("startTimestamp")
        match_date = (
            datetime.fromtimestamp(start_ts, tz=timezone.utc).date() if start_ts else None
        )

        home_score_obj = ev.get("homeScore") or {}
        away_score_obj = ev.get("awayScore") or {}

        lineups = read_json_if_valid(m_dir / "lineups.json")
        stats_data = read_json_if_valid(m_dir / "statistics.json")
        shotmap_data = read_json_if_valid(m_dir / "shotmap.json")
        incidents_data = read_json_if_valid(m_dir / "incidents.json")
        graph_data = read_json_if_valid(m_dir / "graph.json")

        # Treat cached 404 markers as absent
        if lineups and lineups.get("_not_found"):
            lineups = None
        if stats_data and stats_data.get("_not_found"):
            stats_data = None
        if shotmap_data and shotmap_data.get("_not_found"):
            shotmap_data = None
        if incidents_data and incidents_data.get("_not_found"):
            incidents_data = None
        if graph_data and graph_data.get("_not_found"):
            graph_data = None

        match_rows.append(
            {
                "match_id": match_id,
                "unique_tournament_id": ut_id,
                "season_id": season_id,
                "tournament_id": int(tournament_id) if tournament_id is not None else None,
                "round_number": _to_int((ev.get("roundInfo") or {}).get("round")),
                "start_timestamp": int(start_ts) if start_ts is not None else None,
                "match_date": match_date,
                "status_type": (ev.get("status") or {}).get("type"),
                "home_team_id": home_team_id,
                "away_team_id": away_team_id,
                "home_score": _to_int(home_score_obj.get("current")),
                "away_score": _to_int(away_score_obj.get("current")),
                "home_score_ht": _to_int(home_score_obj.get("period1")),
                "away_score_ht": _to_int(away_score_obj.get("period1")),
                "winner_code": _to_int(ev.get("winnerCode")),
                "has_lineups": lineups is not None,
                "has_statistics": bool(stats_data and stats_data.get("statistics")),
                "has_shotmap": bool(shotmap_data and shotmap_data.get("shotmap")),
                "has_incidents": bool(incidents_data and incidents_data.get("incidents")),
                "has_graph": bool(graph_data and graph_data.get("graphPoints")),
            }
        )

        # 1. Team match statistics (long format)
        if stats_data and stats_data.get("statistics"):
            for period_block in stats_data["statistics"]:
                period = str(period_block.get("period") or "ALL")
                for group_block in period_block.get("groups", []):
                    group_name = group_block.get("groupName")
                    for item in group_block.get("statisticsItems", []):
                        stat_name = item.get("name") or ""
                        stat_key = item.get("key") or _slugify_key(stat_name)
                        if not stat_key:
                            continue

                        team_stat_rows.append(
                            {
                                "match_id": match_id,
                                "team_id": home_team_id,
                                "is_home": True,
                                "period": period,
                                "stat_group": group_name,
                                "stat_key": stat_key,
                                "stat_name": stat_name,
                                "value_num": _to_float(item.get("homeValue", item.get("home"))),
                                "value_total": _to_float(item.get("homeTotal")),
                                "raw_text": str(item.get("home")) if item.get("home") is not None else None,
                            }
                        )
                        team_stat_rows.append(
                            {
                                "match_id": match_id,
                                "team_id": away_team_id,
                                "is_home": False,
                                "period": period,
                                "stat_group": group_name,
                                "stat_key": stat_key,
                                "stat_name": stat_name,
                                "value_num": _to_float(item.get("awayValue", item.get("away"))),
                                "value_total": _to_float(item.get("awayTotal")),
                                "raw_text": str(item.get("away")) if item.get("away") is not None else None,
                            }
                        )

        # 2. Lineups -> dim_players + player_match_stats
        player_to_team: dict[int, int] = {}
        if lineups:
            for side, tid, is_home in (
                ("home", home_team_id, True),
                ("away", away_team_id, False),
            ):
                for p_entry in (lineups.get(side) or {}).get("players", []):
                    player = p_entry.get("player") or {}
                    pid = player.get("id")
                    if pid is None:
                        continue
                    pid = int(pid)
                    player_to_team[pid] = tid

                    country = player.get("country") or {}
                    player_dim_map[pid] = {
                        "player_id": pid,
                        "name": player.get("name") or "",
                        "short_name": player.get("shortName"),
                        "slug": player.get("slug"),
                        "position": p_entry.get("position") or player.get("position"),
                        "height": _to_int(player.get("height")),
                        "preferred_foot": player.get("preferredFoot"),
                        "date_of_birth_ts": _to_int(player.get("dateOfBirthTimestamp")),
                        "country_alpha2": country.get("alpha2"),
                    }

                    stats = p_entry.get("statistics") or {}
                    # Only load players who actually played (minutesPlayed > 0)
                    if not stats or (_to_int(stats.get("minutesPlayed")) or 0) <= 0:
                        continue

                    row: dict[str, Any] = {
                        "match_id": match_id,
                        "player_id": pid,
                        "team_id": tid,
                        "is_home": is_home,
                        "starter": not bool(p_entry.get("substitute", False)),
                        "position": p_entry.get("position") or player.get("position"),
                        "shirt_number": _to_int(p_entry.get("shirtNumber")),
                        "captain": bool(p_entry.get("captain", False)),
                    }

                    extra: dict[str, Any] = {}
                    for raw_key, raw_val in stats.items():
                        if raw_key in PLAYER_STAT_COLUMN_MAP:
                            col = PLAYER_STAT_COLUMN_MAP[raw_key]
                            row[col] = _to_float(raw_val) if col in FLOAT_PLAYER_COLS else _to_int(raw_val)
                        elif raw_key not in ("ratingVersions", "statisticsType"):
                            extra[raw_key] = raw_val

                    # Ensure every mapped column exists in the dict
                    for col in PLAYER_STAT_COLUMN_MAP.values():
                        row.setdefault(col, None)

                    row["extra_stats_json"] = json.dumps(extra, ensure_ascii=False) if extra else None
                    player_stat_rows.append(row)

        # 3. Shotmap -> shots
        # SofaScore sometimes merges a legacy live feed (without `goalkeeper`) alongside the
        # official Opta feed (with `goalkeeper`). Prefer the Opta feed whenever present.
        if shotmap_data and shotmap_data.get("shotmap"):
            raw_shots = shotmap_data["shotmap"]
            opta_shots = [sh for sh in raw_shots if "goalkeeper" in sh]
            clean_shots = opta_shots if opta_shots else raw_shots

            for idx, sh in enumerate(clean_shots):
                is_home = bool(sh.get("isHome"))
                p_coords = sh.get("playerCoordinates") or {}
                gm_coords = sh.get("goalMouthCoordinates") or {}
                blk_coords = sh.get("blockCoordinates") or {}
                shot_type = sh.get("shotType")
                goal_type = sh.get("goalType")
                shot_rows.append(
                    {
                        "match_id": match_id,
                        "shot_id": int(sh.get("id", idx)),
                        "player_id": _to_int((sh.get("player") or {}).get("id")),
                        "team_id": home_team_id if is_home else away_team_id,
                        "is_home": is_home,
                        "time": _to_int(sh.get("time")),
                        "added_time": _to_int(sh.get("addedTime")),
                        "shot_type": shot_type,
                        "situation": sh.get("situation"),
                        "body_part": sh.get("bodyPart"),
                        "goal_mouth_location": sh.get("goalMouthLocation"),
                        "xg": _to_float(sh.get("xg")),
                        "xgot": _to_float(sh.get("xgot")),
                        "x": _to_float(p_coords.get("x")),
                        "y": _to_float(p_coords.get("y")),
                        "goal_mouth_y": _to_float(gm_coords.get("y")),
                        "goal_mouth_z": _to_float(gm_coords.get("z")),
                        "block_x": _to_float(blk_coords.get("x")),
                        "block_y": _to_float(blk_coords.get("y")),
                        "goal_type": goal_type,
                        "is_goal": shot_type == "goal",
                        "is_own_goal": goal_type == "own",
                    }
                )

        # 4. Heatmaps -> heatmaps
        hm_dir = m_dir / "heatmaps"
        if hm_dir.exists():
            for hm_file in sorted(hm_dir.glob("*.json")):
                if not hm_file.stem.isdigit():
                    continue
                hm_data = read_json_if_valid(hm_file)
                if not hm_data or hm_data.get("_not_found"):
                    continue
                pid = int(hm_file.stem)
                tid = player_to_team.get(pid, -1)
                for pt_idx, pt in enumerate(hm_data.get("heatmap", [])):
                    x_val = _to_float(pt.get("x"))
                    y_val = _to_float(pt.get("y"))
                    if x_val is None or y_val is None:
                        continue
                    heatmap_rows.append(
                        {
                            "match_id": match_id,
                            "player_id": pid,
                            "team_id": tid,
                            "point_idx": pt_idx,
                            "x": x_val,
                            "y": y_val,
                        }
                    )

        # 5. Incidents -> incidents
        if incidents_data and incidents_data.get("incidents"):
            for inc_idx, inc in enumerate(incidents_data["incidents"]):
                incident_rows.append(
                    {
                        "match_id": match_id,
                        "incident_idx": inc_idx,
                        "incident_id": _to_int(inc.get("id")),
                        "incident_type": inc.get("incidentType"),
                        "incident_class": inc.get("incidentClass"),
                        "time": _to_int(inc.get("time")),
                        "added_time": _to_int(inc.get("addedTime")),
                        "is_home": inc.get("isHome"),
                        "player_id": _to_int((inc.get("player") or {}).get("id")),
                        "assist_player_id": _to_int((inc.get("assist1") or {}).get("id")),
                        "player_in_id": _to_int((inc.get("playerIn") or {}).get("id")),
                        "player_out_id": _to_int((inc.get("playerOut") or {}).get("id")),
                        "home_score": _to_int(inc.get("homeScore")),
                        "away_score": _to_int(inc.get("awayScore")),
                        "reason": inc.get("reason"),
                    }
                )

        # 6. Momentum graph -> match_momentum
        if graph_data and graph_data.get("graphPoints"):
            seen_minutes: set[float] = set()
            for pt in graph_data["graphPoints"]:
                minute = _to_float(pt.get("minute"))
                val = _to_float(pt.get("value"))
                if minute is None or val is None or minute in seen_minutes:
                    continue
                seen_minutes.add(minute)
                momentum_rows.append(
                    {
                        "match_id": match_id,
                        "minute": minute,
                        "value": val,
                    }
                )

    # Deduplicate team_stat_rows on PK just in case SofaScore repeats a stat key in a period
    team_stat_df = pd.DataFrame(team_stat_rows)
    if not team_stat_df.empty:
        team_stat_df = team_stat_df.drop_duplicates(
            subset=["match_id", "team_id", "period", "stat_key"], keep="last"
        )

    tables_to_load: list[tuple[str, pd.DataFrame]] = [
        ("dim_competitions", pd.DataFrame(comp_rows)),
        ("dim_teams", pd.DataFrame(team_rows)),
        ("dim_players", pd.DataFrame(list(player_dim_map.values()))),
        ("matches", pd.DataFrame(match_rows)),
        ("team_match_stats", team_stat_df),
        ("player_match_stats", pd.DataFrame(player_stat_rows)),
        ("shots", pd.DataFrame(shot_rows)),
        ("heatmaps", pd.DataFrame(heatmap_rows)),
        ("incidents", pd.DataFrame(incident_rows)),
        ("match_momentum", pd.DataFrame(momentum_rows)),
    ]

    loaded_match_ids = [r["match_id"] for r in match_rows]
    fact_tables_by_match = (
        "team_match_stats",
        "player_match_stats",
        "shots",
        "heatmaps",
        "incidents",
        "match_momentum",
    )

    with get_connection(db_path) as con:
        con.execute("BEGIN TRANSACTION")
        try:
            # Remove previous fact rows for matches being reloaded to avoid stale records
            if loaded_match_ids:
                ids_df = pd.DataFrame({"match_id": loaded_match_ids})
                con.register("_tmp_match_ids", ids_df)
                try:
                    for ft in fact_tables_by_match:
                        con.execute(f"DELETE FROM {ft} WHERE match_id IN (SELECT match_id FROM _tmp_match_ids)")
                finally:
                    con.unregister("_tmp_match_ids")

            for table_name, df in tables_to_load:
                n = _upsert_df(con, table_name, df)
                logger.info("Upserted %-20s : %6d rows", table_name, n)
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise

    logger.info("DuckDB load complete: %s", db_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load raw SofaScore JSON files into DuckDB.")
    parser.add_argument(
        "--competition",
        default="1rfef_2627",
        choices=list(COMPETITIONS.keys()),
        help="Competition key from src.config.COMPETITIONS.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    load_competition_to_db(COMPETITIONS[args.competition])
