"""Incremental SofaScore scraper for a competition/group (Raw JSON layer)."""

from __future__ import annotations

import argparse
import logging
import random
import time
from pathlib import Path
from typing import Any

from src.config import (
    COMPETITIONS,
    CompetitionConfig,
    DEFAULT_MATCH_MAX_DELAY_SEC,
    DEFAULT_MATCH_MIN_DELAY_SEC,
    ensure_directories,
)
from src.scraper.sofascore_client import SofaScoreClient, read_json_if_valid, write_json_atomic

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

MATCH_ENDPOINTS: list[tuple[str, str, bool]] = [
    # (filename, endpoint_template, cache_404_marker)
    ("lineups.json", "event/{match_id}/lineups", False),
    ("statistics.json", "event/{match_id}/statistics", True),
    ("shotmap.json", "event/{match_id}/shotmap", True),
    ("incidents.json", "event/{match_id}/incidents", True),
    ("graph.json", "event/{match_id}/graph", True),
]


def detect_target_group(
    standings_payload: dict[str, Any],
    focus_team_id: int | None,
    explicit_group_tournament_id: int | None = None,
) -> tuple[int | None, str | None, set[int]]:
    """Detect the target group tournament_id, group name, and set of team_ids from standings."""
    blocks = standings_payload.get("standings", [])
    if not blocks:
        return None, None, set()

    # 1. Explicit tournament_id if provided
    if explicit_group_tournament_id is not None:
        for block in blocks:
            t = block.get("tournament") or {}
            if t.get("id") == explicit_group_tournament_id:
                team_ids = {
                    row["team"]["id"]
                    for row in block.get("rows", [])
                    if isinstance(row.get("team"), dict) and "id" in row["team"]
                }
                return t.get("id"), t.get("name"), team_ids

    # 2. Match block containing focus_team_id (e.g., SD Huesca -> Primera Federación Grupo 2)
    if focus_team_id is not None:
        for block in blocks:
            rows = block.get("rows", [])
            team_ids = {
                row["team"]["id"]
                for row in rows
                if isinstance(row.get("team"), dict) and "id" in row["team"]
            }
            if focus_team_id in team_ids:
                t = block.get("tournament") or {}
                return t.get("id"), t.get("name"), team_ids

    # 3. Single-group competition (e.g., LaLiga): merge all rows
    all_team_ids: set[int] = set()
    first_t = blocks[0].get("tournament") or {}
    for block in blocks:
        for row in block.get("rows", []):
            if isinstance(row.get("team"), dict) and "id" in row["team"]:
                all_team_ids.add(row["team"]["id"])
    return first_t.get("id"), first_t.get("name"), all_team_ids


def extract_unique_events(payload: Any) -> dict[int, dict[str, Any]]:
    """Recursively extract deduplicated SofaScore event dicts keyed by match_id."""
    events_by_id: dict[int, dict[str, Any]] = {}

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            # Heuristic for an event dict
            if (
                "id" in node
                and isinstance(node.get("homeTeam"), dict)
                and isinstance(node.get("awayTeam"), dict)
            ):
                events_by_id[int(node["id"])] = node
                return
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(payload)
    return events_by_id


def filter_group_finished_matches(
    events_by_id: dict[int, dict[str, Any]],
    unique_tournament_id: int,
    group_tournament_id: int | None,
    group_team_ids: set[int],
) -> list[dict[str, Any]]:
    """Filter strictly to finished matches in the target uniqueTournament & group."""
    selected: list[dict[str, Any]] = []

    for ev in events_by_id.values():
        status_type = (ev.get("status") or {}).get("type")
        if status_type != "finished":
            continue

        tournament = ev.get("tournament") or {}
        ut_id = (tournament.get("uniqueTournament") or {}).get("id")
        if ut_id is not None and int(ut_id) != unique_tournament_id:
            continue

        home_id = (ev.get("homeTeam") or {}).get("id")
        away_id = (ev.get("awayTeam") or {}).get("id")
        t_id = tournament.get("id")

        if group_tournament_id is not None and t_id is not None:
            if int(t_id) != int(group_tournament_id):
                continue
        elif group_team_ids:
            if home_id not in group_team_ids or away_id not in group_team_ids:
                continue

        selected.append(ev)

    # Sort chronologically (oldest to newest, then match_id)
    selected.sort(key=lambda e: (e.get("startTimestamp", 0), e["id"]))
    return selected


def is_match_complete_on_disk(
    match_dir: Path,
    ev: dict[str, Any],
    heatmap_team_ids: set[int],
) -> bool:
    """Return True if all required JSON files for this match already exist on disk."""
    required = ["event.json"] + [fname for fname, _, _ in MATCH_ENDPOINTS]
    if not all((match_dir / fname).exists() for fname in required):
        return False

    # Check if heatmaps are needed for this match
    home_id = (ev.get("homeTeam") or {}).get("id")
    away_id = (ev.get("awayTeam") or {}).get("id")
    if heatmap_team_ids and (home_id in heatmap_team_ids or away_id in heatmap_team_ids):
        hm_dir = match_dir / "heatmaps"
        if not hm_dir.exists() or not any(hm_dir.glob("*.json")):
            return False

    return True


def ingest_match(
    client: SofaScoreClient,
    ev: dict[str, Any],
    match_dir: Path,
    heatmap_team_ids: set[int],
    force: bool = False,
) -> dict[str, Any]:
    """Download all configured endpoints + target team heatmaps for a single match."""
    match_id = int(ev["id"])
    home_team = ev.get("homeTeam") or {}
    away_team = ev.get("awayTeam") or {}
    home_id = home_team.get("id")
    away_id = away_team.get("id")

    match_dir.mkdir(parents=True, exist_ok=True)
    event_path = match_dir / "event.json"
    if force or not event_path.exists():
        write_json_atomic(event_path, ev)

    summary: dict[str, Any] = {
        "match_id": match_id,
        "network_calls": 0,
        "errors": [],
        "heatmaps_saved": 0,
    }

    lineups_data: dict[str, Any] | None = None

    for filename, ep_template, cache_404 in MATCH_ENDPOINTS:
        endpoint = ep_template.format(match_id=match_id)
        out_path = match_dir / filename
        res = client.fetch_and_cache(
            endpoint=endpoint,
            cache_path=out_path,
            force=force,
            cache_404_marker=cache_404,
        )
        if not res.from_cache:
            summary["network_calls"] += 1
        if filename == "lineups.json" and res.ok:
            lineups_data = res.data
        if not res.ok and res.status != 404:
            summary["errors"].append(f"{filename}:{res.status}")

    # Heatmaps only for target team(s) (e.g. SD Huesca) and players with minutesPlayed > 0
    if lineups_data and heatmap_team_ids:
        sides_to_fetch: list[tuple[str, int]] = []
        if home_id in heatmap_team_ids:
            sides_to_fetch.append(("home", int(home_id)))
        if away_id in heatmap_team_ids:
            sides_to_fetch.append(("away", int(away_id)))

        hm_dir = match_dir / "heatmaps"
        for side, _tid in sides_to_fetch:
            players = (lineups_data.get(side) or {}).get("players", [])
            for p_entry in players:
                stats = p_entry.get("statistics") or {}
                if not stats or (stats.get("minutesPlayed") or 0) <= 0:
                    continue
                player_id = (p_entry.get("player") or {}).get("id")
                if not player_id:
                    continue

                hm_path = hm_dir / f"{player_id}.json"
                res = client.fetch_and_cache(
                    endpoint=f"event/{match_id}/player/{player_id}/heatmap",
                    cache_path=hm_path,
                    force=force,
                    cache_404_marker=True,
                )
                if not res.from_cache:
                    summary["network_calls"] += 1
                if res.ok:
                    summary["heatmaps_saved"] += 1
                elif res.status != 404:
                    summary["errors"].append(f"heatmap_{player_id}:{res.status}")

    return summary


def fetch_all_season_events(
    client: SofaScoreClient,
    comp: CompetitionConfig,
    cache_path: Path,
    use_cached: bool = False,
) -> dict[int, dict[str, Any]]:
    """Fetch all finished season events by paginating events/last/{page}."""
    if use_cached:
        cached = read_json_if_valid(cache_path)
        if cached and isinstance(cached.get("events"), list):
            return extract_unique_events(cached)

    events_by_id: dict[int, dict[str, Any]] = {}
    page_idx = 0
    while True:
        ep = f"unique-tournament/{comp.unique_tournament_id}/season/{comp.season_id}/events/last/{page_idx}"
        res = client.fetch_json(ep)
        if not res.ok or not res.data:
            if page_idx == 0:
                raise RuntimeError(f"Failed to fetch {ep}: {res.status}")
            break

        page_events = res.data.get("events") or []
        if not page_events:
            break

        new_count = 0
        for ev in page_events:
            eid = ev.get("id")
            if eid is not None and int(eid) not in events_by_id:
                events_by_id[int(eid)] = ev
                new_count += 1

        has_next = bool(res.data.get("hasNextPage"))
        logger.info(
            "Fetched events/last/%d: %d events (%d new) | hasNextPage=%s",
            page_idx,
            len(page_events),
            new_count,
            has_next,
        )
        if not has_next or new_count == 0:
            break
        page_idx += 1

    write_json_atomic(cache_path, {"events": list(events_by_id.values())})
    return events_by_id


def run_ingestion(
    comp: CompetitionConfig,
    limit: int | None = None,
    sample_validation: bool = False,
    force: bool = False,
    use_cached_calendar: bool = False,
    heatmap_team_ids: set[int] | None = None,
    calendar_only: bool = False,
) -> None:
    """Run incremental ingestion for the configured competition/group."""
    ensure_directories()
    season_dir = comp.raw_season_dir
    matches_root = season_dir / "matches"
    matches_root.mkdir(parents=True, exist_ok=True)

    if heatmap_team_ids is None:
        heatmap_team_ids = {comp.focus_team_id} if comp.focus_team_id else set()

    standings_path = season_dir / "standings_total.json"
    events_cache_path = season_dir / "events_last_all.json"

    with SofaScoreClient() as client:
        # 1. Standings -> detect group & team list
        st_res = client.fetch_and_cache(
            endpoint=f"unique-tournament/{comp.unique_tournament_id}/season/{comp.season_id}/standings/total",
            cache_path=standings_path,
            force=not use_cached_calendar,
        )
        if not st_res.ok or not st_res.data:
            raise RuntimeError(f"Failed to fetch standings: {st_res.status}")

        group_tid, group_name, group_team_ids = detect_target_group(
            st_res.data,
            focus_team_id=comp.focus_team_id,
            explicit_group_tournament_id=comp.group_tournament_id,
        )
        logger.info(
            "Detected group: %s (tournament_id=%s) | %d teams",
            group_name,
            group_tid,
            len(group_team_ids),
        )

        # 2. Full season finished events (paginated events/last/{page})
        all_events = fetch_all_season_events(
            client=client,
            comp=comp,
            cache_path=events_cache_path,
            use_cached=use_cached_calendar,
        )
        finished_matches = filter_group_finished_matches(
            all_events,
            unique_tournament_id=comp.unique_tournament_id,
            group_tournament_id=group_tid,
            group_team_ids=group_team_ids,
        )
        logger.info(
            "Found %d finished matches in %s (out of %d total season events).",
            len(finished_matches),
            group_name or comp.name,
            len(all_events),
        )
        if calendar_only:
            return

        # 3. Optional selection for 2-match validation (1 focus team + 1 other group match)
        if sample_validation:
            focus_match = None
            other_match = None
            # Pick the most recent finished match of each kind
            for ev in reversed(finished_matches):
                h_id = (ev.get("homeTeam") or {}).get("id")
                a_id = (ev.get("awayTeam") or {}).get("id")
                is_focus = comp.focus_team_id in (h_id, a_id)
                if is_focus and focus_match is None:
                    focus_match = ev
                elif not is_focus and other_match is None:
                    other_match = ev
                if focus_match and other_match:
                    break
            target_matches = [m for m in (focus_match, other_match) if m is not None]
            logger.info("Sample validation mode: selected %d matches.", len(target_matches))
        else:
            target_matches = finished_matches

        # 4. Filter out matches already complete on disk (unless force=True)
        pending_matches: list[dict[str, Any]] = []
        skipped = 0
        for ev in target_matches:
            m_dir = matches_root / str(ev["id"])
            if not force and is_match_complete_on_disk(m_dir, ev, heatmap_team_ids):
                skipped += 1
            else:
                pending_matches.append(ev)

        if limit is not None:
            pending_matches = pending_matches[:limit]

        logger.info(
            "Queue: %d pending matches | %d already complete on disk.",
            len(pending_matches),
            skipped,
        )

        total_errors = 0
        for idx, ev in enumerate(pending_matches, start=1):
            mid = ev["id"]
            home = (ev.get("homeTeam") or {}).get("name", "?")
            away = (ev.get("awayTeam") or {}).get("name", "?")
            rnd = (ev.get("roundInfo") or {}).get("round", "?")
            m_dir = matches_root / str(mid)

            summary = ingest_match(
                client=client,
                ev=ev,
                match_dir=m_dir,
                heatmap_team_ids=heatmap_team_ids,
                force=force,
            )
            err_cnt = len(summary["errors"])
            total_errors += err_cnt

            logger.info(
                "[%d/%d] J%s | %s vs %s (id=%s) | calls=%d | heatmaps=%d | errors=%d",
                idx,
                len(pending_matches),
                rnd,
                home,
                away,
                mid,
                summary["network_calls"],
                summary["heatmaps_saved"],
                err_cnt,
            )
            if err_cnt:
                logger.warning("  Errors on match %s: %s", mid, summary["errors"])

            # Pause between matches if we actually hit the network
            if summary["network_calls"] > 0 and idx < len(pending_matches):
                time.sleep(random.uniform(DEFAULT_MATCH_MIN_DELAY_SEC, DEFAULT_MATCH_MAX_DELAY_SEC))

        logger.info(
            "Ingestion finished. Total network requests: %d | Total errors: %d",
            client.request_count,
            total_errors,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Incremental SofaScore league scraper.")
    parser.add_argument(
        "--competition",
        default="1rfef_2627",
        choices=list(COMPETITIONS.keys()),
        help="Competition key from src.config.COMPETITIONS.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max number of pending matches to download in this run.",
    )
    parser.add_argument(
        "--sample-validation",
        action="store_true",
        help="Download 1 focus-team match + 1 rival match for quick pipeline validation.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if cached on disk.",
    )
    parser.add_argument(
        "--use-cached-calendar",
        action="store_true",
        help="Reuse cached standings/team-events instead of refreshing them.",
    )
    parser.add_argument(
        "--heatmap-teams",
        type=int,
        nargs="*",
        default=None,
        help="Override team_ids to download heatmaps for (defaults to focus_team_id). Pass empty to disable.",
    )
    parser.add_argument(
        "--calendar-only",
        action="store_true",
        help="Only refresh standings and season events list without downloading match details.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    comp_cfg = COMPETITIONS[args.competition]
    hm_teams = set(args.heatmap_teams) if args.heatmap_teams is not None else None
    run_ingestion(
        comp=comp_cfg,
        limit=args.limit,
        sample_validation=args.sample_validation,
        force=args.force,
        use_cached_calendar=args.use_cached_calendar,
        heatmap_team_ids=hm_teams,
        calendar_only=args.calendar_only,
    )
