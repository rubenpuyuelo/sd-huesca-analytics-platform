"""Deep tactical analysis module (v2.5) for SD Huesca.

Builds and exports:
  - player_match_stints       : Exact [min_in, min_out] stints + 11v11 match boundaries
  - v_huesca_on_off_exact     : Minute-by-minute True On/Off across filter_mode (ALL, 11v11)
                                x score_scope (ALL, NEUTRAL_CLOSE, TIED) with bias & game-state controls
  - v_huesca_on_off_style     : Match-level Style On/Off (>=60 min vs <30 min / DNP)
  - v_huesca_duo_impact       : Minute-by-minute synergy for CB and DM_CM pairs (>=180 min)
  - v_huesca_game_state       : Winning / Drawing / Losing pre-shot NPxG/NPxGA
  - v_huesca_time_bands       : 15-minute bands (0-15 ... 76-90+)
  - v_huesca_shot_situations  : Home vs Away breakdown by tactical shot situation
"""

from __future__ import annotations

import itertools
import logging
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from src.config import DB_PATH, EXPORTS_DIR, HUESCA_TEAM_ID
from src.db.schema import get_connection

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

RELIABLE_THRESHOLDS: dict[str, int] = {
    "ALL": 270,
    "NEUTRAL_CLOSE": 200,
    "TIED": 150,
}
MIN_DUO_MINUTES = 180
MIN_STINT_MINUTES = 10.0


def _eff_time(time_val: Any, added_val: Any) -> float:
    """Convert (time, added_time) into a monotonic continuous clock using real 2nd-half stoppage minutes.

    - 1st-half stoppage (45 + a): compressed into (45.0, 45.75] so it never overlaps 2nd-half minute 46.
    - 2nd-half stoppage (90 + a): mapped directly to real elapsed minute `time + added_time` (e.g. 90+4 -> 94.0).
    """
    t = float(time_val) if pd.notna(time_val) else 0.0
    a = float(added_val) if pd.notna(added_val) else 0.0
    if a >= 100.0:  # Guard against SofaScore period sentinels (e.g. added_time=999)
        a = 0.0
    if t == 45.0 and a > 0:
        return 45.0 + min(a, 15.0) * 0.05
    if t >= 90.0 and a > 0:
        return t + min(a, 20.0)
    return t


def _situation_group(sit: Any) -> str:
    s = str(sit or "").lower()
    if s in ("assisted", "regular"):
        return "Jugada abierta"
    if s in ("corner", "set-piece", "free-kick", "throw-in-set-piece"):
        return "Balón parado"
    if s == "fast-break":
        return "Transición"
    if s == "penalty":
        return "Penalti"
    return "Otros"


def _time_band_label(t: float) -> str:
    if t <= 15:
        return "01–15'"
    if t <= 30:
        return "16–30'"
    if t <= 45.9:
        return "31–45+'"
    if t <= 60:
        return "46–60'"
    if t <= 75:
        return "61–75'"
    return "76–90+'"


def _write_table(con: duckdb.DuckDBPyConnection, name: str, df: pd.DataFrame) -> None:
    con.register("_tmp_deep_df", df)
    try:
        con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM _tmp_deep_df")
    finally:
        con.unregister("_tmp_deep_df")


def _build_score_segments(
    matches_df: pd.DataFrame,
    inc_df: pd.DataFrame,
) -> dict[int, list[tuple[float, float, float, float, int]]]:
    """Build exact chronological score-diff segments per match_id from goal incidents.

    Each segment is (start_clk, end_clk, start_eff, end_eff, huesca_goal_diff).
    Pre-shot rule: a shot at `eff_t == end_eff` (including the goal itself) belongs to the
    segment *ending* at `end_eff` (i.e. the score state BEFORE that goal changed the scoreboard).
    """
    goals_inc = inc_df[inc_df["incident_type"] == "goal"].copy()
    goals_by_match = {int(mid): grp for mid, grp in goals_inc.groupby("match_id")}

    segments_by_match: dict[int, list[tuple[float, float, float, float, int]]] = {}

    for m in matches_df.itertuples(index=False):
        mid = int(m.match_id)
        huesca_home = bool(m.is_home)
        actual_end = float(m.actual_end_min)
        mg = goals_by_match.get(mid)

        events: list[tuple[float, float, int, int]] = []  # (clock_min, eff_t, idx, diff_after)
        if mg is not None and not mg.empty:
            for idx, g in enumerate(mg.itertuples(index=False)):
                t_eff = min(actual_end, max(0.0, _eff_time(g.time, g.added_time)))
                t_clk = 45.0 if (float(g.time or 0.0) == 45.0 and pd.notna(g.added_time) and float(g.added_time) > 0) else t_eff
                hs = int(g.home_score or 0)
                as_ = int(g.away_score or 0)
                diff_after = (hs - as_) if huesca_home else (as_ - hs)
                events.append((t_clk, t_eff, idx, diff_after))
        events.sort(key=lambda x: (x[1], x[2]))

        segs: list[tuple[float, float, float, float, int]] = []
        cur_clk, cur_eff, cur_diff = 0.0, 0.0, 0
        for ev_clk, ev_eff, _idx, new_diff in events:
            segs.append((cur_clk, ev_clk, cur_eff, ev_eff, cur_diff))
            cur_clk, cur_eff, cur_diff = ev_clk, ev_eff, new_diff
        segs.append((cur_clk, actual_end, cur_eff, actual_end + 0.5, cur_diff))
        segments_by_match[mid] = segs

    return segments_by_match


def _pre_shot_diff(
    segs: list[tuple[float, float, float, float, int]],
    eff_t: float,
) -> int:
    """Return the score differential immediately BEFORE a shot at `eff_t`.

    Because segments are ordered chronologically and `<= end_eff` is checked first,
    a shot occurring at the exact minute of a goal is assigned to the pre-goal state.
    """
    for _sc, _ec, s_eff, e_eff, diff in segs:
        if s_eff <= eff_t <= e_eff:
            return diff
    return segs[-1][4]


def _diff_in_scope(diff: int, score_scope: str) -> bool:
    if score_scope == "ALL":
        return True
    if score_scope == "NEUTRAL_CLOSE":
        return abs(diff) <= 1
    if score_scope == "TIED":
        return diff == 0
    return True


def _build_stints_and_match_context(
    con: duckdb.DuckDBPyConnection,
    team_id: int = HUESCA_TEAM_ID,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load Huesca matches, incidents, shots, momentum, and reconstruct exact player stints."""
    matches_df = con.execute(
        """
        SELECT w.match_id, w.round_number, w.match_date, w.is_home, w.opp_team_id, w.opp_team_name,
               w.gf, w.ga, w.result, w.pts, w.xpts, w.possession, w.field_tilt_pct, w.ppda_proxy,
               w.passes, w.shots_inside_box,
               opp_s.npxgd AS opp_season_npxgd,
               opp_s.rank_xpts AS opp_rank_xpts,
               opp_s.rank_pts AS opp_rank_pts,
               ts_lb.value_total AS total_long_balls
        FROM v_team_match_wide w
        LEFT JOIN v_team_season_summary opp_s
               ON opp_s.team_id = w.opp_team_id AND opp_s.split = 'ALL'
        LEFT JOIN team_match_stats ts_lb
               ON ts_lb.match_id = w.match_id AND ts_lb.team_id = w.team_id
              AND ts_lb.period = 'ALL' AND ts_lb.stat_key = 'accurateLongBalls'
        WHERE w.team_id = ?
        ORDER BY w.round_number, w.match_id
        """,
        [team_id],
    ).df()

    # Attach opponent playstyle archetype if v_team_playstyles exists
    tables_existing = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    if "v_team_playstyles" in tables_existing:
        ps_map = dict(
            con.execute("SELECT team_id, playstyle_archetype FROM v_team_playstyles").fetchall()
        )
        matches_df["opp_archetype"] = matches_df["opp_team_id"].map(lambda tid: ps_map.get(int(tid), "—"))
    else:
        matches_df["opp_archetype"] = "—"

    match_ids = matches_df["match_id"].astype(int).tolist()
    id_list_sql = ", ".join(str(x) for x in match_ids)

    pms_df = con.execute(
        f"""
        SELECT p.match_id, p.player_id, dp.name AS player_name, p.team_id, p.starter,
               p.minutes_played, r.tactical_role,
               p.rating, COALESCE(p.goals, 0) AS goals, COALESCE(p.assists, 0) AS assists,
               COALESCE(p.expected_goals, 0.0) AS expected_goals,
               COALESCE(p.expected_assists, 0.0) AS expected_assists,
               COALESCE(p.accurate_pass, 0) AS accurate_pass,
               COALESCE(p.total_pass, 0) AS total_pass,
               COALESCE(p.won_tackle, 0) AS won_tackle,
               COALESCE(p.interception_won, 0) AS interception_won,
               COALESCE(p.ball_recovery, 0) AS ball_recovery,
               COALESCE(p.total_progression, 0.0) AS total_progression
        FROM player_match_stats p
        JOIN dim_players dp ON dp.player_id = p.player_id
        LEFT JOIN player_tactical_roles r ON r.player_id = p.player_id
        WHERE p.team_id = {team_id} AND p.match_id IN ({id_list_sql})
        """
    ).df()

    inc_df = con.execute(
        f"""
        SELECT match_id, incident_idx, incident_type, incident_class, time, added_time, is_home,
               player_id, player_in_id, player_out_id, home_score, away_score
        FROM incidents
        WHERE match_id IN ({id_list_sql})
        ORDER BY match_id, time, COALESCE(added_time, 0), incident_idx
        """
    ).df()

    shots_df = con.execute(
        f"""
        SELECT match_id, team_id, is_home, time, added_time, shot_type, situation,
               COALESCE(xg, 0.0) AS xg, COALESCE(xgot, 0.0) AS xgot, is_goal
        FROM shots
        WHERE match_id IN ({id_list_sql})
          AND NOT COALESCE(is_own_goal, FALSE)
        """
    ).df()

    mom_df = con.execute(
        f"""
        SELECT match_id, minute, value
        FROM match_momentum
        WHERE match_id IN ({id_list_sql})
        """
    ).df()

    # Compute real match duration (`actual_end_min`) per match_id:
    # max(90, max(momentum.minute), max(shots.time+added_time), max(non-period incidents.time+added_time))
    actual_end_by_match: dict[int, float] = {mid: 90.0 for mid in match_ids}
    if not mom_df.empty:
        for mid, max_m in mom_df.groupby("match_id")["minute"].max().items():
            if pd.notna(max_m):
                actual_end_by_match[int(mid)] = max(actual_end_by_match[int(mid)], float(max_m))
    if not shots_df.empty:
        sh_eff_tmp = [_eff_time(t, a) for t, a in zip(shots_df["time"], shots_df["added_time"])]
        for mid, max_s in pd.Series(sh_eff_tmp).groupby(shots_df["match_id"].values).max().items():
            if pd.notna(max_s):
                actual_end_by_match[int(mid)] = max(actual_end_by_match[int(mid)], float(max_s))
    if not inc_df.empty:
        valid_inc = inc_df[
            (inc_df["incident_type"] != "period") & (inc_df["added_time"].fillna(0) < 100)
        ]
        if not valid_inc.empty:
            inc_eff_tmp = [_eff_time(t, a) for t, a in zip(valid_inc["time"], valid_inc["added_time"])]
            for mid, max_i in pd.Series(inc_eff_tmp).groupby(valid_inc["match_id"].values).max().items():
                if pd.notna(max_i):
                    actual_end_by_match[int(mid)] = max(actual_end_by_match[int(mid)], float(max_i))

    # Map earliest red card per match (for 11v11 boundary)
    red_inc = inc_df[(inc_df["incident_type"] == "card") & (inc_df["incident_class"].isin(["red", "yellowRed"]))].copy()
    first_red_by_match: dict[int, tuple[float, float]] = {}
    player_red_by_match: dict[tuple[int, int], tuple[float, float]] = {}

    for r in red_inc.itertuples(index=False):
        mid = int(r.match_id)
        t_eff = min(actual_end_by_match[mid], max(0.0, _eff_time(r.time, r.added_time)))
        t_min = 45.0 if (float(r.time or 0.0) == 45.0 and pd.notna(r.added_time) and float(r.added_time) > 0) else t_eff
        if mid not in first_red_by_match or t_eff < first_red_by_match[mid][1]:
            first_red_by_match[mid] = (t_min, t_eff)
        if pd.notna(r.player_id):
            key = (mid, int(r.player_id))
            if key not in player_red_by_match or t_eff < player_red_by_match[key][1]:
                player_red_by_match[key] = (t_min, t_eff)

    # Map substitutions (in/out) using real stoppage-time clock
    subs_in: dict[tuple[int, int], tuple[float, float]] = {}
    subs_out: dict[tuple[int, int], tuple[float, float]] = {}
    sub_inc = inc_df[inc_df["incident_type"] == "substitution"]
    for s in sub_inc.itertuples(index=False):
        mid = int(s.match_id)
        t_raw = float(s.time or actual_end_by_match[mid])
        if t_raw == 46.0 and pd.isna(s.added_time):
            t_clock, t_eff = 45.0, 45.95
        else:
            t_eff = min(actual_end_by_match[mid], max(0.0, _eff_time(s.time, s.added_time)))
            t_clock = 45.0 if (t_raw == 45.0 and pd.notna(s.added_time) and float(s.added_time) > 0) else t_eff
        if pd.notna(s.player_in_id):
            subs_in[(mid, int(s.player_in_id))] = (t_clock, t_eff)
        if pd.notna(s.player_out_id):
            subs_out[(mid, int(s.player_out_id))] = (t_clock, t_eff)

    stint_rows: list[dict[str, Any]] = []
    for row in pms_df.itertuples(index=False):
        mid = int(row.match_id)
        pid = int(row.player_id)
        starter = bool(row.starter)
        mins_reported = float(row.minutes_played or 0)
        actual_end = actual_end_by_match[mid]

        if starter:
            min_in, eff_in = 0.0, 0.0
        elif (mid, pid) in subs_in:
            min_in, eff_in = subs_in[(mid, pid)]
        else:
            min_in = max(0.0, actual_end - mins_reported)
            eff_in = min_in

        min_out, eff_out = actual_end, actual_end + 0.5
        if (mid, pid) in subs_out:
            min_out, eff_out = subs_out[(mid, pid)]
        if (mid, pid) in player_red_by_match:
            r_min, r_eff = player_red_by_match[(mid, pid)]
            if r_eff < eff_out:
                min_out, eff_out = r_min, r_eff

        if min_out < min_in:
            min_out = min(actual_end, min_in + mins_reported)
            eff_out = max(eff_in, min_out)

        stint_mins = max(1.0, min_out - min_in) if mins_reported > 0 else 0.0
        is_micro = bool(0.0 < stint_mins < MIN_STINT_MINUTES)

        has_red = mid in first_red_by_match
        red_min = first_red_by_match[mid][0] if has_red else actual_end
        red_eff = first_red_by_match[mid][1] if has_red else (actual_end + 0.5)
        min_11v11 = max(0.0, min(min_out, red_min) - min_in)

        stint_rows.append(
            {
                "match_id": mid,
                "player_id": pid,
                "player_name": row.player_name,
                "team_id": int(row.team_id),
                "tactical_role": row.tactical_role,
                "starter": starter,
                "actual_end_min": round(actual_end, 1),
                "min_in": round(min_in, 1),
                "min_out": round(min_out, 1),
                "eff_in": round(eff_in, 3),
                "eff_out": round(eff_out, 3),
                "stint_minutes": round(stint_mins, 1),
                "is_micro_cameo": is_micro,
                "reported_minutes": int(mins_reported),
                "red_card_in_match": has_red,
                "first_red_min": round(red_min, 1),
                "first_red_eff": round(red_eff, 3),
                "min_11v11": round(min_11v11, 1),
                "rating": float(row.rating) if pd.notna(row.rating) else None,
                "goals": int(row.goals),
                "assists": int(row.assists),
                "expected_goals": round(float(row.expected_goals), 3),
                "expected_assists": round(float(row.expected_assists), 3),
                "accurate_pass": int(row.accurate_pass),
                "total_pass": int(row.total_pass),
                "won_tackle": int(row.won_tackle),
                "interception_won": int(row.interception_won),
                "ball_recovery": int(row.ball_recovery),
                "total_progression": round(float(row.total_progression), 1),
            }
        )

    stints_df = pd.DataFrame(stint_rows)

    matches_df = matches_df.copy()
    matches_df["actual_end_min"] = matches_df["match_id"].map(lambda m: round(actual_end_by_match[int(m)], 1))
    matches_df["first_red_min"] = matches_df["match_id"].map(
        lambda m: first_red_by_match[int(m)][0] if int(m) in first_red_by_match else actual_end_by_match[int(m)]
    )
    matches_df["first_red_eff"] = matches_df["match_id"].map(
        lambda m: first_red_by_match[int(m)][1] if int(m) in first_red_by_match else (actual_end_by_match[int(m)] + 0.5)
    )

    shots_df = shots_df.copy()
    shots_df["eff_t"] = [_eff_time(t, a) for t, a in zip(shots_df["time"], shots_df["added_time"])]
    shots_df["is_pen"] = shots_df["situation"].fillna("") == "penalty"
    shots_df["is_huesca"] = shots_df["team_id"] == team_id

    home_map = dict(zip(matches_df["match_id"].astype(int), matches_df["is_home"].astype(bool)))
    mom_df = mom_df.copy()
    mom_df["huesca_mom"] = [
        float(v) if home_map.get(int(mid), True) else -float(v)
        for mid, v in zip(mom_df["match_id"], mom_df["value"])
    ]

    return matches_df, stints_df, inc_df, shots_df, mom_df


def _compute_on_off_exact(
    matches_df: pd.DataFrame,
    stints_df: pd.DataFrame,
    shots_df: pd.DataFrame,
    mom_df: pd.DataFrame,
    segments_by_match: dict[int, list[tuple[float, float, float, float, int]]],
    exclude_micro_cameos: bool = True,
    min_stint_minutes: float = MIN_STINT_MINUTES,
) -> pd.DataFrame:
    """Compute minute-by-minute True On/Off across filter_mode (ALL, 11v11) x score_scope (ALL, NEUTRAL_CLOSE, TIED).

    - Uses real match duration (`actual_end_min`) including 2nd-half stoppage time.
    - All per-90 metrics are strictly ratio-of-sums: `SUM(metric) * 90.0 / SUM(minutes)`.
    - Optionally excludes individual micro-cameos (`stint_minutes < min_stint_minutes`) from the player's ON
      sample without deleting those minutes from the global match or misattributing them to OFF.
    """
    players = stints_df[["player_id", "player_name", "tactical_role"]].drop_duplicates().sort_values("player_name")
    stint_lookup = {(int(r.match_id), int(r.player_id)): r for r in stints_df.itertuples(index=False)}

    # Pre-tag every shot and momentum point with its pre-shot score differential
    shots_tagged = shots_df.copy()
    shots_tagged["pre_diff"] = [
        _pre_shot_diff(segments_by_match[int(mid)], float(et))
        for mid, et in zip(shots_tagged["match_id"], shots_tagged["eff_t"])
    ]
    shots_by_match = {int(mid): grp for mid, grp in shots_tagged.groupby("match_id")}

    mom_tagged = mom_df.copy()
    mom_tagged["pre_diff"] = [
        _pre_shot_diff(segments_by_match[int(mid)], float(mn))
        for mid, mn in zip(mom_tagged["match_id"], mom_tagged["minute"])
    ]
    mom_by_match = {int(mid): grp for mid, grp in mom_tagged.groupby("match_id")}

    rows: list[dict[str, Any]] = []

    for filter_mode in ("ALL", "11v11"):
        for score_scope in ("ALL", "NEUTRAL_CLOSE", "TIED"):
            rel_thr = RELIABLE_THRESHOLDS[score_scope]

            for p in players.itertuples(index=False):
                pid = int(p.player_id)
                min_on = 0.0
                min_off = 0.0
                micro_cameos_excl = 0
                micro_min_excl = 0.0
                win_min_on = draw_min_on = lose_min_on = neutral_min_on = 0.0
                home_min_on = home_min_off = 0.0
                opp_str_on = opp_str_off = 0.0

                npxg_on = npxga_on = npxg_off = npxga_off = 0.0
                sf_on = sa_on = sf_off = sa_off = 0
                mom_on_vals: list[float] = []
                mom_off_vals: list[float] = []

                for m in matches_df.itertuples(index=False):
                    mid = int(m.match_id)
                    is_home = 1.0 if bool(m.is_home) else 0.0
                    opp_npxgd = float(m.opp_season_npxgd) if pd.notna(m.opp_season_npxgd) else 0.0
                    actual_end = float(m.actual_end_min)

                    elig_min_end = actual_end if filter_mode == "ALL" else float(m.first_red_min)
                    elig_eff_end = (actual_end + 0.5) if filter_mode == "ALL" else float(m.first_red_eff)

                    st = stint_lookup.get((mid, pid))
                    has_raw_stint = (st is not None) and (float(st.min_in) < elig_min_end)
                    if has_raw_stint:
                        p_in_min = float(st.min_in)
                        p_out_min = min(float(st.min_out), elig_min_end)
                        p_in_eff = float(st.eff_in)
                        p_out_eff = min(float(st.eff_out), elig_eff_end)
                        is_micro = bool(exclude_micro_cameos and float(st.stint_minutes) < min_stint_minutes)
                        if is_micro:
                            micro_cameos_excl += 1
                            micro_min_excl += max(0.0, p_out_min - p_in_min)
                    else:
                        p_in_min = p_out_min = p_in_eff = p_out_eff = -1.0
                        is_micro = False

                    include_on = has_raw_stint and (not is_micro)

                    # Exact duration overlap per score segment within [0, elig_min_end]
                    m_on = 0.0
                    m_off = 0.0
                    for s_clk, e_clk, _s_eff, _e_eff, diff in segments_by_match[mid]:
                        seg_s = s_clk
                        seg_e = min(e_clk, elig_min_end)
                        if seg_e <= seg_s:
                            continue
                        seg_dur = seg_e - seg_s

                        ov_raw = max(0.0, min(p_out_min, seg_e) - max(p_in_min, seg_s)) if has_raw_stint else 0.0

                        # Track game-state % over valid ON minutes (independent of score_scope filter)
                        if include_on and ov_raw > 0.0:
                            if diff > 0:
                                win_min_on += ov_raw
                            elif diff < 0:
                                lose_min_on += ov_raw
                            else:
                                draw_min_on += ov_raw
                            if abs(diff) <= 1:
                                neutral_min_on += ov_raw

                        if not _diff_in_scope(diff, score_scope):
                            continue

                        if include_on:
                            m_on += ov_raw
                        # OFF strictly excludes any minute the player was actually on the pitch (even micro-cameos)
                        m_off += max(0.0, seg_dur - ov_raw)

                    min_on += m_on
                    min_off += m_off
                    home_min_on += m_on * is_home
                    home_min_off += m_off * is_home
                    opp_str_on += m_on * opp_npxgd
                    opp_str_off += m_off * opp_npxgd

                    # Shots in eligible window & score_scope (using pre-shot diff!)
                    ms = shots_by_match.get(mid)
                    if ms is not None and not ms.empty:
                        elig_shots = ms[ms["eff_t"] <= elig_eff_end]
                        for sh in elig_shots.itertuples(index=False):
                            if not _diff_in_scope(int(sh.pre_diff), score_scope):
                                continue
                            in_actual_stint = has_raw_stint and (p_in_eff <= sh.eff_t <= p_out_eff)
                            if in_actual_stint and is_micro:
                                # Skip micro-cameo shot from player's ON sample without misattributing to OFF
                                continue
                            is_on = include_on and in_actual_stint
                            is_np = not bool(sh.is_pen)
                            if sh.is_huesca:
                                if is_on:
                                    sf_on += 1
                                    if is_np:
                                        npxg_on += float(sh.xg)
                                else:
                                    sf_off += 1
                                    if is_np:
                                        npxg_off += float(sh.xg)
                            else:
                                if is_on:
                                    sa_on += 1
                                    if is_np:
                                        npxga_on += float(sh.xg)
                                else:
                                    sa_off += 1
                                    if is_np:
                                        npxga_off += float(sh.xg)

                    # Momentum in eligible window & score_scope
                    mm = mom_by_match.get(mid)
                    if mm is not None and not mm.empty:
                        elig_mom = mm[mm["minute"] <= elig_min_end + 0.5]
                        if score_scope == "NEUTRAL_CLOSE":
                            elig_mom = elig_mom[elig_mom["pre_diff"].abs() <= 1]
                        elif score_scope == "TIED":
                            elig_mom = elig_mom[elig_mom["pre_diff"] == 0]
                        if not elig_mom.empty:
                            if has_raw_stint:
                                on_mask = (elig_mom["minute"] >= p_in_eff) & (elig_mom["minute"] <= p_out_eff)
                                if include_on:
                                    mom_on_vals.extend(elig_mom.loc[on_mask, "huesca_mom"].tolist())
                                mom_off_vals.extend(elig_mom.loc[~on_mask, "huesca_mom"].tolist())
                            else:
                                mom_off_vals.extend(elig_mom["huesca_mom"].tolist())

                # Strictly ratio of global sums: SUM(metric) * 90.0 / SUM(minutes)
                npxg_p90_on = (npxg_on * 90.0 / min_on) if min_on > 0 else np.nan
                npxg_p90_off = (npxg_off * 90.0 / min_off) if min_off > 0 else np.nan
                npxga_p90_on = (npxga_on * 90.0 / min_on) if min_on > 0 else np.nan
                npxga_p90_off = (npxga_off * 90.0 / min_off) if min_off > 0 else np.nan
                npxgd_p90_on = npxg_p90_on - npxga_p90_on if min_on > 0 else np.nan
                npxgd_p90_off = npxg_p90_off - npxga_p90_off if min_off > 0 else np.nan

                tot_state_on = win_min_on + draw_min_on + lose_min_on

                rows.append(
                    {
                        "filter_mode": filter_mode,
                        "score_scope": score_scope,
                        "player_id": pid,
                        "player_name": p.player_name,
                        "tactical_role": p.tactical_role,
                        "min_on": round(min_on, 1),
                        "min_off": round(min_off, 1),
                        "micro_cameos_excluded": int(micro_cameos_excl),
                        "micro_cameo_min_excluded": round(micro_min_excl, 1),
                        "reliable_threshold": rel_thr,
                        "reliable_sample": bool((min_on >= rel_thr) and (min_off >= rel_thr)),
                        "npxg_on_raw": round(npxg_on, 3),
                        "npxga_on_raw": round(npxga_on, 3),
                        "npxgd_on_raw": round(npxg_on - npxga_on, 3),
                        "npxg_off_raw": round(npxg_off, 3),
                        "npxga_off_raw": round(npxga_off, 3),
                        "npxg_p90_on": round(npxg_p90_on, 3) if pd.notna(npxg_p90_on) else None,
                        "npxg_p90_off": round(npxg_p90_off, 3) if pd.notna(npxg_p90_off) else None,
                        "delta_npxg_p90": round(npxg_p90_on - npxg_p90_off, 3) if pd.notna(npxg_p90_on) and pd.notna(npxg_p90_off) else None,
                        "npxga_p90_on": round(npxga_p90_on, 3) if pd.notna(npxga_p90_on) else None,
                        "npxga_p90_off": round(npxga_p90_off, 3) if pd.notna(npxga_p90_off) else None,
                        "delta_npxga_p90": round(npxga_p90_on - npxga_p90_off, 3) if pd.notna(npxga_p90_on) and pd.notna(npxga_p90_off) else None,
                        "npxgd_p90_on": round(npxgd_p90_on, 3) if pd.notna(npxgd_p90_on) else None,
                        "npxgd_p90_off": round(npxgd_p90_off, 3) if pd.notna(npxgd_p90_off) else None,
                        "delta_npxgd_p90": round(npxgd_p90_on - npxgd_p90_off, 3) if pd.notna(npxgd_p90_on) and pd.notna(npxgd_p90_off) else None,
                        "shots_for_p90_on": round(sf_on * 90.0 / min_on, 2) if min_on > 0 else None,
                        "shots_for_p90_off": round(sf_off * 90.0 / min_off, 2) if min_off > 0 else None,
                        "shots_against_p90_on": round(sa_on * 90.0 / min_on, 2) if min_on > 0 else None,
                        "shots_against_p90_off": round(sa_off * 90.0 / min_off, 2) if min_off > 0 else None,
                        "momentum_avg_on": round(float(np.mean(mom_on_vals)), 2) if mom_on_vals else None,
                        "momentum_avg_off": round(float(np.mean(mom_off_vals)), 2) if mom_off_vals else None,
                        "home_pct_on": round((home_min_on / min_on) * 100.0, 1) if min_on > 0 else None,
                        "home_pct_off": round((home_min_off / min_off) * 100.0, 1) if min_off > 0 else None,
                        "avg_opp_npxgd_on": round(opp_str_on / min_on, 2) if min_on > 0 else None,
                        "avg_opp_npxgd_off": round(opp_str_off / min_off, 2) if min_off > 0 else None,
                        "pct_min_winning_on": round((win_min_on / tot_state_on) * 100.0, 1) if tot_state_on > 0 else None,
                        "pct_min_drawing_on": round((draw_min_on / tot_state_on) * 100.0, 1) if tot_state_on > 0 else None,
                        "pct_min_losing_on": round((lose_min_on / tot_state_on) * 100.0, 1) if tot_state_on > 0 else None,
                        "pct_min_neutral_on": round((neutral_min_on / tot_state_on) * 100.0, 1) if tot_state_on > 0 else None,
                    }
                )

    return pd.DataFrame(rows)


def _compute_on_off_style(
    matches_df: pd.DataFrame,
    stints_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compare match-level team style when player played >=60 min vs <30 min / DNP."""
    players = stints_df[["player_id", "player_name", "tactical_role"]].drop_duplicates().sort_values("player_name")
    mins_map = {(int(r.match_id), int(r.player_id)): float(r.reported_minutes) for r in stints_df.itertuples(index=False)}

    m_df = matches_df.copy()
    m_df["long_ball_pct"] = (m_df["total_long_balls"].fillna(0.0) * 100.0) / m_df["passes"].replace(0, np.nan)

    rows: list[dict[str, Any]] = []
    for p in players.itertuples(index=False):
        pid = int(p.player_id)
        p_mins = m_df["match_id"].map(lambda mid: mins_map.get((int(mid), pid), 0.0))
        hi = m_df[p_mins >= 60.0]
        lo = m_df[p_mins < 30.0]

        def _mean(df_sub: pd.DataFrame, col: str) -> float | None:
            if df_sub.empty or df_sub[col].dropna().empty:
                return None
            return round(float(df_sub[col].mean()), 2)

        def _diff(a: float | None, b: float | None) -> float | None:
            return round(a - b, 2) if (a is not None and b is not None) else None

        poss_hi, poss_lo = _mean(hi, "possession"), _mean(lo, "possession")
        ft_hi, ft_lo = _mean(hi, "field_tilt_pct"), _mean(lo, "field_tilt_pct")
        ppda_hi, ppda_lo = _mean(hi, "ppda_proxy"), _mean(lo, "ppda_proxy")
        lb_hi, lb_lo = _mean(hi, "long_ball_pct"), _mean(lo, "long_ball_pct")
        sib_hi, sib_lo = _mean(hi, "shots_inside_box"), _mean(lo, "shots_inside_box")
        xpts_hi, xpts_lo = _mean(hi, "xpts"), _mean(lo, "xpts")

        rows.append(
            {
                "player_id": pid,
                "player_name": p.player_name,
                "tactical_role": p.tactical_role,
                "matches_high_60": int(len(hi)),
                "matches_low_30": int(len(lo)),
                "poss_high": poss_hi,
                "poss_low": poss_lo,
                "delta_poss": _diff(poss_hi, poss_lo),
                "field_tilt_high": ft_hi,
                "field_tilt_low": ft_lo,
                "delta_field_tilt": _diff(ft_hi, ft_lo),
                "ppda_high": ppda_hi,
                "ppda_low": ppda_lo,
                "delta_ppda": _diff(ppda_hi, ppda_lo),
                "long_ball_pct_high": lb_hi,
                "long_ball_pct_low": lb_lo,
                "delta_long_ball_pct": _diff(lb_hi, lb_lo),
                "shots_in_box_high": sib_hi,
                "shots_in_box_low": sib_lo,
                "delta_shots_in_box": _diff(sib_hi, sib_lo),
                "xpts_avg_high": xpts_hi,
                "xpts_avg_low": xpts_lo,
                "delta_xpts_avg": _diff(xpts_hi, xpts_lo),
            }
        )

    return pd.DataFrame(rows)


def _compute_duo_impact(
    matches_df: pd.DataFrame,
    stints_df: pd.DataFrame,
    shots_df: pd.DataFrame,
    mom_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute minute-by-minute synergy for frequent CB and DM_CM pairs (>=180 min together)."""
    target_roles = {"CB": "Pareja Centrales (CB)", "DM_CM": "Doble Pivote (DM/CM)"}
    stint_lookup = {(int(r.match_id), int(r.player_id)): r for r in stints_df.itertuples(index=False)}
    shots_by_match = {int(mid): grp for mid, grp in shots_df.groupby("match_id")}
    mom_by_match = {int(mid): grp for mid, grp in mom_df.groupby("match_id")}

    rows: list[dict[str, Any]] = []

    for role_code, duo_group in target_roles.items():
        role_players = (
            stints_df[stints_df["tactical_role"] == role_code][["player_id", "player_name"]]
            .drop_duplicates()
            .sort_values("player_name")
            .to_records(index=False)
        )
        for (pid1, name1), (pid2, name2) in itertools.combinations(role_players, 2):
            pid1, pid2 = int(pid1), int(pid2)
            for filter_mode in ("ALL", "11v11"):
                min_tog = 0.0
                home_min = 0.0
                opp_str = 0.0
                npxg = npxga = 0.0
                sf = sa = 0
                matches_tog = 0
                mom_vals: list[float] = []

                for m in matches_df.itertuples(index=False):
                    mid = int(m.match_id)
                    st1 = stint_lookup.get((mid, pid1))
                    st2 = stint_lookup.get((mid, pid2))
                    if st1 is None or st2 is None:
                        continue

                    actual_end = float(m.actual_end_min)
                    elig_min_end = actual_end if filter_mode == "ALL" else float(m.first_red_min)
                    elig_eff_end = (actual_end + 0.5) if filter_mode == "ALL" else float(m.first_red_eff)

                    o_in_min = max(float(st1.min_in), float(st2.min_in))
                    o_out_min = min(float(st1.min_out), float(st2.min_out), elig_min_end)
                    if o_out_min <= o_in_min:
                        continue

                    o_in_eff = max(float(st1.eff_in), float(st2.eff_in))
                    o_out_eff = min(float(st1.eff_out), float(st2.eff_out), elig_eff_end)
                    dur = o_out_min - o_in_min
                    min_tog += dur
                    matches_tog += 1
                    home_min += dur * (1.0 if bool(m.is_home) else 0.0)
                    opp_str += dur * (float(m.opp_season_npxgd) if pd.notna(m.opp_season_npxgd) else 0.0)

                    ms = shots_by_match.get(mid)
                    if ms is not None and not ms.empty:
                        sub = ms[(ms["eff_t"] >= o_in_eff) & (ms["eff_t"] <= o_out_eff)]
                        for sh in sub.itertuples(index=False):
                            is_np = not bool(sh.is_pen)
                            if sh.is_huesca:
                                sf += 1
                                if is_np:
                                    npxg += float(sh.xg)
                            else:
                                sa += 1
                                if is_np:
                                    npxga += float(sh.xg)

                    mm = mom_by_match.get(mid)
                    if mm is not None and not mm.empty:
                        sub_m = mm[(mm["minute"] >= o_in_eff) & (mm["minute"] <= o_out_eff)]
                        mom_vals.extend(sub_m["huesca_mom"].tolist())

                if min_tog < MIN_DUO_MINUTES:
                    continue

                n90 = min_tog / 90.0
                rows.append(
                    {
                        "filter_mode": filter_mode,
                        "duo_group": duo_group,
                        "tactical_role": role_code,
                        "player1_id": pid1,
                        "player2_id": pid2,
                        "duo_label": f"{name1} + {name2}",
                        "matches_together": matches_tog,
                        "min_together": round(min_tog, 1),
                        "npxg_p90": round(npxg / n90, 3),
                        "npxga_p90": round(npxga / n90, 3),
                        "npxgd_p90": round((npxg - npxga) / n90, 3),
                        "shots_for_p90": round(sf / n90, 2),
                        "shots_against_p90": round(sa / n90, 2),
                        "momentum_avg": round(float(np.mean(mom_vals)), 2) if mom_vals else None,
                        "home_pct": round((home_min / min_tog) * 100.0, 1),
                        "avg_opp_npxgd": round(opp_str / min_tog, 2),
                    }
                )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["filter_mode", "duo_group", "min_together"], ascending=[True, True, False]).reset_index(drop=True)
    return df


def _compute_game_state(
    matches_df: pd.DataFrame,
    shots_df: pd.DataFrame,
    segments_by_match: dict[int, list[tuple[float, float, float, float, int]]],
) -> pd.DataFrame:
    """Compute pre-shot minute-by-minute NPxG/90 and NPxGA/90 in Winning / Drawing / Losing states."""
    shots_by_match = {int(mid): grp for mid, grp in shots_df.groupby("match_id")}

    state_totals: dict[str, dict[str, float]] = {
        s: {"mins": 0.0, "npxg": 0.0, "npxga": 0.0, "sf": 0.0, "sa": 0.0, "gf": 0.0, "ga": 0.0}
        for s in ("Ganando", "Empatando", "Perdiendo")
    }

    def _state_name(d: int) -> str:
        return "Ganando" if d > 0 else ("Perdiendo" if d < 0 else "Empatando")

    for m in matches_df.itertuples(index=False):
        mid = int(m.match_id)
        segs = segments_by_match[mid]
        for s_clk, e_clk, _s_eff, _e_eff, diff in segs:
            state_totals[_state_name(diff)]["mins"] += max(0.0, e_clk - s_clk)

        ms = shots_by_match.get(mid)
        if ms is not None and not ms.empty:
            for sh in ms.itertuples(index=False):
                # Strictly pre-shot state (e.g. 1-0 goal happens in Empatando)
                st_name = _state_name(_pre_shot_diff(segs, float(sh.eff_t)))
                is_np = not bool(sh.is_pen)
                if sh.is_huesca:
                    state_totals[st_name]["sf"] += 1
                    if is_np:
                        state_totals[st_name]["npxg"] += float(sh.xg)
                    if sh.is_goal:
                        state_totals[st_name]["gf"] += 1
                else:
                    state_totals[st_name]["sa"] += 1
                    if is_np:
                        state_totals[st_name]["npxga"] += float(sh.xg)
                    if sh.is_goal:
                        state_totals[st_name]["ga"] += 1

    total_mins = sum(v["mins"] for v in state_totals.values())
    rows: list[dict[str, Any]] = []
    for st_name in ("Ganando", "Empatando", "Perdiendo"):
        v = state_totals[st_name]
        n90 = v["mins"] / 90.0 if v["mins"] > 0 else np.nan
        rows.append(
            {
                "game_state": st_name,
                "minutes": round(v["mins"], 1),
                "pct_time": round((v["mins"] / total_mins) * 100.0, 1) if total_mins > 0 else 0.0,
                "npxg": round(v["npxg"], 2),
                "npxga": round(v["npxga"], 2),
                "npxg_p90": round(v["npxg"] / n90, 2) if v["mins"] > 0 else 0.0,
                "npxga_p90": round(v["npxga"] / n90, 2) if v["mins"] > 0 else 0.0,
                "npxgd_p90": round((v["npxg"] - v["npxga"]) / n90, 2) if v["mins"] > 0 else 0.0,
                "shots_for_p90": round(v["sf"] / n90, 1) if v["mins"] > 0 else 0.0,
                "shots_against_p90": round(v["sa"] / n90, 1) if v["mins"] > 0 else 0.0,
                "goals_for": int(v["gf"]),
                "goals_against": int(v["ga"]),
            }
        )
    return pd.DataFrame(rows)


def _compute_time_bands(matches_df: pd.DataFrame, shots_df: pd.DataFrame) -> pd.DataFrame:
    """Compute NPxG/NPxGA and goals by 15-minute bands across all Huesca matches."""
    band_order = ["01–15'", "16–30'", "31–45+'", "46–60'", "61–75'", "76–90+'"]
    n_matches = len(matches_df)
    band_nineties = (n_matches * 15.0) / 90.0

    df = shots_df.copy()
    df["time_band"] = df["eff_t"].map(_time_band_label)

    rows: list[dict[str, Any]] = []
    for band in band_order:
        sub = df[df["time_band"] == band]
        sf = sub[sub["is_huesca"]]
        sa = sub[~sub["is_huesca"]]
        npxg = float(sf.loc[~sf["is_pen"], "xg"].sum())
        npxga = float(sa.loc[~sa["is_pen"], "xg"].sum())
        rows.append(
            {
                "time_band": band,
                "npxg": round(npxg, 2),
                "npxga": round(npxga, 2),
                "npxgd": round(npxg - npxga, 2),
                "npxg_p90": round(npxg / band_nineties, 2),
                "npxga_p90": round(npxga / band_nineties, 2),
                "shots_for": int(len(sf)),
                "shots_against": int(len(sa)),
                "goals_for": int(sf["is_goal"].sum()),
                "goals_against": int(sa["is_goal"].sum()),
            }
        )
    return pd.DataFrame(rows)


def _compute_shot_situations(matches_df: pd.DataFrame, shots_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Home / Away / ALL shot & xG breakdown by tactical situation."""
    home_map = dict(zip(matches_df["match_id"].astype(int), matches_df["is_home"].astype(bool)))
    df = shots_df.copy()
    df["huesca_venue"] = df["match_id"].map(lambda m: "HOME" if home_map.get(int(m), True) else "AWAY")
    df["situation_group"] = df["situation"].map(_situation_group)

    sit_order = ["Jugada abierta", "Balón parado", "Transición", "Penalti"]
    rows: list[dict[str, Any]] = []

    for venue in ("ALL", "HOME", "AWAY"):
        v_df = df if venue == "ALL" else df[df["huesca_venue"] == venue]
        for sg in sit_order:
            sub = v_df[v_df["situation_group"] == sg]
            sf = sub[sub["is_huesca"]]
            sa = sub[~sub["is_huesca"]]
            xg_f = float(sf["xg"].sum())
            xg_a = float(sa["xg"].sum())
            rows.append(
                {
                    "venue": venue,
                    "situation_group": sg,
                    "shots_for": int(len(sf)),
                    "xg_for": round(xg_f, 2),
                    "goals_for": int(sf["is_goal"].sum()),
                    "shots_against": int(len(sa)),
                    "xg_against": round(xg_a, 2),
                    "goals_against": int(sa["is_goal"].sum()),
                    "xg_diff": round(xg_f - xg_a, 2),
                }
            )
    return pd.DataFrame(rows)


def _compute_player_match_on_off(
    matches_df: pd.DataFrame,
    stints_df: pd.DataFrame,
    shots_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build match-by-match ON vs OFF breakdown for every Huesca player across all 16 matches."""
    players = stints_df[["player_id", "player_name", "tactical_role"]].drop_duplicates().sort_values("player_name")
    stint_lookup = {(int(r.match_id), int(r.player_id)): r for r in stints_df.itertuples(index=False)}
    shots_by_match = {int(mid): grp for mid, grp in shots_df.groupby("match_id")}

    rows: list[dict[str, Any]] = []
    for p in players.itertuples(index=False):
        pid = int(p.player_id)
        for m in matches_df.itertuples(index=False):
            mid = int(m.match_id)
            st = stint_lookup.get((mid, pid))
            played = st is not None and float(st.stint_minutes) > 0
            min_in = float(st.min_in) if played else None
            min_out = float(st.min_out) if played else None
            eff_in = float(st.eff_in) if played else -1.0
            eff_out = float(st.eff_out) if played else -1.0
            actual_end = float(m.actual_end_min)
            min_on = float(st.stint_minutes) if played else 0.0
            min_off = max(0.0, actual_end - min_on)
            min_on_11 = float(st.min_11v11) if played else 0.0
            is_micro = bool(st.is_micro_cameo) if played else False

            npxg_on = npxga_on = npxg_off = npxga_off = 0.0
            sf_on = sa_on = sf_off = sa_off = 0
            gf_on = ga_on = gf_off = ga_off = 0

            ms = shots_by_match.get(mid)
            if ms is not None and not ms.empty:
                for sh in ms.itertuples(index=False):
                    is_on = played and (eff_in <= sh.eff_t <= eff_out)
                    is_np = not bool(sh.is_pen)
                    if sh.is_huesca:
                        if is_on:
                            sf_on += 1
                            if is_np:
                                npxg_on += float(sh.xg)
                            if sh.is_goal:
                                gf_on += 1
                        else:
                            sf_off += 1
                            if is_np:
                                npxg_off += float(sh.xg)
                            if sh.is_goal:
                                gf_off += 1
                    else:
                        if is_on:
                            sa_on += 1
                            if is_np:
                                npxga_on += float(sh.xg)
                            if sh.is_goal:
                                ga_on += 1
                        else:
                            sa_off += 1
                            if is_np:
                                npxga_off += float(sh.xg)
                            if sh.is_goal:
                                ga_off += 1

            opp_rk = int(m.opp_rank_xpts) if pd.notna(m.opp_rank_xpts) else 10
            difficulty_tier = "Top-6 (Muy difícil)" if opp_rk <= 6 else ("Zona baja (Asequible)" if opp_rk >= 15 else "Media tabla")

            rows.append(
                {
                    "player_id": pid,
                    "player_name": p.player_name,
                    "tactical_role": p.tactical_role,
                    "match_id": mid,
                    "round_number": int(m.round_number),
                    "match_date": str(m.match_date),
                    "opp_team_name": str(m.opp_team_name),
                    "is_home": bool(m.is_home),
                    "venue": "Casa" if bool(m.is_home) else "Fuera",
                    "score": f"{int(m.gf)}-{int(m.ga)}",
                    "result": str(m.result),
                    "pts": int(m.pts),
                    "xpts": round(float(m.xpts), 2),
                    "opp_rank_xpts": opp_rk,
                    "opp_season_npxgd": round(float(m.opp_season_npxgd), 2) if pd.notna(m.opp_season_npxgd) else 0.0,
                    "opp_difficulty": difficulty_tier,
                    "opp_archetype": str(m.opp_archetype),
                    "red_card_in_match": bool(m.first_red_min < m.actual_end_min),
                    "actual_end_min": round(actual_end, 1),
                    "played": played,
                    "is_micro_cameo": is_micro,
                    "starter": bool(st.starter) if played else False,
                    "min_in": min_in,
                    "min_out": min_out,
                    "min_on": round(min_on, 1),
                    "min_off": round(min_off, 1),
                    "min_on_11v11": round(min_on_11, 1),
                    "npxg_on": round(npxg_on, 2),
                    "npxga_on": round(npxga_on, 2),
                    "npxgd_on": round(npxg_on - npxga_on, 2),
                    "shots_for_on": sf_on,
                    "shots_against_on": sa_on,
                    "goals_for_on": gf_on,
                    "goals_against_on": ga_on,
                    "npxg_off": round(npxg_off, 2),
                    "npxga_off": round(npxga_off, 2),
                    "npxgd_off": round(npxg_off - npxga_off, 2),
                    "shots_for_off": sf_off,
                    "shots_against_off": sa_off,
                    "goals_for_off": gf_off,
                    "goals_against_off": ga_off,
                    "player_rating": st.rating if played else None,
                    "player_goals": int(st.goals) if played else 0,
                    "player_assists": int(st.assists) if played else 0,
                    "player_xg": round(float(st.expected_goals), 2) if played else 0.0,
                    "player_xa": round(float(st.expected_assists), 2) if played else 0.0,
                    "player_passes_ok": int(st.accurate_pass) if played else 0,
                    "player_passes_tot": int(st.total_pass) if played else 0,
                    "player_tackles": int(st.won_tackle) if played else 0,
                    "player_interceptions": int(st.interception_won) if played else 0,
                    "player_recoveries": int(st.ball_recovery) if played else 0,
                    "player_progression": round(float(st.total_progression), 1) if played else 0.0,
                }
            )
    return pd.DataFrame(rows)


def _compute_duo_match_on_off(
    matches_df: pd.DataFrame,
    stints_df: pd.DataFrame,
    shots_df: pd.DataFrame,
    duo_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build match-by-match breakdown for every qualifying CB and DM_CM pair."""
    if duo_df.empty:
        return pd.DataFrame()
    duos = duo_df[["duo_group", "tactical_role", "player1_id", "player2_id", "duo_label"]].drop_duplicates()
    stint_lookup = {(int(r.match_id), int(r.player_id)): r for r in stints_df.itertuples(index=False)}
    shots_by_match = {int(mid): grp for mid, grp in shots_df.groupby("match_id")}

    rows: list[dict[str, Any]] = []
    for d in duos.itertuples(index=False):
        pid1, pid2 = int(d.player1_id), int(d.player2_id)
        for m in matches_df.itertuples(index=False):
            mid = int(m.match_id)
            st1 = stint_lookup.get((mid, pid1))
            st2 = stint_lookup.get((mid, pid2))
            together = False
            o_in_min = o_out_min = None
            o_in_eff = o_out_eff = -1.0
            min_tog = 0.0
            min_tog_11 = 0.0
            if st1 is not None and st2 is not None:
                i_m = max(float(st1.min_in), float(st2.min_in))
                o_m = min(float(st1.min_out), float(st2.min_out))
                if o_m > i_m:
                    together = True
                    o_in_min, o_out_min = i_m, o_m
                    o_in_eff = max(float(st1.eff_in), float(st2.eff_in))
                    o_out_eff = min(float(st1.eff_out), float(st2.eff_out))
                    min_tog = o_m - i_m
                    min_tog_11 = max(0.0, min(o_m, float(m.first_red_min)) - i_m)

            npxg_t = npxga_t = npxg_a = npxga_a = 0.0
            sf_t = sa_t = gf_t = ga_t = 0
            ms = shots_by_match.get(mid)
            if ms is not None and not ms.empty:
                for sh in ms.itertuples(index=False):
                    is_t = together and (o_in_eff <= sh.eff_t <= o_out_eff)
                    is_np = not bool(sh.is_pen)
                    if sh.is_huesca:
                        if is_t:
                            sf_t += 1
                            if is_np:
                                npxg_t += float(sh.xg)
                            if sh.is_goal:
                                gf_t += 1
                        elif is_np:
                            npxg_a += float(sh.xg)
                    else:
                        if is_t:
                            sa_t += 1
                            if is_np:
                                npxga_t += float(sh.xg)
                            if sh.is_goal:
                                ga_t += 1
                        elif is_np:
                            npxga_a += float(sh.xg)

            opp_rk = int(m.opp_rank_xpts) if pd.notna(m.opp_rank_xpts) else 10
            difficulty_tier = "Top-6 (Muy difícil)" if opp_rk <= 6 else ("Zona baja (Asequible)" if opp_rk >= 15 else "Media tabla")

            rows.append(
                {
                    "duo_group": d.duo_group,
                    "tactical_role": d.tactical_role,
                    "duo_label": d.duo_label,
                    "match_id": mid,
                    "round_number": int(m.round_number),
                    "match_date": str(m.match_date),
                    "opp_team_name": str(m.opp_team_name),
                    "is_home": bool(m.is_home),
                    "venue": "Casa" if bool(m.is_home) else "Fuera",
                    "score": f"{int(m.gf)}-{int(m.ga)}",
                    "result": str(m.result),
                    "pts": int(m.pts),
                    "opp_rank_xpts": opp_rk,
                    "opp_difficulty": difficulty_tier,
                    "opp_archetype": str(m.opp_archetype),
                    "played_together": together,
                    "min_in": o_in_min,
                    "min_out": o_out_min,
                    "min_together": round(min_tog, 1),
                    "min_together_11v11": round(min_tog_11, 1),
                    "npxg_together": round(npxg_t, 2),
                    "npxga_together": round(npxga_t, 2),
                    "npxgd_together": round(npxg_t - npxga_t, 2),
                    "shots_for_together": sf_t,
                    "shots_against_together": sa_t,
                    "goals_for_together": gf_t,
                    "goals_against_together": ga_t,
                    "npxg_apart": round(npxg_a, 2),
                    "npxga_apart": round(npxga_a, 2),
                    "npxgd_apart": round(npxg_a - npxga_a, 2),
                }
            )
    return pd.DataFrame(rows)


def run_deep_analysis(
    db_path: Path = DB_PATH,
    exports_dir: Path = EXPORTS_DIR,
    team_id: int = HUESCA_TEAM_ID,
    export_csv: bool = True,
) -> None:
    """Run all v2.5+ deep analyses, materialize into DuckDB, and export Parquet/CSV."""
    with get_connection(db_path) as con:
        matches_df, stints_df, inc_df, shots_df, mom_df = _build_stints_and_match_context(con, team_id=team_id)
        segments_by_match = _build_score_segments(matches_df, inc_df)

        on_off_exact_df = _compute_on_off_exact(matches_df, stints_df, shots_df, mom_df, segments_by_match)
        on_off_style_df = _compute_on_off_style(matches_df, stints_df)
        duo_df = _compute_duo_impact(matches_df, stints_df, shots_df, mom_df)
        player_match_oo_df = _compute_player_match_on_off(matches_df, stints_df, shots_df)
        duo_match_oo_df = _compute_duo_match_on_off(matches_df, stints_df, shots_df, duo_df)
        game_state_df = _compute_game_state(matches_df, shots_df, segments_by_match)
        time_bands_df = _compute_time_bands(matches_df, shots_df)
        situations_df = _compute_shot_situations(matches_df, shots_df)

        objects: list[tuple[str, pd.DataFrame]] = [
            ("player_match_stints", stints_df),
            ("v_huesca_on_off_exact", on_off_exact_df),
            ("v_huesca_on_off_style", on_off_style_df),
            ("v_huesca_duo_impact", duo_df),
            ("v_huesca_player_match_on_off", player_match_oo_df),
            ("v_huesca_duo_match_on_off", duo_match_oo_df),
            ("v_huesca_game_state", game_state_df),
            ("v_huesca_time_bands", time_bands_df),
            ("v_huesca_shot_situations", situations_df),
        ]

        parquet_dir = exports_dir / "parquet"
        csv_dir = exports_dir / "csv"
        parquet_dir.mkdir(parents=True, exist_ok=True)
        if export_csv:
            csv_dir.mkdir(parents=True, exist_ok=True)

        for name, df in objects:
            _write_table(con, name, df)
            pq_path = parquet_dir / f"{name}.parquet"
            con.execute(f"COPY (SELECT * FROM {name}) TO '{pq_path.as_posix()}' (FORMAT PARQUET)")
            if export_csv:
                csv_path = csv_dir / f"{name}.csv"
                con.execute(f"COPY (SELECT * FROM {name}) TO '{csv_path.as_posix()}' (HEADER, DELIMITER ',')")
            logger.info("Materialized & exported %-26s : %4d rows", name, len(df))


if __name__ == "__main__":
    run_deep_analysis()
