"""Tactical role classifier, role-based percentiles, and weighted cosine scouting engine."""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from src.config import COMPETITIONS, CompetitionConfig, DB_PATH, EXPORTS_DIR, HUESCA_TEAM_ID
from src.db.schema import get_connection
from src.scraper.sofascore_client import read_json_if_valid

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

VALID_ROLES = ("GK", "CB", "FB", "DM_CM", "AM_W", "ST")
MIN_STARTER_SLOT_MINUTES = 180


def map_formation_slots(formation: str, n_starters: int) -> list[str] | None:
    """Map SofaScore formation string (e.g. '4-2-3-1', '3-4-2-1') to 11 tactical_role slots.

    SofaScore lists starters in tactical order: GK first, then each outfield line from right to left.
    Returns a list of 11 role strings in VALID_ROLES, or None if formation cannot be parsed cleanly.
    """
    if not formation or n_starters != 11:
        return None
    parts = [p.strip() for p in formation.split("-") if p.strip().isdigit()]
    lines = [int(p) for p in parts]
    if not lines or sum(lines) != 10:
        return None

    roles: list[str] = ["GK"]
    d_cnt = lines[0]
    n_lines = len(lines)

    for line_idx, size in enumerate(lines):
        if line_idx == 0:
            # Defensive line
            if size == 3:
                roles.extend(["CB"] * 3)
            elif size == 4:
                roles.extend(["FB", "CB", "CB", "FB"])
            elif size == 5:
                roles.extend(["FB", "CB", "CB", "CB", "FB"])
            else:
                roles.extend(["CB"] * size)
        elif line_idx == n_lines - 1:
            # Final attacking line
            if size <= 2:
                roles.extend(["ST"] * size)
            elif size == 3:
                roles.extend(["AM_W", "ST", "AM_W"])
            else:
                roles.extend(["AM_W"] + ["ST"] * (size - 2) + ["AM_W"])
        else:
            # Middle line(s) between defense and attack
            mid_lines_count = n_lines - 2
            mid_pos = line_idx - 1  # 0-based index among middle lines

            if mid_lines_count == 1:
                # 3-line formations: 4-4-2, 4-3-3, 3-5-2, 5-3-2, 3-4-3, 4-5-1
                if d_cnt == 3 and size >= 4:
                    # 3-at-the-back -> outer midfielders are wing-backs (FB)
                    roles.extend(["FB"] + ["DM_CM"] * (size - 2) + ["FB"])
                elif size >= 4:
                    # 4-4-2 / 4-5-1 -> outer midfielders are wide mids / wingers (AM_W)
                    roles.extend(["AM_W"] + ["DM_CM"] * (size - 2) + ["AM_W"])
                else:
                    roles.extend(["DM_CM"] * size)
            elif mid_lines_count == 2:
                # 4-line formations: 4-2-3-1, 3-4-2-1, 4-1-4-1, 4-3-2-1
                if mid_pos == 0:
                    if d_cnt == 3 and size >= 4:
                        roles.extend(["FB"] + ["DM_CM"] * (size - 2) + ["FB"])
                    else:
                        roles.extend(["DM_CM"] * size)
                else:
                    roles.extend(["AM_W"] * size)
            else:
                # 5-line formations (e.g. 4-1-2-1-2 diamond)
                if mid_pos < mid_lines_count - 1:
                    roles.extend(["DM_CM"] * size)
                else:
                    roles.extend(["AM_W"] * size)

    return roles if len(roles) == 11 else None


def extract_starter_slot_minutes(comp: CompetitionConfig) -> dict[int, dict[str, int]]:
    """Scan raw lineups.json files and accumulate starter minutes per (player_id, tactical_role)."""
    matches_root = comp.raw_season_dir / "matches"
    slot_minutes: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    if not matches_root.exists():
        logger.warning("Raw matches dir not found at %s", matches_root)
        return slot_minutes

    parsed_sides = 0
    total_sides = 0

    for m_dir in sorted(matches_root.iterdir()):
        if not m_dir.is_dir() or not m_dir.name.isdigit():
            continue
        lp = read_json_if_valid(m_dir / "lineups.json")
        if not lp or lp.get("_not_found"):
            continue

        for side in ("home", "away"):
            blk = lp.get(side) or {}
            players = blk.get("players") or []
            starters = [p for p in players if not p.get("substitute")]
            if len(starters) != 11:
                continue
            total_sides += 1
            formation = blk.get("formation") or ""
            roles = map_formation_slots(formation, len(starters))
            if not roles:
                continue
            parsed_sides += 1
            for p_entry, role in zip(starters, roles):
                pid = (p_entry.get("player") or {}).get("id")
                mins = int((p_entry.get("statistics") or {}).get("minutesPlayed") or 0)
                if pid and mins > 0:
                    slot_minutes[int(pid)][role] += mins

    logger.info(
        "Parsed formation slots for %d/%d team lineups (%d unique starters).",
        parsed_sides,
        total_sides,
        len(slot_minutes),
    )
    return slot_minutes


def classify_by_opta_profile(row: pd.Series) -> str:
    """Fallback / behavioral role classification using SofaScore base position + Opta p90 profile."""
    pos = str(row["position"] or "M")
    if pos == "G":
        return "GK"

    cross_p90 = float(row.get("acc_cross_p90") or 0.0)
    total_cross_p90 = float((row.get("total_cross") or 0.0) / max(float(row.get("nineties") or 1.0), 0.1))
    clear_p90 = float(row.get("total_clearance_p90") or 0.0)
    aerial_p90 = float(row.get("aerial_won_p90") or 0.0)
    opp_pass_p90 = float(row.get("acc_opp_half_passes_p90") or 0.0)
    npxg_p90 = float(row.get("npxg_p90") or 0.0)
    xa_p90 = float(row.get("xa_p90") or 0.0)
    shots_p90 = float(row.get("shots_p90") or 0.0)
    dribbles_p90 = float(row.get("won_contest_p90") or 0.0)

    if pos == "D":
        # Fullbacks cross more and clear/head less than CBs
        if total_cross_p90 >= 1.5 or cross_p90 >= 0.45 or (clear_p90 < 2.8 and opp_pass_p90 >= 14.0):
            return "FB"
        return "CB"

    if pos == "M":
        # Attacking mids / wingers have higher xG+xA, shots, or dribbles
        if (npxg_p90 + xa_p90) >= 0.24 or shots_p90 >= 1.5 or (dribbles_p90 >= 1.3 and clear_p90 < 1.2):
            return "AM_W"
        return "DM_CM"

    if pos == "F":
        # Strikers have higher NPxG/shots and lower crossing volume than wingers
        if npxg_p90 >= 0.22 and shots_p90 >= 1.7 and total_cross_p90 < 2.5:
            return "ST"
        if aerial_p90 >= 2.0 and total_cross_p90 < 1.8:
            return "ST"
        return "AM_W"

    return "DM_CM"


def build_tactical_roles_df(
    con: duckdb.DuckDBPyConnection,
    comp: CompetitionConfig,
) -> pd.DataFrame:
    """Combine formation-slot minutes + Opta profile to assign a tactical_role to every player."""
    players_df = con.execute("SELECT * FROM v_player_season_p90").df()
    slot_minutes = extract_starter_slot_minutes(comp)

    role_rows: list[dict[str, Any]] = []
    for _, row in players_df.iterrows():
        pid = int(row["player_id"])
        pos = str(row["position"] or "M")
        slots = slot_minutes.get(pid, {})
        total_slot_mins = sum(slots.values())

        if pos == "G":
            role = "GK"
            source = "position_gk"
            dom_share = 1.0
        elif total_slot_mins >= MIN_STARTER_SLOT_MINUTES:
            # Pick dominant tactical role from starter formation slots
            dom_role, dom_mins = max(slots.items(), key=lambda kv: kv[1])
            dom_share = dom_mins / total_slot_mins
            role = dom_role
            source = "formation_slots"
        else:
            role = classify_by_opta_profile(row)
            source = "opta_profile"
            dom_share = (slots.get(role, 0) / total_slot_mins) if total_slot_mins > 0 else 0.0

        role_rows.append(
            {
                "player_id": pid,
                "tactical_role": role,
                "role_source": source,
                "starter_slot_minutes": int(total_slot_mins),
                "dominant_slot_share": round(float(dom_share), 3),
                "slot_breakdown_json": json.dumps(dict(slots), sort_keys=True) if slots else None,
            }
        )

    return pd.DataFrame(role_rows)


ROLE_PERCENTILES_VIEW_SQL = """
CREATE OR REPLACE VIEW v_player_role_percentiles AS
SELECT
    p.player_id,
    p.player_name,
    p.team_id,
    p.team_name,
    p.position,
    r.tactical_role,
    r.role_source,
    r.dominant_slot_share,
    p.matches_played,
    p.starts,
    p.minutes_played,
    p.avg_rating,
    p.weighted_team_poss,
    COUNT(*) OVER (PARTITION BY r.tactical_role) AS role_sample_size,
    -- Attacking & finishing
    ROUND(PERCENT_RANK() OVER (PARTITION BY r.tactical_role ORDER BY COALESCE(p.npxg_p90, 0.0)) * 100.0, 1) AS pct_npxg_p90,
    ROUND(PERCENT_RANK() OVER (PARTITION BY r.tactical_role ORDER BY COALESCE(p.xa_p90, 0.0)) * 100.0, 1) AS pct_xa_p90,
    ROUND(PERCENT_RANK() OVER (PARTITION BY r.tactical_role ORDER BY COALESCE(p.npxg_xa_p90, 0.0)) * 100.0, 1) AS pct_npxg_xa_p90,
    ROUND(PERCENT_RANK() OVER (PARTITION BY r.tactical_role ORDER BY COALESCE(p.shots_p90, 0.0)) * 100.0, 1) AS pct_shots_p90,
    ROUND(PERCENT_RANK() OVER (PARTITION BY r.tactical_role ORDER BY COALESCE(p.big_chance_created_p90, 0.0)) * 100.0, 1) AS pct_big_chance_created_p90,
    ROUND(PERCENT_RANK() OVER (PARTITION BY r.tactical_role ORDER BY COALESCE(p.key_pass_p90, 0.0)) * 100.0, 1) AS pct_key_pass_p90,
    -- Passing & progression
    ROUND(PERCENT_RANK() OVER (PARTITION BY r.tactical_role ORDER BY COALESCE(p.accurate_pass_p90, 0.0)) * 100.0, 1) AS pct_accurate_pass_p90,
    ROUND(PERCENT_RANK() OVER (PARTITION BY r.tactical_role ORDER BY COALESCE(p.pass_acc_pct, 0.0)) * 100.0, 1) AS pct_pass_acc_pct,
    ROUND(PERCENT_RANK() OVER (PARTITION BY r.tactical_role ORDER BY COALESCE(p.acc_opp_half_passes_p90, 0.0)) * 100.0, 1) AS pct_acc_opp_half_passes_p90,
    ROUND(PERCENT_RANK() OVER (PARTITION BY r.tactical_role ORDER BY COALESCE(p.acc_long_balls_p90, 0.0)) * 100.0, 1) AS pct_acc_long_balls_p90,
    ROUND(PERCENT_RANK() OVER (PARTITION BY r.tactical_role ORDER BY COALESCE(p.acc_cross_p90, 0.0)) * 100.0, 1) AS pct_acc_cross_p90,
    ROUND(PERCENT_RANK() OVER (PARTITION BY r.tactical_role ORDER BY COALESCE(p.prog_carries_p90, 0.0)) * 100.0, 1) AS pct_prog_carries_p90,
    ROUND(PERCENT_RANK() OVER (PARTITION BY r.tactical_role ORDER BY COALESCE(p.total_progression_p90, 0.0)) * 100.0, 1) AS pct_total_progression_p90,
    ROUND(PERCENT_RANK() OVER (PARTITION BY r.tactical_role ORDER BY COALESCE(p.won_contest_p90, 0.0)) * 100.0, 1) AS pct_won_contest_p90,
    -- Duels & PAdj defending
    ROUND(PERCENT_RANK() OVER (PARTITION BY r.tactical_role ORDER BY COALESCE(p.duel_won_p90, 0.0)) * 100.0, 1) AS pct_duel_won_p90,
    ROUND(PERCENT_RANK() OVER (PARTITION BY r.tactical_role ORDER BY COALESCE(p.duel_win_pct, 0.0)) * 100.0, 1) AS pct_duel_win_pct,
    ROUND(PERCENT_RANK() OVER (PARTITION BY r.tactical_role ORDER BY COALESCE(p.aerial_won_p90, 0.0)) * 100.0, 1) AS pct_aerial_won_p90,
    ROUND(PERCENT_RANK() OVER (PARTITION BY r.tactical_role ORDER BY COALESCE(p.aerial_win_pct, 0.0)) * 100.0, 1) AS pct_aerial_win_pct,
    ROUND(PERCENT_RANK() OVER (PARTITION BY r.tactical_role ORDER BY COALESCE(p.total_tackle_padj_p90, 0.0)) * 100.0, 1) AS pct_total_tackle_padj_p90,
    ROUND(PERCENT_RANK() OVER (PARTITION BY r.tactical_role ORDER BY COALESCE(p.won_tackle_padj_p90, 0.0)) * 100.0, 1) AS pct_won_tackle_padj_p90,
    ROUND(PERCENT_RANK() OVER (PARTITION BY r.tactical_role ORDER BY COALESCE(p.interception_won_padj_p90, 0.0)) * 100.0, 1) AS pct_interception_won_padj_p90,
    ROUND(PERCENT_RANK() OVER (PARTITION BY r.tactical_role ORDER BY COALESCE(p.ball_recovery_padj_p90, 0.0)) * 100.0, 1) AS pct_ball_recovery_padj_p90,
    ROUND(PERCENT_RANK() OVER (PARTITION BY r.tactical_role ORDER BY COALESCE(p.total_clearance_padj_p90, 0.0)) * 100.0, 1) AS pct_total_clearance_padj_p90,
    ROUND(PERCENT_RANK() OVER (PARTITION BY r.tactical_role ORDER BY COALESCE(p.outfielder_block_padj_p90, 0.0)) * 100.0, 1) AS pct_outfielder_block_padj_p90,
    ROUND(PERCENT_RANK() OVER (PARTITION BY r.tactical_role ORDER BY COALESCE(p.fouls_padj_p90, 0.0) DESC) * 100.0, 1) AS pct_fouls_padj_low,
    -- Goalkeeping
    ROUND(PERCENT_RANK() OVER (PARTITION BY r.tactical_role ORDER BY COALESCE(p.goals_prevented_p90, 0.0)) * 100.0, 1) AS pct_goals_prevented_p90,
    ROUND(PERCENT_RANK() OVER (PARTITION BY r.tactical_role ORDER BY COALESCE(p.save_pct, 0.0)) * 100.0, 1) AS pct_save_pct,
    -- Overall rating
    ROUND(PERCENT_RANK() OVER (PARTITION BY r.tactical_role ORDER BY COALESCE(p.avg_rating, 0.0)) * 100.0, 1) AS pct_avg_rating
FROM v_player_season_p90 p
JOIN player_tactical_roles r ON r.player_id = p.player_id
WHERE p.is_qualified_sample = TRUE;
"""

# Role-specific feature blocks and tactical block weights for weighted cosine similarity
ROLE_FEATURE_BLOCKS: dict[str, dict[str, tuple[float, list[str]]]] = {
    "GK": {
        "shot_stopping": (0.50, ["goals_prevented_p90", "save_pct", "saves_p90"]),
        "distribution": (0.35, ["pass_acc_pct", "acc_long_balls_p90", "total_progression_p90"]),
        "sweeping": (0.15, ["ball_recovery_padj_p90"]),
    },
    "CB": {
        "defending": (0.40, ["won_tackle_padj_p90", "interception_won_padj_p90", "total_clearance_padj_p90", "outfielder_block_padj_p90", "ball_recovery_padj_p90"]),
        "aerial_duels": (0.25, ["aerial_won_p90", "aerial_win_pct", "duel_win_pct"]),
        "buildup_prog": (0.35, ["accurate_pass_p90", "pass_acc_pct", "acc_long_balls_p90", "total_progression_p90", "prog_carries_p90"]),
    },
    "FB": {
        "defending": (0.30, ["won_tackle_padj_p90", "interception_won_padj_p90", "ball_recovery_padj_p90", "duel_win_pct"]),
        "progression": (0.28, ["prog_carries_p90", "total_progression_p90", "won_contest_p90", "acc_opp_half_passes_p90"]),
        "creativity": (0.27, ["xa_p90", "key_pass_p90", "acc_cross_p90", "big_chance_created_p90"]),
        "passing": (0.15, ["accurate_pass_p90", "pass_acc_pct", "npxg_p90"]),
    },
    "DM_CM": {
        "passing": (0.30, ["accurate_pass_p90", "pass_acc_pct", "acc_opp_half_passes_p90", "acc_long_balls_p90"]),
        "progression": (0.25, ["prog_carries_p90", "total_progression_p90", "won_contest_p90"]),
        "defending": (0.30, ["won_tackle_padj_p90", "interception_won_padj_p90", "ball_recovery_padj_p90", "duel_won_p90", "duel_win_pct"]),
        "attacking": (0.15, ["npxg_p90", "xa_p90", "key_pass_p90", "shots_p90"]),
    },
    "AM_W": {
        "attacking": (0.30, ["npxg_p90", "shots_p90", "xgot_p90"]),
        "creativity": (0.30, ["xa_p90", "key_pass_p90", "big_chance_created_p90", "acc_cross_p90"]),
        "progression": (0.25, ["prog_carries_p90", "total_progression_p90", "won_contest_p90", "acc_opp_half_passes_p90"]),
        "pressing_duels": (0.15, ["won_tackle_padj_p90", "ball_recovery_padj_p90", "duel_won_p90"]),
    },
    "ST": {
        "finishing": (0.45, ["npxg_p90", "shots_p90", "xgot_p90", "xg_per_shot"]),
        "creativity_linkup": (0.20, ["xa_p90", "key_pass_p90", "accurate_pass_p90", "pass_acc_pct"]),
        "aerial_duels": (0.20, ["aerial_won_p90", "aerial_win_pct", "duel_won_p90"]),
        "carrying_pressing": (0.15, ["prog_carries_p90", "won_contest_p90", "ball_recovery_padj_p90"]),
    },
}


def compute_similarity_for_team(
    con: duckdb.DuckDBPyConnection,
    target_team_id: int = HUESCA_TEAM_ID,
    top_k: int = 10,
) -> pd.DataFrame:
    """Compute weighted z-score + cosine similarity within the same tactical_role for a target team."""
    df = con.execute(
        """
        SELECT p.*, r.tactical_role
        FROM v_player_season_p90 p
        JOIN player_tactical_roles r ON r.player_id = p.player_id
        WHERE p.is_qualified_sample = TRUE
        """
    ).df()

    sim_rows: list[dict[str, Any]] = []

    for role, blocks in ROLE_FEATURE_BLOCKS.items():
        role_df = df[df["tactical_role"] == role].reset_index(drop=True)
        if len(role_df) < 2:
            continue

        # Build feature list and per-feature weights (block_weight / len(block_features))
        features: list[str] = []
        weights: list[float] = []
        for _block_name, (block_w, cols) in blocks.items():
            per_col_w = block_w / len(cols)
            for col in cols:
                features.append(col)
                weights.append(per_col_w)

        mat = role_df[features].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        means = mat.mean(axis=0)
        stds = mat.std(axis=0)
        stds = np.where(stds < 1e-9, 1.0, stds)

        # Z-score standardized and clipped to [-3.5, 3.5] to avoid extreme outlier distortion
        z_mat = np.clip((mat - means) / stds, -3.5, 3.5)

        # Apply sqrt(weight) so dot product uses exact block weights
        w_sqrt = np.sqrt(np.array(weights, dtype=np.float64))
        wz_mat = z_mat * w_sqrt[None, :]

        norms = np.linalg.norm(wz_mat, axis=1, keepdims=True)
        norms = np.where(norms < 1e-9, 1.0, norms)
        unit_mat = wz_mat / norms

        sim_matrix = unit_mat @ unit_mat.T

        target_indices = role_df.index[role_df["team_id"] == target_team_id].tolist()
        for t_idx in target_indices:
            src_row = role_df.iloc[t_idx]
            scores = sim_matrix[t_idx]

            # Candidates: same tactical_role, external Grupo 2 teams (exclude target_team_id)
            cand_indices = [
                i for i in range(len(role_df))
                if i != t_idx and int(role_df.iloc[i]["team_id"]) != target_team_id
            ]
            cand_indices.sort(key=lambda i: float(scores[i]), reverse=True)

            for rank_pos, c_idx in enumerate(cand_indices[:top_k], start=1):
                cand = role_df.iloc[c_idx]
                cos_sim = float(scores[c_idx])
                sim_pct = round(((cos_sim + 1.0) / 2.0) * 100.0, 1)
                sim_rows.append(
                    {
                        "source_player_id": int(src_row["player_id"]),
                        "source_player_name": str(src_row["player_name"]),
                        "source_team_id": int(src_row["team_id"]),
                        "tactical_role": role,
                        "similarity_rank": rank_pos,
                        "similar_player_id": int(cand["player_id"]),
                        "similar_player_name": str(cand["player_name"]),
                        "similar_team_id": int(cand["team_id"]),
                        "similar_team_name": str(cand["team_name"]),
                        "similar_minutes": int(cand["minutes_played"]),
                        "similar_avg_rating": float(cand["avg_rating"]) if pd.notna(cand["avg_rating"]) else None,
                        "cosine_similarity": round(cos_sim, 4),
                        "similarity_score": sim_pct,
                    }
                )

    return pd.DataFrame(sim_rows)


def run_scouting_engine(
    comp: CompetitionConfig,
    db_path: Path = DB_PATH,
    exports_dir: Path = EXPORTS_DIR,
    target_team_id: int = HUESCA_TEAM_ID,
    top_k: int = 10,
    export_csv: bool = True,
) -> None:
    """Build tactical roles, role percentiles view, and Huesca scouting similarity tables."""
    with get_connection(db_path) as con:
        roles_df = build_tactical_roles_df(con, comp)

        con.execute(
            """
            CREATE TABLE IF NOT EXISTS player_tactical_roles (
                player_id INTEGER PRIMARY KEY,
                tactical_role VARCHAR NOT NULL,
                role_source VARCHAR,
                starter_slot_minutes INTEGER,
                dominant_slot_share DOUBLE,
                slot_breakdown_json JSON
            );
            """
        )
        con.execute("DELETE FROM player_tactical_roles")
        con.register("_tmp_roles", roles_df)
        try:
            con.execute(
                """
                INSERT INTO player_tactical_roles
                SELECT player_id, tactical_role, role_source, starter_slot_minutes, dominant_slot_share, slot_breakdown_json
                FROM _tmp_roles
                """
            )
        finally:
            con.unregister("_tmp_roles")
        logger.info("Materialized player_tactical_roles (%d players).", len(roles_df))

        con.execute(ROLE_PERCENTILES_VIEW_SQL)
        logger.info("Created/refreshed view v_player_role_percentiles.")

        sim_df = compute_similarity_for_team(con, target_team_id=target_team_id, top_k=top_k)
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS huesca_scouting_similarity (
                source_player_id INTEGER NOT NULL,
                source_player_name VARCHAR NOT NULL,
                source_team_id INTEGER NOT NULL,
                tactical_role VARCHAR NOT NULL,
                similarity_rank INTEGER NOT NULL,
                similar_player_id INTEGER NOT NULL,
                similar_player_name VARCHAR NOT NULL,
                similar_team_id INTEGER NOT NULL,
                similar_team_name VARCHAR NOT NULL,
                similar_minutes INTEGER,
                similar_avg_rating DOUBLE,
                cosine_similarity DOUBLE,
                similarity_score DOUBLE,
                PRIMARY KEY (source_player_id, similarity_rank)
            );
            """
        )
        con.execute("DELETE FROM huesca_scouting_similarity")
        if not sim_df.empty:
            con.register("_tmp_sim", sim_df)
            try:
                con.execute("INSERT INTO huesca_scouting_similarity SELECT * FROM _tmp_sim")
            finally:
                con.unregister("_tmp_sim")
        logger.info("Materialized huesca_scouting_similarity (%d rows).", len(sim_df))

        # Export scouting objects to BI parquet/csv
        parquet_dir = exports_dir / "parquet"
        csv_dir = exports_dir / "csv"
        parquet_dir.mkdir(parents=True, exist_ok=True)
        if export_csv:
            csv_dir.mkdir(parents=True, exist_ok=True)

        for obj in ("player_tactical_roles", "v_player_role_percentiles", "huesca_scouting_similarity"):
            pq_path = parquet_dir / f"{obj}.parquet"
            con.execute(f"COPY (SELECT * FROM {obj}) TO '{pq_path.as_posix()}' (FORMAT PARQUET)")
            cnt = con.execute(f"SELECT COUNT(*) FROM {obj}").fetchone()[0]
            if export_csv:
                csv_path = csv_dir / f"{obj}.csv"
                con.execute(f"COPY (SELECT * FROM {obj}) TO '{csv_path.as_posix()}' (HEADER, DELIMITER ',')")
            logger.info("Exported %-28s : %6d rows", obj, cnt)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build tactical roles, role percentiles, and scouting similarity.")
    parser.add_argument("--competition", default="1rfef_2627", choices=list(COMPETITIONS.keys()))
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--no-csv", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_scouting_engine(
        comp=COMPETITIONS[args.competition],
        top_k=args.top_k,
        export_csv=not args.no_csv,
    )
