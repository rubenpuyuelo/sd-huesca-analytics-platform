"""DuckDB schema definition and connection helpers for football scouting."""

from pathlib import Path
import duckdb

from src.config import DB_PATH, ensure_directories

# Explicit Opta / SofaScore player statistics columns mapped from camelCase -> snake_case.
# Any additional keys returned by SofaScore are preserved in `extra_stats_json`.
PLAYER_STAT_COLUMN_MAP: dict[str, str] = {
    # Playing time & rating
    "minutesPlayed": "minutes_played",
    "rating": "rating",
    # Attacking & shooting
    "goals": "goals",
    "goalAssist": "assists",
    "expectedGoals": "expected_goals",
    "expectedGoalsOnTarget": "expected_goals_on_target",
    "expectedAssists": "expected_assists",
    "ownGoals": "own_goals",
    "totalShots": "total_shots",
    "onTargetScoringAttempt": "shots_on_target",
    "shotOffTarget": "shots_off_target",
    "blockedScoringAttempt": "shots_blocked",
    "hitWoodwork": "hit_woodwork",
    "bigChanceCreated": "big_chance_created",
    "bigChanceMissed": "big_chance_missed",
    "totalOffside": "offsides",
    "penaltyWon": "penalty_won",
    "penaltyConceded": "penalty_conceded",
    "penaltyMiss": "penalty_miss",
    "penaltySave": "penalty_save",
    # Passing & creativity
    "touches": "touches",
    "totalPass": "total_pass",
    "accuratePass": "accurate_pass",
    "keyPass": "key_pass",
    "totalLongBalls": "total_long_balls",
    "accurateLongBalls": "accurate_long_balls",
    "totalCross": "total_cross",
    "accurateCross": "accurate_cross",
    "accurateOppositionHalfPasses": "accurate_opp_half_passes",
    "totalOppositionHalfPasses": "total_opp_half_passes",
    "accurateOwnHalfPasses": "accurate_own_half_passes",
    "totalOwnHalfPasses": "total_own_half_passes",
    "accurateFinalThirdPasses": "accurate_final_third_passes",
    "totalFinalThirdPasses": "total_final_third_passes",
    # Progression & carries
    "ballCarriesCount": "ball_carries_count",
    "progressiveBallCarriesCount": "progressive_ball_carries_count",
    "totalBallCarriesDistance": "total_ball_carries_distance",
    "totalProgressiveBallCarriesDistance": "progressive_ball_carries_distance",
    "totalProgression": "total_progression",
    "bestBallCarryProgression": "best_ball_carry_progression",
    # Dribbles & possession loss
    "totalContest": "total_contest",
    "wonContest": "won_contest",
    "dispossessed": "dispossessed",
    "possessionLostCtrl": "possession_lost_ctrl",
    "unsuccessfulTouch": "unsuccessful_touch",
    # Duels & fouls
    "duelWon": "duel_won",
    "duelLost": "duel_lost",
    "aerialWon": "aerial_won",
    "aerialLost": "aerial_lost",
    "fouls": "fouls",
    "wasFouled": "was_fouled",
    # Defending
    "totalTackle": "total_tackle",
    "wonTackle": "won_tackle",
    "challengeLost": "challenge_lost",
    "interceptionWon": "interception_won",
    "totalClearance": "total_clearance",
    "clearanceOffLine": "clearance_off_line",
    "outfielderBlock": "outfielder_block",
    "ballRecovery": "ball_recovery",
    "lastManTackle": "last_man_tackle",
    "errorLeadToAShot": "error_lead_to_shot",
    "errorLeadToAGoal": "error_lead_to_goal",
    # Goalkeeping
    "saves": "saves",
    "savedShotsFromInsideTheBox": "saves_inside_box",
    "goalsConceded": "goals_conceded",
    "punches": "punches",
    "goodHighClaim": "good_high_claim",
    "crossNotClaimed": "cross_not_claimed",
    "penaltyFaced": "penalty_faced",
    "totalKeeperSweeper": "total_keeper_sweeper",
    "accurateKeeperSweeper": "accurate_keeper_sweeper",
    "goalsPrevented": "goals_prevented",
    "keeperSaveValue": "keeper_save_value",
    # SofaScore / Opta value models
    "passValueNormalized": "pass_value_normalized",
    "dribbleValueNormalized": "dribble_value_normalized",
    "defensiveValueNormalized": "defensive_value_normalized",
    "shotValueNormalized": "shot_value_normalized",
    "goalkeeperValueNormalized": "goalkeeper_value_normalized",
}

FLOAT_PLAYER_COLS = {
    "rating",
    "expected_goals",
    "expected_goals_on_target",
    "expected_assists",
    "total_ball_carries_distance",
    "progressive_ball_carries_distance",
    "total_progression",
    "best_ball_carry_progression",
    "goals_prevented",
    "keeper_save_value",
    "pass_value_normalized",
    "dribble_value_normalized",
    "defensive_value_normalized",
    "shot_value_normalized",
    "goalkeeper_value_normalized",
}


def _build_player_stat_columns_ddl() -> str:
    lines = []
    for col in PLAYER_STAT_COLUMN_MAP.values():
        col_type = "DOUBLE" if col in FLOAT_PLAYER_COLS else "INTEGER"
        lines.append(f"    {col} {col_type},")
    return "\n".join(lines)


DDL_STATEMENTS: list[str] = [
    """
    CREATE TABLE IF NOT EXISTS dim_competitions (
        unique_tournament_id INTEGER NOT NULL,
        season_id INTEGER NOT NULL,
        tournament_id INTEGER NOT NULL,
        competition_name VARCHAR,
        group_name VARCHAR,
        season_year VARCHAR,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        PRIMARY KEY (unique_tournament_id, season_id, tournament_id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS dim_teams (
        team_id INTEGER NOT NULL,
        unique_tournament_id INTEGER NOT NULL,
        season_id INTEGER NOT NULL,
        tournament_id INTEGER,
        group_name VARCHAR,
        name VARCHAR NOT NULL,
        short_name VARCHAR,
        slug VARCHAR,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        PRIMARY KEY (team_id, unique_tournament_id, season_id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS dim_players (
        player_id INTEGER PRIMARY KEY,
        name VARCHAR NOT NULL,
        short_name VARCHAR,
        slug VARCHAR,
        position VARCHAR,
        height INTEGER,
        preferred_foot VARCHAR,
        date_of_birth_ts BIGINT,
        country_alpha2 VARCHAR,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS matches (
        match_id INTEGER PRIMARY KEY,
        unique_tournament_id INTEGER NOT NULL,
        season_id INTEGER NOT NULL,
        tournament_id INTEGER,
        round_number INTEGER,
        start_timestamp BIGINT,
        match_date DATE,
        status_type VARCHAR,
        home_team_id INTEGER NOT NULL,
        away_team_id INTEGER NOT NULL,
        home_score INTEGER,
        away_score INTEGER,
        home_score_ht INTEGER,
        away_score_ht INTEGER,
        winner_code INTEGER,
        has_lineups BOOLEAN DEFAULT FALSE,
        has_statistics BOOLEAN DEFAULT FALSE,
        has_shotmap BOOLEAN DEFAULT FALSE,
        has_incidents BOOLEAN DEFAULT FALSE,
        has_graph BOOLEAN DEFAULT FALSE,
        ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS team_match_stats (
        match_id INTEGER NOT NULL,
        team_id INTEGER NOT NULL,
        is_home BOOLEAN NOT NULL,
        period VARCHAR NOT NULL,
        stat_group VARCHAR,
        stat_key VARCHAR NOT NULL,
        stat_name VARCHAR,
        value_num DOUBLE,
        value_total DOUBLE,
        raw_text VARCHAR,
        PRIMARY KEY (match_id, team_id, period, stat_key)
    );
    """,
    f"""
    CREATE TABLE IF NOT EXISTS player_match_stats (
        match_id INTEGER NOT NULL,
        player_id INTEGER NOT NULL,
        team_id INTEGER NOT NULL,
        is_home BOOLEAN NOT NULL,
        starter BOOLEAN NOT NULL,
        position VARCHAR,
        shirt_number INTEGER,
        captain BOOLEAN DEFAULT FALSE,
{_build_player_stat_columns_ddl()}
        extra_stats_json JSON,
        PRIMARY KEY (match_id, player_id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS shots (
        match_id INTEGER NOT NULL,
        shot_id BIGINT NOT NULL,
        player_id INTEGER,
        team_id INTEGER,
        is_home BOOLEAN,
        time INTEGER,
        added_time INTEGER,
        shot_type VARCHAR,
        situation VARCHAR,
        body_part VARCHAR,
        goal_mouth_location VARCHAR,
        xg DOUBLE,
        xgot DOUBLE,
        x DOUBLE,
        y DOUBLE,
        goal_mouth_y DOUBLE,
        goal_mouth_z DOUBLE,
        block_x DOUBLE,
        block_y DOUBLE,
        goal_type VARCHAR,
        is_goal BOOLEAN,
        is_own_goal BOOLEAN,
        PRIMARY KEY (match_id, shot_id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS heatmaps (
        match_id INTEGER NOT NULL,
        player_id INTEGER NOT NULL,
        team_id INTEGER NOT NULL,
        point_idx INTEGER NOT NULL,
        x DOUBLE NOT NULL,
        y DOUBLE NOT NULL,
        PRIMARY KEY (match_id, player_id, point_idx)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS incidents (
        match_id INTEGER NOT NULL,
        incident_idx INTEGER NOT NULL,
        incident_id BIGINT,
        incident_type VARCHAR,
        incident_class VARCHAR,
        time INTEGER,
        added_time INTEGER,
        is_home BOOLEAN,
        player_id INTEGER,
        assist_player_id INTEGER,
        player_in_id INTEGER,
        player_out_id INTEGER,
        home_score INTEGER,
        away_score INTEGER,
        reason VARCHAR,
        PRIMARY KEY (match_id, incident_idx)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS match_momentum (
        match_id INTEGER NOT NULL,
        minute DOUBLE NOT NULL,
        value DOUBLE NOT NULL,
        PRIMARY KEY (match_id, minute)
    );
    """,
]


def get_connection(db_path: Path = DB_PATH) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection, creating parent directories if needed."""
    ensure_directories()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(db_path))


def init_db(db_path: Path = DB_PATH) -> None:
    """Create all tables idempotently in DuckDB."""
    with get_connection(db_path) as con:
        for stmt in DDL_STATEMENTS:
            con.execute(stmt)


if __name__ == "__main__":
    init_db()
    with get_connection() as con:
        tables = [row[0] for row in con.execute("SHOW TABLES").fetchall()]
    print(f"DuckDB initialized at {DB_PATH}")
    print(f"Tables ({len(tables)}): {', '.join(tables)}")
