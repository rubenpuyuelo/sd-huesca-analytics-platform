"""Centralized project configuration and portable paths."""

from dataclasses import dataclass
from pathlib import Path

# Project directories (portable via pathlib)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "sofascore"
DB_DIR = DATA_DIR / "db"
EXPORTS_DIR = DATA_DIR / "exports"

DB_PATH = DB_DIR / "futbol_scouting.duckdb"

# SofaScore API settings (same-origin via Playwright)
SOFASCORE_HOME_URL = "https://www.sofascore.com/"
SOFASCORE_API_BASE = "https://www.sofascore.com/api/v1"

# Target team
HUESCA_TEAM_ID = 24265


@dataclass(frozen=True)
class CompetitionConfig:
    """Configuration for a competition + season in SofaScore."""

    key: str
    name: str
    unique_tournament_id: int
    season_id: int
    focus_team_id: int | None = None
    group_tournament_id: int | None = None  # Auto-detected via focus_team_id if None

    @property
    def raw_season_dir(self) -> Path:
        return RAW_DIR / f"{self.unique_tournament_id}_{self.season_id}"


COMPETITIONS: dict[str, CompetitionConfig] = {
    "1rfef_2627": CompetitionConfig(
        key="1rfef_2627",
        name="Primera Federación",
        unique_tournament_id=17073,
        season_id=97382,
        focus_team_id=HUESCA_TEAM_ID,
    ),
    # Extensible to LaLiga (fill season_id when needed)
    "laliga": CompetitionConfig(
        key="laliga",
        name="LaLiga",
        unique_tournament_id=8,
        season_id=0,
        focus_team_id=None,
    ),
}

# Scraper politeness and retry defaults
DEFAULT_MIN_DELAY_SEC = 0.35
DEFAULT_MAX_DELAY_SEC = 0.85
DEFAULT_MATCH_MIN_DELAY_SEC = 0.8
DEFAULT_MATCH_MAX_DELAY_SEC = 1.6
DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF_BASE_SEC = 2.0


def ensure_directories() -> None:
    """Ensure base data directories exist."""
    for d in (RAW_DIR, DB_DIR, EXPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
