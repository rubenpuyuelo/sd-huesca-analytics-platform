"""Generate the standard SD Huesca tactical visualization pack in outputs/viz/."""

from __future__ import annotations

import logging
from pathlib import Path

from src.config import HUESCA_TEAM_ID
from src.viz.heatmaps import plot_player_heatmap
from src.viz.pizza_plots import plot_player_pizza
from src.viz.shotmaps import plot_shotmap_and_goal
from src.viz.team_trends import plot_team_trends
from src.viz.theme import OUTPUTS_VIZ_DIR, ensure_viz_dir

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def generate_huesca_pack(out_dir: Path = OUTPUTS_VIZ_DIR) -> list[Path]:
    """Generate the core validation visual suite for SD Huesca (J1–J16)."""
    ensure_viz_dir(out_dir)
    generated: list[Path] = []

    tasks = [
        (
            "Shotmap SD Huesca (a favor)",
            lambda: plot_shotmap_and_goal(
                output_path=out_dir / "shotmap_huesca_for.png",
                team_id=HUESCA_TEAM_ID,
                mode="for",
            ),
        ),
        (
            "Shotmap SD Huesca (en contra)",
            lambda: plot_shotmap_and_goal(
                output_path=out_dir / "shotmap_huesca_against.png",
                team_id=HUESCA_TEAM_ID,
                mode="against",
            ),
        ),
        (
            "Heatmap Víctor García (temporada)",
            lambda: plot_player_heatmap(
                player_name="Víctor García",
                output_path=out_dir / "heatmap_victor_garcia_season.png",
            ),
        ),
        (
            "Heatmap Diego Gómez (temporada)",
            lambda: plot_player_heatmap(
                player_name="Diego Gómez",
                output_path=out_dir / "heatmap_diego_gomez_season.png",
            ),
        ),
        (
            "Pizza plot Gianfranco Gazzaniga (GK)",
            lambda: plot_player_pizza(
                player_name="Gianfranco Gazzaniga",
                team_name="Huesca",
                output_path=out_dir / "pizza_gianfranco_gazzaniga_gk.png",
            ),
        ),
        (
            "Pizza plot Víctor García (FB)",
            lambda: plot_player_pizza(
                player_name="Víctor García",
                team_name="Huesca",
                output_path=out_dir / "pizza_victor_garcia_fb.png",
            ),
        ),
        (
            "Pizza plot Diego Gómez (AM_W)",
            lambda: plot_player_pizza(
                player_name="Diego Gómez",
                team_name="Huesca",
                output_path=out_dir / "pizza_diego_gomez_am_w.png",
            ),
        ),
        (
            "Evolución temporal SD Huesca (J1–J16)",
            lambda: plot_team_trends(
                team_id=HUESCA_TEAM_ID,
                output_path=out_dir / "trends_huesca.png",
            ),
        ),
    ]

    for label, fn in tasks:
        path = fn()
        generated.append(path)
        logger.info("Generated %-40s -> %s", label, path.name)

    return generated


if __name__ == "__main__":
    paths = generate_huesca_pack()
    print(f"Generated {len(paths)} visualizations in {OUTPUTS_VIZ_DIR}")
