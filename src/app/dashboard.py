"""SD Huesca Scouting & Analytics — Interactive Streamlit Dashboard.

Run locally with:
    streamlit run src/app/dashboard.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

# Ensure project root is on sys.path when launched via `streamlit run src/app/dashboard.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import duckdb
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.app.era_comparator_view import render_era_comparator_tab
from src.app.scatter_gallery import render_scatter_gallery
from src.app.simple_overview_view import render_simple_overview_tab
from src.app.team_styles_view import render_team_styles_tab
from src.config import DB_PATH, HUESCA_TEAM_ID
from src.viz.heatmaps import plot_player_heatmap
from src.viz.match_center import (
    build_match_shotmap_figure,
    build_momentum_figure,
    build_stint_momentum_figure,
)
from src.viz.pizza_plots import (
    ROLE_LABELS_ES,
    ROLE_PIZZA_SPECS,
    build_comparison_pizza_figure,
    plot_player_pizza,
)
from src.viz.shotmaps import plot_shotmap_and_goal
from src.viz.team_trends import plot_team_trends
from src.viz.theme import BG_DARK, BG_PANEL, HUESCA_BLUE_BRIGHT, HUESCA_GARNET_BRIGHT

st.set_page_config(
    page_title="SD Huesca | Scouting & Analytics 1 RFEF G2",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Polished SD Huesca dark tactical CSS
st.markdown(
    f"""
    <style>
        .stApp {{ background-color: {BG_DARK}; }}
        .block-container {{ padding-top: 1.25rem; padding-bottom: 2.5rem; max-width: 1460px; }}
        .huesca-banner {{
            background: linear-gradient(135deg, #0F1C33 0%, #162440 60%, #261226 100%);
            border: 1px solid #263858;
            border-left: 5px solid #A50044;
            border-radius: 12px;
            padding: 16px 22px;
            margin-bottom: 14px;
        }}
        .huesca-banner h1 {{
            margin: 0; font-size: 1.65rem; font-weight: 800; color: #F3F6FC; letter-spacing: -0.3px;
        }}
        .huesca-banner p {{
            margin: 4px 0 0 0; font-size: 0.90rem; color: #9FB0CC;
        }}
        .tab-intro {{
            background-color: #10192B;
            border: 1px solid #223250;
            border-left: 3px solid #2B7DE9;
            border-radius: 8px;
            padding: 10px 14px;
            margin-bottom: 14px;
            font-size: 0.88rem;
            color: #C7D4EA;
        }}
        div[data-testid="stMetric"] {{
            background-color: {BG_PANEL};
            border: 1px solid #243450;
            border-radius: 10px;
            padding: 12px 15px;
        }}
        div[data-testid="stExpander"] {{
            background-color: #10192A;
            border: 1px solid #223250;
            border-radius: 8px;
        }}
        button[data-baseweb="tab"] {{
            font-weight: 600;
            padding: 8px 14px;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


def render_tab_intro(html_text: str) -> None:
    """Render a clean, compact explanation strip at the top of a tab."""
    st.markdown(f'<div class="tab-intro">{html_text}</div>', unsafe_allow_html=True)


# Centralized Spanish tooltips for KPI cards, filters, and DataFrame column headers
COLUMN_HELP: dict[str, str] = {
    "rank_pts": "Posición en la clasificación del Grupo 2 por puntos reales.",
    "rank_xpts": "Posición en el Grupo 2 por Puntos Esperados (xPts, simulación Monte Carlo 10.000 veces).",
    "team_name": "Nombre del club en Primera Federación Grupo 2.",
    "matches": "Partidos jugados en el split seleccionado.",
    "pts": "Puntos reales sumados (3 victoria, 1 empate, 0 derrota).",
    "xpts": "Expected Points (xPts): puntos esperados según la calidad (xG) de los tiros de cada partido (10.000 sims Monte Carlo).",
    "pts_minus_xpts": "Diferencia entre puntos reales y esperados. Positivo = sobrerrendimiento; negativo = menos puntos de los merecidos.",
    "gf": "Goles a favor.",
    "ga": "Goles en contra.",
    "xg": "Expected Goals (xG) a favor: suma de probabilidades de gol de todos los tiros realizados (excl. goles en propia).",
    "xga": "Expected Goals Against (xGA): xG concedido al rival (excl. goles en propia).",
    "npxg": "Non-Penalty xG: xG generado sin contar penaltis.",
    "npxga": "Non-Penalty xGA: xG concedido sin contar penaltis.",
    "npxgd": "Saldo NPxG − NPxGA (sin penaltis). Mide la superioridad real en juego continuado.",
    "gf_minus_xgot": "Goles anotados menos xGOT generado. Negativo = los porteros rivales pararon más de lo esperado o faltó precisión.",
    "xgota_minus_ga": "xGOT recibido menos goles encajados. Positivo = nuestra portería evitó goles por encima de lo esperado.",
    "possession_avg": "Porcentaje medio de posesión del balón.",
    "field_tilt_pct": "Field Tilt (%): cuota de pases en campo rival frente al total de ambos equipos. Mide dominio territorial.",
    "ppda_proxy": "PPDA Proxy: pases del rival en su propio campo por cada acción defensiva nuestra (entradas + intercepciones + faltas). Más bajo = mayor intensidad defensiva.",
    "rk": "Ranking de similitud (1 = perfil más parecido en el Grupo 2).",
    "sim_pct": "Similitud de perfil (0–100%) basada en z-scores y similitud coseno ponderada dentro del mismo rol táctico.",
    "jugador": "Nombre del jugador.",
    "player_name": "Nombre del jugador.",
    "equipo": "Equipo actual en Primera Federación Grupo 2.",
    "min": "Minutos totales disputados.",
    "minutes_played": "Minutos totales disputados en liga.",
    "matches_played": "Partidos jugados.",
    "rtg": "Rating medio SofaScore (escala 0–10).",
    "avg_rating": "Rating medio SofaScore (escala 0–10).",
    "delta_rtg": "Diferencia de rating medio respecto al jugador del Huesca (positivo = mayor rendimiento medio).",
    "delta_pct_rtg": "Diferencia de percentil de rating dentro del mismo rol táctico.",
    "npxg90": "NPxG por 90 minutos: calidad de remate generada sin penaltis.",
    "xa90": "Expected Assists (xA) por 90 minutos: calidad de los pases que terminan en tiro.",
    "npxg_xa90": "Suma de NPxG + xA por 90 minutos (contribución ofensiva esperada total sin penaltis).",
    "kp90": "Pases clave por 90 minutos (pases que habilitan un remate).",
    "prog90": "Progresión total por 90 minutos (metros avanzados mediante pases y conducciones progresivas).",
    "wtkl_padj": "Entradas ganadas por 90 min ajustadas por posesión rival (PAdj = p90 × 50 / (100 − PosEq)).",
    "int_padj": "Intercepciones por 90 min ajustadas por posesión rival (PAdj).",
    "rec_padj": "Recuperaciones de balón por 90 min ajustadas por posesión rival (PAdj).",
    "pos": "Posición base en SofaScore (G, D, M, F).",
    "tactical_role": "Rol táctico asignado por formación y perfil Opta (GK, CB, FB, DM_CM, AM_W, ST).",
    "gol": "Goles anotados en el partido.",
    "asis": "Asistencias en el partido.",
    "pas_ok": "Pases completados con éxito.",
    "pas_tot": "Pases totales intentados.",
    "prog": "Metros de progresión total en el partido.",
    "entr": "Entradas ganadas en el partido.",
    "interc": "Intercepciones en el partido.",
    "recup": "Recuperaciones de balón en el partido.",
    "duo_group": "Bloque táctico de la pareja (Centrales o Doble Pivote).",
    "duo_label": "Jugadores que comparten minutos en el campo.",
    "matches_together": "Partidos en los que coincidieron sobre el césped.",
    "min_together": "Minutos exactos jugados juntos (según modo ALL o 11v11).",
    "npxg_p90": "NPxG generado por el equipo por cada 90 minutos.",
    "npxga_p90": "NPxGA concedido por el equipo por cada 90 minutos.",
    "npxgd_p90": "Saldo NPxGD (NPxG − NPxGA) por cada 90 minutos.",
    "momentum_avg": "Momentum medio del Huesca (positivo = dominio del Huesca; negativo = dominio rival).",
    "home_pct": "Porcentaje de esos minutos disputados en El Alcoraz (control de sesgo de localía).",
    "avg_opp_npxgd": "NPxGD medio de temporada de los rivales enfrentados (positivo = rivales más fuertes).",
    "game_state": "Estado del marcador ANTES de cada remate (Ganando, Empatando o Perdiendo).",
    "minutes": "Minutos totales jugados en ese estado del marcador.",
    "pct_time": "Porcentaje del tiempo total de temporada en ese estado.",
    "goals_for": "Goles a favor (excl. goles en propia).",
    "goals_against": "Goles en contra (excl. goles en propia).",
    "time_band": "Franja de 15 minutos del partido.",
    "shots_for": "Remates totales a favor.",
    "shots_against": "Remates totales recibidos.",
    "venue": "Localía (ALL = total, HOME = El Alcoraz, AWAY = visitante).",
    "situation_group": "Fase de juego del remate (Jugada abierta, Balón parado, Transición o Penalti).",
    "xg_for": "xG total a favor en esa situación.",
    "xg_against": "xG total concedido en esa situación.",
    "xg_diff": "Saldo xG (Favor − Contra) en esa situación.",
    "tag": "Criterio por el que fue seleccionado como jugador peligroso del rival.",
}


PIZZA_METRIC_EXPLANATIONS: dict[str, str] = {
    "pct_npxg_p90": "**NPxG/90:** Goles esperados sin penaltis por 90 min (calidad de los remates que genera el jugador).",
    "pct_xa_p90": "**xA/90:** Asistencias esperadas por 90 min (calidad de los pases que habilitan remates).",
    "pct_npxg_xa_p90": "**NPxG+xA/90:** Contribución ofensiva esperada total sin penaltis por 90 min.",
    "pct_shots_p90": "**Tiros/90:** Volumen total de remates por 90 min.",
    "pct_big_chance_created_p90": "**Grandes ocas./90:** Ocasiones claras de gol creadas para compañeros por 90 min.",
    "pct_key_pass_p90": "**Pases clave/90:** Últimos pases que terminan en un remate de un compañero por 90 min.",
    "pct_accurate_pass_p90": "**Pases precisos/90:** Volumen de pases completados con éxito por 90 min.",
    "pct_pass_acc_pct": "**% Acierto pase:** Porcentaje de pases completados sobre intentados.",
    "pct_acc_opp_half_passes_p90": "**Pases campo rival/90:** Pases completados en campo contrario por 90 min (presencia en zonas altas).",
    "pct_acc_long_balls_p90": "**Balones largos/90:** Envíos en largo precisos por 90 min (cambios de orientación o salida directa).",
    "pct_acc_cross_p90": "**Centros prec./90:** Centros al área completados con éxito por 90 min.",
    "pct_prog_carries_p90": "**Conduc. prog./90:** Conducciones con balón que hacen avanzar significativamente al equipo por 90 min.",
    "pct_total_progression_p90": "**Progresión total/90:** Metros totales avanzados hacia portería rival (pases + conducciones) por 90 min.",
    "pct_won_contest_p90": "**Regates comp./90:** Regates exitosos en 1 contra 1 por 90 min.",
    "pct_duel_won_p90": "**Duelos gan./90:** Volumen total de duelos (suelo + aéreo) ganados por 90 min.",
    "pct_duel_win_pct": "**% Duelos ganados:** Eficacia en todos los duelos disputados.",
    "pct_aerial_won_p90": "**Duelos aéreos/90:** Duelos por alto ganados por 90 min.",
    "pct_aerial_win_pct": "**% Aéreos ganados:** Porcentaje de éxito en duelos aéreos.",
    "pct_won_tackle_padj_p90": "**Entradas gan. PAdj:** Entradas ganadas/90 ajustadas por posesión rival (cuánto roba cuando el equipo defiende).",
    "pct_interception_won_padj_p90": "**Intercep. PAdj/90:** Intercepciones/90 ajustadas por posesión rival (lectura de líneas de pase).",
    "pct_ball_recovery_padj_p90": "**Recup. PAdj/90:** Recuperaciones de balón dividido o suelto/90 ajustadas por posesión rival.",
    "pct_total_clearance_padj_p90": "**Despejes PAdj/90:** Despejes defensivos/90 ajustados por posesión rival.",
    "pct_goals_prevented_p90": "**Goles evitados/90:** Diferencia entre xGOT recibido y goles encajados por 90 min (positivo = para por encima de lo esperado).",
    "pct_save_pct": "**% Paradas:** Porcentaje de tiros a puerta detenidos sobre el total recibido.",
    "pct_avg_rating": "**Rating medio:** Valoración media SofaScore (0–10) en la temporada.",
}

CHART_GUIDES: dict[str, tuple[str, str]] = {
    "trends": (
        "ℹ️ Cómo leer el gráfico de Evolución Táctica",
        """
- **Panel superior (NPxG vs. NPxGA media móvil 5J):** suaviza el ruido de un partido suelto promediando las últimas 5 jornadas sin penaltis. **Relleno verde** = el Huesca genera más de lo que concede; **relleno rojo** = concede más de lo que genera.
- **Panel inferior (Puntos reales vs. xPts):** la línea blanca son los puntos reales y la dorada discontinua son los **xPts** (simulación Monte Carlo 10.000 veces con el xG de cada tiro). **Círculos azules** = partidos en El Alcoraz (C); **rombos grana** = fuera de casa (F).
""",
    ),
    "shotmap": (
        "ℹ️ Cómo leer el Mapa de Tiros y Portería",
        """
- **Medio campo (izquierda):** cada punto es un remate (excluyendo goles en propia puerta). Su **tamaño es proporcional al xG** (probabilidad previa de gol). **Rombos con borde dorado** = penaltis; **verde/grana** = gol; **azul** = parada; **naranja** = palo; **cuadrado gris** = bloqueado; **gris translúcido** = fuera.
- **Vista frontal de portería (derecha):** muestra solo remates a puerta o al palo. Su **tamaño es proporcional al xGOT** (calidad real de la colocación tras el golpeo).
- **Tarjetas KPI inferiores:** **xG** incluye penaltis; **NPxG** los excluye; **xGOT** mide la calidad de los tiros a puerta; **xG / Tiro** mide la calidad media de cada ocasión.
""",
    ),
    "heatmap": (
        "ℹ️ Cómo leer el Mapa de Calor Táctico",
        """
- **Dirección de ataque:** siempre de **izquierda a derecha** (flecha dorada inferior).
- **Mapa KDE (colores):** zonas azul oscuro = poca actividad; grana/dorado = máxima concentración de toques y acciones del jugador.
- **Cuadrícula 6×4 y porcentajes:** divide el campo en 24 zonas tácticas e indica el `%` de acciones en las zonas más frecuentes (≥6%). El **punto blanco con borde grana** marca la posición media del jugador.
""",
    ),
    "match_momentum": (
        "ℹ️ Cómo leer la curva de Momentum e Incidencias",
        """
- **Área por encima de 0:** dominio territorial y de llegadas del equipo **local**; **por debajo de 0:** dominio del **visitante**.
- **Línea vertical discontinua (45'):** descanso.
- **Iconos:** `⚽` señala cada gol en su minuto exacto; `🟥` marca tarjetas rojas o dobles amarillas.
""",
    ),
    "match_shotmap": (
        "ℹ️ Cómo leer el Mapa de Tiros del Partido",
        """
- El equipo **local** ataca hacia la **derecha** y el **visitante** hacia la **izquierda**.
- El **tamaño** de cada círculo es proporcional al **xG** del remate; las **estrellas** representan goles (excluyendo goles en propia puerta).
""",
    ),
}


def render_chart_guide(kind: str) -> None:
    """Render a compact collapsible guide explaining a static PNG / mplsoccer chart."""
    title, body = CHART_GUIDES[kind]
    with st.expander(title, expanded=False):
        st.markdown(body.strip())


def render_pizza_legend(role: str, is_comparison: bool = False) -> None:
    """Render a role-specific collapsible glossary explaining every slice of a PyPizza chart."""
    spec = ROLE_PIZZA_SPECS.get(role, ROLE_PIZZA_SPECS["DM_CM"])
    lbl = "ℹ️ Cómo leer esta Comparativa Pizza y qué mide cada estadística" if is_comparison else "ℹ️ Cómo leer este Pizza Plot y qué mide cada estadística"
    with st.expander(lbl, expanded=False):
        if is_comparison:
            st.markdown(
                "Cada porción muestra el **percentil (0–100)** dentro del mismo rol táctico en el Grupo 2 (solo jugadores cualificados ≥432 min). "
                "**Azul** = jugador del Huesca; **Dorado** = candidato del Grupo 2."
            )
        else:
            st.markdown(
                "Cada número es el **percentil (0–100)** frente a todos los jugadores cualificados (≥432 min) del mismo rol en el Grupo 2 "
                "(p. ej. `85` = supera al 85% de su posición). Bloques de color: **Grana** = Ataque, **Azul** = Progresión/Pase, **Dorado** = Defensa PAdj / Portería."
            )
        lines = [
            f"- {PIZZA_METRIC_EXPLANATIONS.get(col, f'**{name}:** percentil en el rol.')}"
            for col, name, _blk in spec
        ]
        st.markdown("\n".join(lines))


def auto_column_config(df: pd.DataFrame) -> dict[str, st.column_config.Column]:
    """Attach hover help tooltips automatically to every recognized column in a DataFrame."""
    cfg: dict[str, st.column_config.Column] = {}
    for col in df.columns:
        if col in COLUMN_HELP:
            cfg[col] = st.column_config.Column(help=COLUMN_HELP[col])
    return cfg


@st.cache_data(ttl=600)
def query_df(sql: str, params: list | None = None) -> pd.DataFrame:
    """Execute a read-only DuckDB query and return a cached DataFrame."""
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        if params:
            return con.execute(sql, params).df()
        return con.execute(sql).df()


@st.cache_data(ttl=600)
def render_cached_png(kind: str, **kwargs) -> bytes:
    """Render a reusable src/viz PNG into memory bytes so interactive browsing stays fast."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / f"{kind}.png"
        if kind == "trends":
            plot_team_trends(team_id=kwargs["team_id"], output_path=out)
        elif kind == "team_shotmap":
            plot_shotmap_and_goal(output_path=out, team_id=kwargs["team_id"], mode=kwargs["mode"])
        elif kind == "player_shotmap":
            plot_shotmap_and_goal(output_path=out, team_id=None, player_id=kwargs["player_id"])
        elif kind == "heatmap":
            plot_player_heatmap(player_name=kwargs["player_name"], output_path=out)
        elif kind == "pizza":
            plot_player_pizza(
                player_name=kwargs["player_name"],
                team_name=kwargs.get("team_name"),
                output_path=out,
            )
        else:
            raise ValueError(f"Unknown kind: {kind}")
        return out.read_bytes()


def _render_team_overview_main() -> None:
    """Sub-tab 1.1: SD Huesca team KPIs, trends, shotmaps, and Grupo 2 scatter + table."""
    render_tab_intro(
        "<b>Qué muestra esta pestaña:</b> rendimiento real vs. esperado de la SD Huesca frente a los 20 equipos del Grupo 2. "
        "<b>Valores altos</b> en <code>NPxG/p</code>, <code>Field Tilt</code> y <code>xPts</code> indican superioridad ofensiva/territorial; "
        "<b>valores bajos</b> en <code>NPxGA/p</code> y <code>PPDA Proxy</code> reflejan mayor solidez defensiva e intensidad de presión. "
        "Pasa el ratón sobre el icono <code>(?)</code> de cada tarjeta o cabecera para ver su fórmula exacta."
    )
    summary_df = query_df("SELECT * FROM v_team_season_summary")
    huesca_all = summary_df[(summary_df["team_id"] == HUESCA_TEAM_ID) & (summary_df["split"] == "ALL")].iloc[0]
    huesca_home = summary_df[(summary_df["team_id"] == HUESCA_TEAM_ID) & (summary_df["split"] == "HOME")].iloc[0]
    huesca_away = summary_df[(summary_df["team_id"] == HUESCA_TEAM_ID) & (summary_df["split"] == "AWAY")].iloc[0]

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric(
        "Puntos (Rank G2)",
        f"{int(huesca_all['pts'])} ({int(huesca_all['rank_pts'])}º)",
        f"xPts: {huesca_all['xpts']:.2f} ({int(huesca_all['rank_xpts'])}º)",
        help="Puntos reales sumados en liga y posición en el Grupo 2, comparados con los Puntos Esperados (xPts) obtenidos mediante 10.000 simulaciones Monte Carlo a partir del xG de cada partido.",
    )
    c2.metric(
        "NPxGD",
        f"{huesca_all['npxgd']:+.2f}",
        f"NPxG {huesca_all['npxg']:.1f} / NPxGA {huesca_all['npxga']:.1f}",
        help="Non-Penalty Expected Goal Difference (NPxG − NPxGA): diferencia entre goles esperados generados y concedidos excluyendo penaltis y goles en propia.",
    )
    c3.metric(
        "Field Tilt",
        f"{huesca_all['field_tilt_pct']:.1f}%",
        f"{int(huesca_all['rank_field_tilt'])}º en Grupo 2",
        help="Cuota de pases en campo rival del Huesca sobre el total de ambos equipos. Por encima del 50% indica dominio territorial en campo contrario.",
    )
    c4.metric(
        "Posesión Media",
        f"{huesca_all['possession_avg']:.1f}%",
        f"{int(huesca_all['rank_possession'])}º en Grupo 2",
        help="Porcentaje medio de posesión de balón del Huesca en sus partidos de Primera Federación Grupo 2.",
    )
    c5.metric(
        "Casa (El Alcoraz)",
        f"{int(huesca_home['pts'])} pts",
        f"NPxGD {huesca_home['npxgd']:+.2f} | FT {huesca_home['field_tilt_pct']:.1f}%",
        help="Rendimiento exclusivo como local en El Alcoraz: puntos, saldo NPxGD sin penaltis y Field Tilt (%).",
    )
    c6.metric(
        "Fuera de Casa",
        f"{int(huesca_away['pts'])} pts",
        f"NPxGD {huesca_away['npxgd']:+.2f} | PPDA {huesca_away['ppda_proxy']:.2f}",
        help="Rendimiento exclusivo como visitante: puntos, saldo NPxGD y PPDA Proxy (pases rivales en su campo por acción defensiva nuestra; más bajo = mayor intensidad defensiva).",
    )

    st.divider()

    col_left, col_right = st.columns([1.25, 1.0])
    with col_left:
        st.subheader("Evolución Táctica (J1–J16)")
        st.image(render_cached_png("trends", team_id=HUESCA_TEAM_ID), use_container_width=True)
        render_chart_guide("trends")

    with col_right:
        st.subheader("Mapa de Eficiencia del Grupo 2 (NPxG vs. NPxGA por partido)")
        g2_all = summary_df[summary_df["split"] == "ALL"].copy()
        g2_all["Destacado"] = g2_all["team_id"].apply(lambda x: "SD Huesca" if x == HUESCA_TEAM_ID else "Resto Grupo 2")
        fig_sc = px.scatter(
            g2_all,
            x="npxg_pm",
            y="npxga_pm",
            text="team_name",
            color="Destacado",
            size="pts",
            color_discrete_map={"SD Huesca": "#F5B700", "Resto Grupo 2": HUESCA_BLUE_BRIGHT},
            hover_data=["pts", "xpts", "npxgd", "field_tilt_pct", "possession_avg"],
            labels={"npxg_pm": "NPxG / partido (Ataque →)", "npxga_pm": "NPxGA / partido (← Mejor defensa)"},
        )
        fig_sc.update_traces(textposition="top center", textfont=dict(size=10, color="#F3F6FC"))
        fig_sc.update_yaxes(autorange="reversed")
        fig_sc.add_vline(x=float(g2_all["npxg_pm"].mean()), line_dash="dash", line_color="#6D7F9E", opacity=0.6)
        fig_sc.add_hline(y=float(g2_all["npxga_pm"].mean()), line_dash="dash", line_color="#6D7F9E", opacity=0.6)
        fig_sc.update_layout(
            paper_bgcolor=BG_PANEL,
            plot_bgcolor="#0F1A2B",
            font_color="#F3F6FC",
            height=470,
            margin=dict(l=20, r=20, t=20, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
        )
        st.plotly_chart(fig_sc, use_container_width=True)

    st.divider()
    st.subheader("Mapa de Tiros y Portería — SD Huesca")
    shot_mode = st.radio("Seleccionar vista:", ["A favor (xG / xGOT)", "En contra (xGA / xGOTA)"], horizontal=True)
    mode_key = "for" if shot_mode.startswith("A favor") else "against"
    st.image(render_cached_png("team_shotmap", team_id=HUESCA_TEAM_ID, mode=mode_key), use_container_width=True)
    render_chart_guide("shotmap")

    st.divider()
    st.subheader("Clasificación Avanzada — Primera Federación Grupo 2")
    split_opt = st.radio("Filtro de localía:", ["ALL", "HOME", "AWAY"], horizontal=True)
    tbl = summary_df[summary_df["split"] == split_opt].sort_values("rank_xpts")[
        [
            "rank_pts", "rank_xpts", "team_name", "matches", "pts", "xpts", "pts_minus_xpts",
            "gf", "ga", "xg", "xga", "npxgd", "gf_minus_xgot", "xgota_minus_ga",
            "possession_avg", "field_tilt_pct", "ppda_proxy",
        ]
    ]
    st.dataframe(tbl, use_container_width=True, hide_index=True, column_config=auto_column_config(tbl))


def render_tab_team_overview() -> None:
    """Tab 1: Team Overview split into Performance/Standings + Team Playstyles + Era Comparator."""
    sub_perf, sub_styles, sub_era = st.tabs(
        [
            "📊 Rendimiento y Clasificación",
            "🧠 Estilos de Juego (ADN Grupo 2)",
            "🔄 Comparador por Etapas (Entrenador / Rachas)",
        ]
    )
    with sub_perf:
        _render_team_overview_main()
    with sub_styles:
        render_team_styles_tab(query_df)
    with sub_era:
        render_era_comparator_tab(query_df)


def _render_player_individual_profile() -> None:
    """Sub-tab 2.1: Individual player profile with KPIs, role PyPizza, shotmap, and heatmap."""
    render_tab_intro(
        "<b>Qué muestra esta sub-pestaña:</b> radiografía individual normalizada por 90 minutos (<code>p90</code>) y ajustada por posesión rival (<code>PAdj</code>). "
        "En el <b>Pizza Plot</b>, valores cercanos a <b>100</b> significan élite dentro del mismo rol táctico en el Grupo 2; valores bajos indican menor volumen o eficacia en esa faceta."
    )
    players_df = query_df(
        """
        SELECT p.*, r.tactical_role, r.dominant_slot_share,
               EXISTS (SELECT 1 FROM heatmaps h WHERE h.player_id = p.player_id) AS has_heatmap,
               EXISTS (SELECT 1 FROM shots s WHERE s.player_id = p.player_id AND NOT COALESCE(s.is_own_goal, FALSE)) AS has_shots
        FROM v_player_season_p90 p
        LEFT JOIN player_tactical_roles r ON r.player_id = p.player_id
        ORDER BY p.minutes_played DESC
        """
    )

    f1, f2, f3 = st.columns([1.0, 1.0, 1.8])
    scope = f1.radio("Ámbito:", ["SD Huesca", "Todo el Grupo 2"], horizontal=True)
    filtered = players_df[players_df["team_id"] == HUESCA_TEAM_ID] if scope == "SD Huesca" else players_df
    roles = ["Todos"] + sorted(filtered["tactical_role"].dropna().unique().tolist())
    sel_role = f2.selectbox("Rol táctico:", roles)
    if sel_role != "Todos":
        filtered = filtered[filtered["tactical_role"] == sel_role]

    if filtered.empty:
        st.info("No hay jugadores para el filtro seleccionado.")
        return

    filtered = filtered.copy()
    filtered["label"] = (
        filtered["player_name"]
        + " ("
        + filtered["tactical_role"].fillna("?")
        + " | "
        + filtered["team_name"]
        + " | "
        + filtered["minutes_played"].astype(int).astype(str)
        + " min)"
    )
    sel_label = f3.selectbox("Jugador:", filtered["label"].tolist())
    row = filtered[filtered["label"] == sel_label].iloc[0]

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric(
        "Rol / Minutos",
        f"{row['tactical_role']}",
        f"{int(row['matches_played'])} PJ | {int(row['minutes_played'])} min",
        help="Rol táctico asignado combinando formación titular (lineups) y perfil Opta: GK (Portero), CB (Central), FB (Lateral/Carrilero), DM_CM (Mediocentro), AM_W (Mediapunta/Extremo), ST (Delantero).",
    )
    k2.metric(
        "Rating Medio",
        f"{row['avg_rating']:.2f}" if pd.notna(row["avg_rating"]) else "—",
        f"Pos. eq: {row['weighted_team_poss']:.1f}%",
        help="Valoración media SofaScore (0–10) y posesión media ponderada del equipo mientras el jugador estuvo en el campo (usada para calcular el ajuste PAdj).",
    )
    k3.metric(
        "NPxG / 90",
        f"{row['npxg_p90']:.2f}",
        f"xA/90: {row['xa_p90']:.2f}",
        help="NPxG/90: goles esperados sin penaltis por cada 90 minutos. xA/90: asistencias esperadas por cada 90 minutos.",
    )
    k4.metric(
        "Progresión / 90",
        f"{row['total_progression_p90']:.1f}",
        f"Carries/90: {row['prog_carries_p90']:.2f}",
        help="Metros totales avanzados hacia portería rival por 90 minutos (pases + conducciones progresivas) y número de conducciones progresivas/90.",
    )
    k5.metric(
        "Entr. Gan. PAdj",
        f"{row['won_tackle_padj_p90']:.2f}",
        f"Interc. PAdj: {row['interception_won_padj_p90']:.2f}",
        help="Entradas ganadas e intercepciones por 90 minutos ajustadas por posesión rival (PAdj = métrica_p90 × 50 / (100 − Posesión_Equipo)). Permite comparar defensas de equipos con distinta posesión.",
    )
    k6.metric(
        "Recup. PAdj / 90",
        f"{row['ball_recovery_padj_p90']:.2f}",
        f"Pase %: {row['pass_acc_pct']:.1f}%" if pd.notna(row["pass_acc_pct"]) else "",
        help="Recuperaciones de balón por 90 minutos ajustadas por posesión rival (PAdj) y porcentaje de acierto en el pase.",
    )

    st.divider()
    col_pizza, col_maps = st.columns([1.0, 1.15])

    with col_pizza:
        st.subheader(f"Pizza Plot de Percentiles ({ROLE_LABELS_ES.get(row['tactical_role'], row['tactical_role'])})")
        if bool(row["is_qualified_sample"]):
            st.image(
                render_cached_png("pizza", player_name=row["player_name"], team_name=row["team_name"]),
                use_container_width=True,
            )
            render_pizza_legend(str(row["tactical_role"]))
        else:
            st.warning(
                f"{row['player_name']} acumula {int(row['minutes_played'])} min "
                f"(umbral de muestra cualificada: ≥ {int(row['min_minutes_threshold'])} min). "
                "Los percentiles por rol se calculan solo sobre jugadores cualificados."
            )

    with col_maps:
        if bool(row["has_heatmap"]):
            st.subheader("Mapa de Calor Táctico (Temporada)")
            st.image(render_cached_png("heatmap", player_name=row["player_name"]), use_container_width=True)
            render_chart_guide("heatmap")
        if bool(row["has_shots"]):
            st.subheader("Mapa de Tiros Individual")
            st.image(render_cached_png("player_shotmap", player_id=int(row["player_id"])), use_container_width=True)
            render_chart_guide("shotmap")
        if not bool(row["has_heatmap"]) and not bool(row["has_shots"]):
            st.info("Este jugador no tiene tiros ni heatmap almacenado en DuckDB.")


def render_tab_player_analysis() -> None:
    """Tab 2: Player Analysis split into Individual Profile + 7-Map League Scatter Gallery."""
    sub_ind, sub_scat = st.tabs(
        [
            "👤 Perfil Individual",
            "🗺️ Mapas de Liga por Rol (Scatters)",
        ]
    )
    with sub_ind:
        _render_player_individual_profile()
    with sub_scat:
        render_scatter_gallery(query_df)


def render_tab_scouting() -> None:
    """Tab 3: Top-10 similar players in Grupo 2 + head-to-head PyPizza & metrics comparison."""
    render_tab_intro(
        "<b>Qué muestra esta pestaña:</b> motor de búsqueda de perfiles similares (<code>z-score</code> + similitud coseno ponderada dentro del mismo rol táctico). "
        "<b>Sim % alta</b> indica un perfil futbolístico casi clónico; <b>Δ Rating &gt; 0</b> señala una mejora directa de rendimiento respecto al jugador del Huesca."
    )
    huesca_qual = query_df(
        """
        SELECT p.player_id, p.player_name, r.tactical_role, p.minutes_played, p.avg_rating,
               rp.pct_avg_rating
        FROM v_player_season_p90 p
        JOIN player_tactical_roles r ON r.player_id = p.player_id
        JOIN v_player_role_percentiles rp ON rp.player_id = p.player_id
        WHERE p.team_id = ? AND p.is_qualified_sample = TRUE
        ORDER BY p.minutes_played DESC
        """,
        [HUESCA_TEAM_ID],
    )

    c1, c2, c3 = st.columns([1.6, 1.0, 1.0])
    huesca_qual["label"] = huesca_qual["player_name"] + " (" + huesca_qual["tactical_role"] + ")"
    sel_src_label = c1.selectbox("Jugador de referencia (SD Huesca):", huesca_qual["label"].tolist())
    src_row = huesca_qual[huesca_qual["label"] == sel_src_label].iloc[0]
    src_id = int(src_row["player_id"])
    src_role = str(src_row["tactical_role"])

    min_mins = c2.slider(
        "Minutos mínimos candidato:",
        min_value=432,
        max_value=1350,
        value=432,
        step=45,
        help="Filtra candidatos del Grupo 2 que hayan disputado al menos estos minutos (432 min = 30% de la temporada en J16).",
    )
    only_upgrades = c3.checkbox(
        "Solo mejoras de rating (Δ Rating ≥ 0)",
        value=False,
        help="Muestra únicamente candidatos con igual o mejor rating medio que el jugador del Huesca para separar mejoras directas de simples clones.",
    )

    sim_df = query_df(
        """
        SELECT s.similarity_rank AS rk,
               s.similarity_score AS sim_pct,
               s.similar_player_id,
               s.similar_player_name AS jugador,
               s.similar_team_name AS equipo,
               s.similar_minutes AS min,
               s.similar_avg_rating AS rtg,
               ROUND(s.similar_avg_rating - ?, 2) AS delta_rtg,
               ROUND(rp.pct_avg_rating - ?, 1) AS delta_pct_rtg,
               ROUND(p.npxg_p90, 2) AS npxg90,
               ROUND(p.xa_p90, 2) AS xa90,
               ROUND(p.total_progression_p90, 1) AS prog90,
               ROUND(p.won_tackle_padj_p90, 2) AS wtkl_padj,
               ROUND(p.interception_won_padj_p90, 2) AS int_padj,
               ROUND(p.ball_recovery_padj_p90, 2) AS rec_padj
        FROM huesca_scouting_similarity s
        JOIN v_player_season_p90 p ON p.player_id = s.similar_player_id
        JOIN v_player_role_percentiles rp ON rp.player_id = s.similar_player_id
        WHERE s.source_player_id = ?
          AND s.similar_minutes >= ?
        ORDER BY s.similarity_rank
        """,
        [float(src_row["avg_rating"]), float(src_row["pct_avg_rating"]), src_id, int(min_mins)],
    )
    if only_upgrades:
        sim_df = sim_df[sim_df["delta_rtg"] >= 0]

    st.subheader(f"Top Similares en Primera Federación Grupo 2 — Rol {src_role}")
    if sim_df.empty:
        st.info("Ningún candidato cumple los filtros actuales. Reduce el umbral de minutos o desmarca 'Solo mejoras'.")
        return

    sim_display = sim_df.drop(columns=["similar_player_id"])
    st.dataframe(
        sim_display,
        use_container_width=True,
        hide_index=True,
        column_config=auto_column_config(sim_display),
    )

    st.divider()
    cand_options = (sim_df["jugador"] + " (" + sim_df["equipo"] + " — Sim " + sim_df["sim_pct"].astype(str) + "%)").tolist()
    sel_cand_lbl = st.selectbox("Comparar cara a cara contra:", cand_options)
    cand_idx = cand_options.index(sel_cand_lbl)
    cand_id = int(sim_df.iloc[cand_idx]["similar_player_id"])

    col_p, col_t = st.columns([1.15, 1.0])
    with col_p:
        fig_cmp = build_comparison_pizza_figure(src_id, cand_id, db_path=DB_PATH)
        st.pyplot(fig_cmp, use_container_width=True)
        plt.close(fig_cmp)
        render_pizza_legend(src_role, is_comparison=True)

    with col_t:
        st.subheader("Tabla Comparativa de Métricas Clave (p90 / PAdj)")
        cmp_df = query_df(
            """
            SELECT player_id, player_name, team_name, minutes_played, avg_rating,
                   npxg_p90, xa_p90, shots_p90, key_pass_p90, pass_acc_pct,
                   acc_opp_half_passes_p90, prog_carries_p90, total_progression_p90,
                   won_contest_p90, won_tackle_padj_p90, interception_won_padj_p90,
                   ball_recovery_padj_p90, duel_win_pct, aerial_win_pct, goals_prevented_p90
            FROM v_player_season_p90
            WHERE player_id IN (?, ?)
            """,
            [src_id, cand_id],
        ).set_index("player_id")
        p1 = cmp_df.loc[src_id]
        p2 = cmp_df.loc[cand_id]
        metrics = [
            ("Minutos", "minutes_played", 0),
            ("Rating medio", "avg_rating", 2),
            ("NPxG / 90", "npxg_p90", 2),
            ("xA / 90", "xa_p90", 2),
            ("Tiros / 90", "shots_p90", 2),
            ("Pases clave / 90", "key_pass_p90", 2),
            ("% Acierto pase", "pass_acc_pct", 1),
            ("Pases campo rival / 90", "acc_opp_half_passes_p90", 1),
            ("Conducciones prog. / 90", "prog_carries_p90", 2),
            ("Progresión total / 90", "total_progression_p90", 1),
            ("Regates comp. / 90", "won_contest_p90", 2),
            ("Entradas gan. PAdj / 90", "won_tackle_padj_p90", 2),
            ("Intercepciones PAdj / 90", "interception_won_padj_p90", 2),
            ("Recuperaciones PAdj / 90", "ball_recovery_padj_p90", 2),
            ("% Duelos ganados", "duel_win_pct", 1),
            ("% Duelos aéreos", "aerial_win_pct", 1),
        ]
        rows = []
        for lbl, col, dec in metrics:
            v1 = float(p1[col]) if pd.notna(p1[col]) else 0.0
            v2 = float(p2[col]) if pd.notna(p2[col]) else 0.0
            rows.append(
                {
                    "Métrica": lbl,
                    str(p1["player_name"]): round(v1, dec),
                    str(p2["player_name"]): round(v2, dec),
                    "Diferencia (Cand − Ref)": round(v2 - v1, dec),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_tab_match_center() -> None:
    """Tab 4: Match Center for all 16 SD Huesca matches."""
    render_tab_intro(
        "<b>Qué muestra esta pestaña:</b> autopsia completa de cada partido de la SD Huesca (J1–J16): "
        "xG vs. resultado real, curva de <code>Momentum</code> con goles y tarjetas rojas, mapa de remates del encuentro y actuaciones individuales."
    )
    matches_df = query_df(
        """
        SELECT match_id, round_number, match_date, team_name, opp_team_name, is_home,
               gf, ga, pts, xpts, xg, xga, npxg, npxga, possession, field_tilt_pct, ppda_proxy
        FROM v_team_match_wide
        WHERE team_id = ?
        ORDER BY round_number DESC
        """,
        [HUESCA_TEAM_ID],
    )
    matches_df["label"] = matches_df.apply(
        lambda r: (
            f"J{int(r['round_number'])} ({r['match_date']}) | "
            + (f"Huesca {int(r['gf'])}-{int(r['ga'])} {r['opp_team_name']}" if r["is_home"] else f"{r['opp_team_name']} {int(r['ga'])}-{int(r['gf'])} Huesca")
        ),
        axis=1,
    )
    sel_m_lbl = st.selectbox("Seleccionar partido de la SD Huesca:", matches_df["label"].tolist())
    mrow = matches_df[matches_df["label"] == sel_m_lbl].iloc[0]
    mid = int(mrow["match_id"])

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Marcador (Huesca)",
        f"{int(mrow['gf'])} - {int(mrow['ga'])}",
        f"{int(mrow['pts'])} pts | xPts: {mrow['xpts']:.2f}",
        help="Resultado final desde la perspectiva del Huesca, puntos sumados y Puntos Esperados (xPts) del encuentro por Monte Carlo.",
    )
    k2.metric(
        "xG / xGA",
        f"{mrow['xg']:.2f} / {mrow['xga']:.2f}",
        f"Saldo: {mrow['xg'] - mrow['xga']:+.2f}",
        help="Goles esperados totales (incl. penaltis, excl. goles en propia) generados por el Huesca frente a los concedidos.",
    )
    k3.metric(
        "NPxG / NPxGA",
        f"{mrow['npxg']:.2f} / {mrow['npxga']:.2f}",
        f"Saldo: {mrow['npxg'] - mrow['npxga']:+.2f}",
        help="Goles esperados sin penaltis (Non-Penalty xG) generados frente a los concedidos en este partido.",
    )
    k4.metric(
        "Posesión",
        f"{mrow['possession']:.1f}%",
        f"Field Tilt: {mrow['field_tilt_pct']:.1f}%",
        help="Porcentaje de posesión del balón y Field Tilt (% de pases en campo rival frente al total de ambos equipos).",
    )
    k5.metric(
        "PPDA Proxy",
        f"{mrow['ppda_proxy']:.2f}",
        "Casa" if mrow["is_home"] else "Visitante",
        help="Pases del rival en su propio campo por cada acción defensiva nuestra (entradas + intercepciones + faltas). Más bajo = mayor intensidad defensiva.",
    )

    st.divider()
    fig_mom = build_momentum_figure(mid, db_path=DB_PATH)
    st.pyplot(fig_mom, use_container_width=True)
    plt.close(fig_mom)
    render_chart_guide("match_momentum")

    col_sm, col_pl = st.columns([1.05, 1.15])
    with col_sm:
        st.subheader("Mapa de Tiros del Encuentro")
        fig_sm = build_match_shotmap_figure(mid, db_path=DB_PATH)
        st.pyplot(fig_sm, use_container_width=True)
        plt.close(fig_sm)
        render_chart_guide("match_shotmap")

    with col_pl:
        st.subheader("Actuaciones Individuales")
        only_huesca = st.checkbox("Mostrar solo jugadores de la SD Huesca", value=True)
        p_match_df = query_df(
            """
            SELECT dt.name AS equipo, dp.name AS jugador, p.position AS pos,
                   p.minutes_played AS min, p.rating AS rtg,
                   COALESCE(p.goals, 0) AS gol, COALESCE(p.assists, 0) AS asis,
                   ROUND(COALESCE(p.expected_goals, 0), 2) AS xg,
                   ROUND(COALESCE(p.expected_assists, 0), 2) AS xa,
                   p.accurate_pass AS pas_ok, p.total_pass AS pas_tot,
                   ROUND(COALESCE(p.total_progression, 0), 1) AS prog,
                   COALESCE(p.won_tackle, 0) AS entr,
                   COALESCE(p.interception_won, 0) AS interc,
                   COALESCE(p.ball_recovery, 0) AS recup
            FROM player_match_stats p
            JOIN dim_players dp ON dp.player_id = p.player_id
            JOIN dim_teams_g2 dt ON dt.team_id = p.team_id
            WHERE p.match_id = ?
            ORDER BY p.rating DESC NULLS LAST, p.minutes_played DESC
            """,
            [mid],
        )
        if only_huesca:
            p_match_df = p_match_df[p_match_df["equipo"] == "Huesca"]
        st.dataframe(
            p_match_df,
            use_container_width=True,
            hide_index=True,
            height=430,
            column_config=auto_column_config(p_match_df),
        )


def _render_on_off_match_explorer(
    df_matches: pd.DataFrame,
    entity_label: str,
    is_duo: bool,
    key_prefix: str,
) -> None:
    """Visual match-by-match explorer with Plotly balance chart, clickable table, Momentum+Stint & Shotmap."""
    if df_matches.empty:
        st.info("No hay partidos para el filtro seleccionado.")
        return

    played_col = "played_together" if is_duo else "played"
    min_col = "min_together" if is_duo else "min_on"
    xg_on_col = "npxg_together" if is_duo else "npxg_on"
    xga_on_col = "npxga_together" if is_duo else "npxga_on"
    xgd_on_col = "npxgd_together" if is_duo else "npxgd_on"
    xg_off_col = "npxg_apart" if is_duo else "npxg_off"
    xga_off_col = "npxga_apart" if is_duo else "npxga_off"

    # 1. Visual match-by-match bar chart (J1..J16)
    chart_df = df_matches.copy()
    chart_df["j_lbl"] = chart_df.apply(
        lambda r: f"J{int(r['round_number'])} {'🏠' if r['is_home'] else '✈️'} {str(r['opp_team_name'])[:10]}",
        axis=1,
    )
    chart_df["bar_val"] = chart_df.apply(
        lambda r: float(r[xgd_on_col]) if bool(r[played_col]) and pd.notna(r[xgd_on_col]) else 0.0,
        axis=1,
    )
    bar_colors = [
        ("#2ECC71" if v >= 0 else "#E74C3C") if bool(p) else "#3B4D6B"
        for v, p in zip(chart_df["bar_val"], chart_df[played_col])
    ]
    bar_texts = [
        f"{v:+.2f} ({int(m)}')" if bool(p) else ("Separados" if is_duo else "No jugó")
        for v, m, p in zip(chart_df["bar_val"], chart_df[min_col], chart_df[played_col])
    ]

    fig_m = go.Figure(
        go.Bar(
            x=chart_df["j_lbl"],
            y=chart_df["bar_val"],
            marker_color=bar_colors,
            text=bar_texts,
            textposition="outside",
            customdata=chart_df[
                ["venue", "opp_team_name", "score", "opp_difficulty", "opp_archetype", xg_on_col, xga_on_col, min_col]
            ].to_numpy(),
            hovertemplate=(
                "<b>%{x}</b> (%{customdata[2]})<br>"
                "Rival: %{customdata[1]} · %{customdata[3]}<br>"
                "Estilo rival: %{customdata[4]}<br>"
                "Minutos en campo: %{customdata[7]:.0f}'<br>"
                "Peligro F: %{customdata[5]:.2f} | Peligro C: %{customdata[6]:.2f} | Saldo: %{y:+.2f}<extra></extra>"
            ),
        )
    )
    fig_m.add_hline(y=0, line_color="#9FB0CC", line_width=1.0)
    fig_m.update_layout(
        title=f"Saldo de ocasiones (NPxGD) por jornada con {entity_label} en el campo",
        yaxis_title="Saldo NPxGD en sus minutos",
        paper_bgcolor=BG_PANEL,
        plot_bgcolor="#0F1A2B",
        font_color="#F3F6FC",
        height=290,
        margin=dict(l=20, r=20, t=42, b=55),
        xaxis_tickangle=-25,
    )
    st.plotly_chart(fig_m, use_container_width=True)

    # 2. Clean clickable table (supports row click selection in Streamlit)
    disp = df_matches.copy()
    disp["Tramo"] = disp.apply(
        lambda r: f"{int(r['min_in'])}'–{int(r['min_out'])}' ({int(r[min_col])}')"
        if bool(r[played_col])
        else ("Separados" if is_duo else "No jugó"),
        axis=1,
    )
    if is_duo:
        cols_keep = [
            "round_number", "venue", "opp_team_name", "opp_difficulty", "opp_rank_xpts", "opp_archetype",
            "score", "Tramo", "npxg_together", "npxga_together", "npxgd_together",
            "shots_for_together", "shots_against_together", "npxg_apart", "npxga_apart",
        ]
        rename_map = {
            "round_number": "J", "venue": "Sede", "opp_team_name": "Rival",
            "opp_difficulty": "Dureza", "opp_rank_xpts": "Rk", "opp_archetype": "Estilo Rival",
            "score": "Res.", "npxg_together": "Peligro F (Juntos)", "npxga_together": "Peligro C (Juntos)",
            "npxgd_together": "Saldo", "shots_for_together": "Tiros F", "shots_against_together": "Tiros C",
            "npxg_apart": "Resto F", "npxga_apart": "Resto C",
        }
    else:
        cols_keep = [
            "round_number", "venue", "opp_team_name", "opp_difficulty", "opp_rank_xpts", "opp_archetype",
            "score", "Tramo", "npxg_on", "npxga_on", "npxgd_on", "npxg_off", "npxga_off",
            "player_rating", "player_goals", "player_assists", "player_recoveries",
        ]
        rename_map = {
            "round_number": "J", "venue": "Sede", "opp_team_name": "Rival",
            "opp_difficulty": "Dureza", "opp_rank_xpts": "Rk", "opp_archetype": "Estilo Rival",
            "score": "Res.", "npxg_on": "Peligro F (ON)", "npxga_on": "Peligro C (ON)",
            "npxgd_on": "Saldo (ON)", "npxg_off": "Peligro F (OFF)", "npxga_off": "Peligro C (OFF)",
            "player_rating": "Nota", "player_goals": "G", "player_assists": "A", "player_recoveries": "Recup.",
        }

    disp_tbl = disp[cols_keep].rename(columns=rename_map)
    st.caption("💡 **Haz clic en cualquier fila de la tabla** (o usa el selector de abajo) para abrir la curva de Momentum con su tramo exacto en el campo y el mapa de tiros del partido.")
    sel_event = st.dataframe(
        disp_tbl,
        use_container_width=True,
        hide_index=True,
        height=290,
        on_select="rerun",
        selection_mode="single-row",
        key=f"{key_prefix}_tbl",
    )

    # Determine selected match: row click takes priority, otherwise selectbox (defaulting to latest played match > J1)
    match_labels = [
        f"J{int(r['round_number'])} ({r['venue']}) vs {r['opp_team_name']} ({r['score']}) — "
        + (f"{int(r['min_in'])}'–{int(r['min_out'])}'" if bool(r[played_col]) else ("Separados" if is_duo else "No jugó"))
        for _, r in df_matches.iterrows()
    ]
    default_idx = 0
    for idx in range(len(df_matches) - 1, -1, -1):
        row_i = df_matches.iloc[idx]
        if bool(row_i[played_col]) and int(row_i["round_number"]) > 1:
            default_idx = idx
            break

    selected_rows = []
    if sel_event is not None and hasattr(sel_event, "selection"):
        selected_rows = sel_event.selection.get("rows", [])

    if selected_rows:
        sel_idx = int(selected_rows[0])
    else:
        sel_lbl = st.selectbox(
            "Partido seleccionado para radiografía (Momentum + Mapa de Tiros):",
            match_labels,
            index=default_idx,
            key=f"{key_prefix}_match_sel",
        )
        sel_idx = match_labels.index(sel_lbl)

    mrow = df_matches.iloc[sel_idx]
    mid = int(mrow["match_id"])
    played_flag = bool(mrow[played_col])
    m_in = float(mrow["min_in"]) if played_flag and pd.notna(mrow["min_in"]) else None
    m_out = float(mrow["min_out"]) if played_flag and pd.notna(mrow["min_out"]) else None

    # 3. Rich Match Deep-Dive Card: KPIs + Momentum (with ON stint band) + Match Shotmap
    stint_badge = (
        f"EN EL CAMPO: min {int(m_in)}'–{int(m_out)}' ({int(mrow[min_col])} min)"
        if played_flag and m_in is not None and m_out is not None
        else ("NO COINCIDIERON EN EL CAMPO" if is_duo else "NO JUGÓ ESTE PARTIDO")
    )
    st.markdown(
        f"""
        <div class="tab-intro" style="margin-top:0.5rem;">
            <b>🔎 Radiografía J{int(mrow['round_number'])} ({mrow['venue']}) vs. {mrow['opp_team_name']} ({mrow['score']})</b>
            · <span style="color:#F5B700;"><b>{stint_badge}</b></span><br/>
            <b>Dureza rival:</b> {mrow['opp_difficulty']} (Rank {int(mrow['opp_rank_xpts'])}º xPts) ·
            <b>Estilo del rival:</b> {mrow['opp_archetype']}
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Tramo en campo", f"{int(mrow[min_col])}'" if played_flag else "0'", stint_badge.split(":")[0])
    k2.metric(
        "Peligro F / C (ON)",
        f"{mrow[xg_on_col]:.2f} / {mrow[xga_on_col]:.2f}" if played_flag else "—",
        f"Saldo: {mrow[xgd_on_col]:+.2f}" if played_flag else "Sin minutos",
    )
    k3.metric(
        "Resto partido (OFF)",
        f"{mrow[xg_off_col]:.2f} / {mrow[xga_off_col]:.2f}",
        f"Saldo OFF: {mrow[xg_off_col] - mrow[xga_off_col]:+.2f}",
    )
    if is_duo:
        k4.metric(
            "Tiros JUNTOS (F / C)",
            f"{int(mrow['shots_for_together'])} / {int(mrow['shots_against_together'])}" if played_flag else "—",
            f"Dif: {int(mrow['shots_for_together']) - int(mrow['shots_against_together']):+d}" if played_flag else "",
        )
        k5.metric("Sede y Resultado", f"{mrow['venue']} · {mrow['score']}", f"Rival {int(mrow['opp_rank_xpts'])}º xPts")
    else:
        rat_txt = f"{mrow['player_rating']:.1f}" if played_flag and pd.notna(mrow["player_rating"]) else "—"
        k4.metric(
            "Nota SofaScore",
            rat_txt,
            f"G: {int(mrow['player_goals'])} · A: {int(mrow['player_assists'])}" if played_flag else "",
        )
        k5.metric(
            "Trabajo individual",
            f"{int(mrow['player_recoveries'])} recup." if played_flag else "—",
            f"Sede: {mrow['venue']} ({mrow['score']})",
        )

    c_mom, c_shot = st.columns([1.25, 1.0])
    with c_mom:
        fig_mom = build_stint_momentum_figure(mid, m_in, m_out, entity_label, DB_PATH)
        st.pyplot(fig_mom, use_container_width=True)
        plt.close(fig_mom)
    with c_shot:
        fig_sh = build_match_shotmap_figure(mid, DB_PATH)
        st.pyplot(fig_sh, use_container_width=True)
        plt.close(fig_sh)


def render_tab_deep_analysis() -> None:
    """Tab 5: True On/Off (minute-by-minute + score_scope + style), Duo Synergies, and Tactical Diagnostics."""
    render_tab_intro(
        "<b>Qué muestra esta pestaña:</b> impacto real minuto a minuto con cada jugador en el campo (<b>ON</b>) frente a sin él (<b>OFF</b>), "
        "sinergias de centrales/doble pivote y diagnóstico por estado del marcador, franjas de 15' y situaciones de tiro. "
        "<b>Δ NPxGD/90 positivo (verde)</b> = el Huesca rinde mejor con el jugador; <b>Δ NPxGA/90 negativo</b> = concede menos con él. Revisa siempre el filtro <code>Marcador neutro ±1</code> y las alertas de sesgo."
    )
    st.subheader("1. Impacto Real ON vs. OFF — Plantilla SD Huesca")

    fc1, fc2, fc3 = st.columns([1.2, 1.35, 1.15])
    filter_mode = fc1.radio(
        "Modo de minutos:",
        ["11v11", "ALL"],
        format_func=lambda x: "11v11 (sin expulsiones)" if x == "11v11" else "Todos los minutos",
        horizontal=True,
        help="11v11 excluye los minutos posteriores a cualquier tarjeta roja (propia o rival) para aislar el rendimiento en igualdad numérica.",
    )
    score_scope = fc2.radio(
        "Alcance de marcador:",
        ["ALL", "NEUTRAL_CLOSE", "TIED"],
        format_func=lambda x: {
            "ALL": "Todos",
            "NEUTRAL_CLOSE": "Marcador neutro (±1 gol)",
            "TIED": "Solo empatando (0-0)",
        }[x],
        horizontal=True,
        help="Filtra por estado del marcador (regla pre-shot): Marcador neutro (±1 gol) elimina minutos basura con 2+ goles de diferencia; Solo empatando aísla el juego con el partido empatado.",
    )
    thr_lbl = {"ALL": 270, "NEUTRAL_CLOSE": 200, "TIED": 150}[score_scope]
    only_reliable = fc3.checkbox(
        f"Solo muestra fiable (≥{thr_lbl}' ON y OFF)",
        value=True,
        help=f"Exige al menos {thr_lbl} minutos con el jugador en el campo (ON) y {thr_lbl} minutos sin él (OFF) para evitar ruido de muestras pequeñas.",
    )

    on_off_df = query_df(
        """
        SELECT * FROM v_huesca_on_off_exact
        WHERE filter_mode = ? AND score_scope = ?
        ORDER BY delta_npxgd_p90 DESC NULLS LAST
        """,
        [filter_mode, score_scope],
    )
    style_df = query_df("SELECT * FROM v_huesca_on_off_style")

    rank_df = on_off_df[on_off_df["reliable_sample"]].copy() if only_reliable else on_off_df.dropna(subset=["delta_npxgd_p90"]).copy()

    if not rank_df.empty:
        rank_sorted = rank_df.sort_values("delta_npxgd_p90", ascending=True)
        colors = ["#2ECC71" if v >= 0 else "#E74C3C" for v in rank_sorted["delta_npxgd_p90"]]
        fig_div = go.Figure(
            go.Bar(
                x=rank_sorted["delta_npxgd_p90"],
                y=rank_sorted["player_name"] + " (" + rank_sorted["tactical_role"].fillna("?") + ")",
                orientation="h",
                marker_color=colors,
                text=[f"{v:+.2f}" for v in rank_sorted["delta_npxgd_p90"]],
                textposition="outside",
                customdata=rank_sorted[
                    [
                        "delta_npxg_p90", "delta_npxga_p90", "min_on", "min_off",
                        "home_pct_on", "avg_opp_npxgd_on", "pct_min_winning_on", "pct_min_drawing_on", "pct_min_losing_on",
                    ]
                ].to_numpy(),
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Δ NPxGD/90: %{x:+.3f}<br>"
                    "Δ NPxG/90: %{customdata[0]:+.3f} | Δ NPxGA/90: %{customdata[1]:+.3f}<br>"
                    "Min ON: %{customdata[2]:.0f} | Min OFF: %{customdata[3]:.0f}<br>"
                    "Casa ON: %{customdata[4]:.1f}% | Rival NPxGD medio ON: %{customdata[5]:+.2f}<br>"
                    "Estado marcador ON: G %{customdata[6]:.0f}% / E %{customdata[7]:.0f}% / P %{customdata[8]:.0f}%<extra></extra>"
                ),
            )
        )
        fig_div.add_vline(x=0, line_color="#9FB0CC", line_width=1.2)
        fig_div.update_layout(
            title=f"Ranking Δ NPxGD/90 (ON − OFF) — {filter_mode} | Marcador: {score_scope}",
            xaxis_title="Diferencial NPxGD/90 (positivo = el Huesca mejora con el jugador en el campo)",
            paper_bgcolor=BG_PANEL,
            plot_bgcolor="#0F1A2B",
            font_color="#F3F6FC",
            height=max(360, 28 * len(rank_sorted) + 90),
            margin=dict(l=20, r=40, t=45, b=35),
        )
        st.plotly_chart(fig_div, use_container_width=True)

    # Individual player ON/OFF deep-dive card + bias alerts + style ON/OFF
    p_names = on_off_df["player_name"].tolist()
    sel_p = st.selectbox("Inspeccionar impacto individual detallado (ON/OFF + Estilo):", p_names)
    prow = on_off_df[on_off_df["player_name"] == sel_p].iloc[0]
    srow = style_df[style_df["player_name"] == sel_p].iloc[0]

    # Automatic bias & sample alerts (including game-state skew & micro-cameo filtering)
    is_rel = bool(prow["reliable_sample"])
    mc_excl = int(prow.get("micro_cameos_excluded", 0) or 0)
    mc_min = float(prow.get("micro_cameo_min_excluded", 0.0) or 0.0)

    alerts: list[str] = []
    if not is_rel:
        alerts.append(
            f"⚠️ **Muestra reducida ({score_scope}):** {int(prow['min_on'])}' ON / {int(prow['min_off'])}' OFF "
            f"(umbral fiable: ≥{int(prow['reliable_threshold'])}' en ambos). **Se priorizan los totales brutos** "
            f"(`NPxG ON = {prow['npxg_on_raw']:.2f}`, `NPxGA ON = {prow['npxga_on_raw']:.2f}`, saldo `{prow['npxgd_on_raw']:+.2f}`) "
            f"porque extrapolar a `p90` con pocos minutos amplifica el ruido."
        )
    if mc_excl > 0:
        alerts.append(
            f"🛡️ **Protección anti micro-cameos:** se excluyeron **{mc_excl}** tramo(s) individual(es) de <10' reales "
            f"({mc_min:.1f}' totales) del cálculo ON para evitar distorsiones de cambios en el 88'–90+."
        )
    if pd.notna(prow["home_pct_on"]) and pd.notna(prow["home_pct_off"]):
        home_gap = float(prow["home_pct_on"]) - float(prow["home_pct_off"])
        if abs(home_gap) >= 12.0:
            side_txt = "más minutos en Casa" if home_gap > 0 else "más minutos Fuera"
            alerts.append(
                f"🏟️ **Sesgo de localía:** jugó {side_txt} ({prow['home_pct_on']:.1f}% Casa ON vs. {prow['home_pct_off']:.1f}% Casa OFF)."
            )
    if pd.notna(prow["avg_opp_npxgd_on"]) and pd.notna(prow["avg_opp_npxgd_off"]):
        opp_gap = float(prow["avg_opp_npxgd_on"]) - float(prow["avg_opp_npxgd_off"])
        if abs(opp_gap) >= 2.5:
            diff_txt = "rivales más fuertes" if opp_gap > 0 else "rivales más débiles"
            alerts.append(
                f"⚔️ **Sesgo de calendario:** se enfrentó a {diff_txt} ON (NPxGD rival medio {prow['avg_opp_npxgd_on']:+.2f} vs. {prow['avg_opp_npxgd_off']:+.2f} OFF)."
            )
    if pd.notna(prow["pct_min_losing_on"]) and float(prow["pct_min_losing_on"]) >= 35.0:
        alerts.append(
            f"⏱️ **Contexto de marcador adverso:** jugó el **{prow['pct_min_losing_on']:.1f}%** de sus minutos perdiendo (revisa el filtro `Marcador neutro ±1`)."
        )
    for msg in alerts:
        st.warning(msg)

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric(
        "Minutos ON / OFF",
        f"{int(prow['min_on'])}' / {int(prow['min_off'])}'",
        f"Rol: {prow['tactical_role']}" + (f" · -{mc_excl} cameo" if mc_excl > 0 else ""),
        help="Minutos reales (incluyendo descuento) con el jugador en el campo (ON, excluyendo micro-cameos <10') frente a sin él (OFF).",
    )
    if is_rel:
        m2.metric(
            "Δ NPxGD / 90",
            f"{prow['delta_npxgd_p90']:+.3f}" if pd.notna(prow["delta_npxgd_p90"]) else "—",
            f"ON {prow['npxgd_p90_on']:+.2f} vs OFF {prow['npxgd_p90_off']:+.2f}" if pd.notna(prow["npxgd_p90_on"]) and pd.notna(prow["npxgd_p90_off"]) else "",
            help=f"Razón de sumas globales (SUM×90/min). Totales brutos ON: {prow['npxg_on_raw']:.2f} F − {prow['npxga_on_raw']:.2f} C = {prow['npxgd_on_raw']:+.2f}.",
        )
        m3.metric(
            "Δ NPxG / 90",
            f"{prow['delta_npxg_p90']:+.3f}" if pd.notna(prow["delta_npxg_p90"]) else "—",
            f"ON {prow['npxg_p90_on']:.2f} vs OFF {prow['npxg_p90_off']:.2f}" if pd.notna(prow["npxg_p90_on"]) and pd.notna(prow["npxg_p90_off"]) else "",
            help=f"NPxG bruto ON: {prow['npxg_on_raw']:.2f} (en {int(prow['min_on'])}') | OFF: {prow['npxg_off_raw']:.2f}.",
        )
        m4.metric(
            "Δ NPxGA / 90",
            f"{prow['delta_npxga_p90']:+.3f}" if pd.notna(prow["delta_npxga_p90"]) else "—",
            f"ON {prow['npxga_p90_on']:.2f} vs OFF {prow['npxga_p90_off']:.2f}" if pd.notna(prow["npxga_p90_on"]) and pd.notna(prow["npxga_p90_off"]) else "",
            delta_color="inverse",
            help=f"NPxGA bruto ON: {prow['npxga_on_raw']:.2f} (en {int(prow['min_on'])}') | OFF: {prow['npxga_off_raw']:.2f}. Negativo (verde) = concede menos con él.",
        )
    else:
        m2.metric(
            "NPxGD bruto ON",
            f"{prow['npxgd_on_raw']:+.2f}",
            f"⚠️ extrap. Δ/90: {prow['delta_npxgd_p90']:+.2f}" if pd.notna(prow["delta_npxgd_p90"]) else "Sin muestra ON",
            help="Muestra reducida: se muestra el saldo bruto acumulado (NPxG ON − NPxGA ON) en lugar de priorizar la extrapolación por 90 minutos.",
        )
        m3.metric(
            "NPxG bruto ON",
            f"{prow['npxg_on_raw']:.2f}",
            f"⚠️ extrap. ON/90: {prow['npxg_p90_on']:.2f}" if pd.notna(prow["npxg_p90_on"]) else "Sin muestra ON",
            help="Peligro ofensivo real acumulado (sin penaltis) mientras este jugador estuvo sobre el césped.",
        )
        m4.metric(
            "NPxGA bruto ON",
            f"{prow['npxga_on_raw']:.2f}",
            f"⚠️ extrap. ON/90: {prow['npxga_p90_on']:.2f}" if pd.notna(prow["npxga_p90_on"]) else "Sin muestra ON",
            delta_color="off",
            help="Peligro defensivo real concedido (sin penaltis) mientras este jugador estuvo sobre el césped.",
        )
    m5.metric(
        "Momentum ON / OFF",
        f"{prow['momentum_avg_on']:+.1f}" if pd.notna(prow["momentum_avg_on"]) else "—",
        f"OFF: {prow['momentum_avg_off']:+.1f}" if pd.notna(prow["momentum_avg_off"]) else "",
        help="Momentum medio de SofaScore orientado al Huesca (positivo = dominio del Huesca; negativo = dominio rival) en sus minutos ON vs. OFF.",
    )
    if pd.notna(prow["pct_min_winning_on"]):
        m6.metric(
            "Estado Marcador ON",
            f"G {prow['pct_min_winning_on']:.0f}% | E {prow['pct_min_drawing_on']:.0f}%",
            f"Perdiendo: {prow['pct_min_losing_on']:.0f}% | Neutro ±1: {prow['pct_min_neutral_on']:.0f}%",
            help="Reparto del tiempo que jugó este futbolista Ganando (G), Empatando (E), Perdiendo y en marcador neutro (±1 gol). Sirve para detectar si jugó sobre todo con marcadores a favor o en contra.",
        )
    else:
        m6.metric("Estado Marcador ON", "—", "", help="Reparto de minutos jugados Ganando, Empatando y Perdiendo.")

    st.caption(
        f"**Impacto de estilo por partido** ({int(srow['matches_high_60'])} partidos ≥60 min vs. {int(srow['matches_low_30'])} partidos <30 min / DNP):"
    )
    style_tbl = pd.DataFrame(
        [
            {"Métrica de estilo": "Posesión (%)", "≥60 min": srow["poss_high"], "<30 min": srow["poss_low"], "Δ": srow["delta_poss"]},
            {"Métrica de estilo": "Field Tilt (%)", "≥60 min": srow["field_tilt_high"], "<30 min": srow["field_tilt_low"], "Δ": srow["delta_field_tilt"]},
            {"Métrica de estilo": "PPDA Proxy", "≥60 min": srow["ppda_high"], "<30 min": srow["ppda_low"], "Δ": srow["delta_ppda"]},
            {"Métrica de estilo": "% Balón largo", "≥60 min": srow["long_ball_pct_high"], "<30 min": srow["long_ball_pct_low"], "Δ": srow["delta_long_ball_pct"]},
            {"Métrica de estilo": "Tiros dentro del área", "≥60 min": srow["shots_in_box_high"], "<30 min": srow["shots_in_box_low"], "Δ": srow["delta_shots_in_box"]},
            {"Métrica de estilo": "xPts medio / partido", "≥60 min": srow["xpts_avg_high"], "<30 min": srow["xpts_avg_low"], "Δ": srow["delta_xpts_avg"]},
        ]
    )
    st.dataframe(style_tbl, use_container_width=True, hide_index=True)

    # Deep match-by-match drill-down for the selected player
    pm_df = query_df(
        "SELECT * FROM v_huesca_player_match_on_off WHERE player_name = ? ORDER BY round_number",
        [sel_p],
    )
    n_pm = len(pm_df)
    r_max_pm = int(pm_df["round_number"].max()) if not pm_df.empty else 16
    st.markdown(f"**📋 Desglose partido a partido de {sel_p} (J1–J{r_max_pm}: Casa/Fuera, dureza y estilo del rival)**")
    all_pm_lbl = f"Todos ({n_pm})"
    pm_filter = st.radio(
        "Filtrar partidos del jugador:",
        [all_pm_lbl, "Donde jugó", "Donde NO jugó", "Solo Casa", "Solo Fuera", "Rivales Top-6"],
        horizontal=True,
        key="pm_oo_filter",
    )
    if pm_filter == "Donde jugó":
        pm_df = pm_df[pm_df["played"]]
    elif pm_filter == "Donde NO jugó":
        pm_df = pm_df[~pm_df["played"]]
    elif pm_filter == "Solo Casa":
        pm_df = pm_df[pm_df["is_home"]]
    elif pm_filter == "Solo Fuera":
        pm_df = pm_df[~pm_df["is_home"]]
    elif pm_filter == "Rivales Top-6":
        pm_df = pm_df[pm_df["opp_rank_xpts"] <= 6]

    if not pm_df.empty:
        _render_on_off_match_explorer(pm_df, sel_p, is_duo=False, key_prefix="player_oo")

    st.divider()
    st.subheader("2. Sinergias de Parejas (Centrales y Doble Pivote, ≥180 min juntos)")
    duo_df = query_df(
        "SELECT * FROM v_huesca_duo_impact WHERE filter_mode = ? ORDER BY duo_group, npxgd_p90 DESC",
        [filter_mode],
    )
    if not duo_df.empty:
        c_d1, c_d2 = st.columns([1.25, 1.0])
        with c_d1:
            duo_disp = duo_df[
                [
                    "duo_group", "duo_label", "matches_together", "min_together",
                    "npxg_p90", "npxga_p90", "npxgd_p90", "momentum_avg", "home_pct", "avg_opp_npxgd",
                ]
            ]
            st.dataframe(
                duo_disp,
                use_container_width=True,
                hide_index=True,
                column_config=auto_column_config(duo_disp),
            )
        with c_d2:
            fig_duo = px.bar(
                duo_df,
                x="npxgd_p90",
                y="duo_label",
                color="duo_group",
                orientation="h",
                text="npxgd_p90",
                color_discrete_map={"Pareja Centrales (CB)": HUESCA_BLUE_BRIGHT, "Doble Pivote (DM/CM)": "#F5B700"},
                labels={"npxgd_p90": "NPxGD / 90 juntos", "duo_label": ""},
            )
            fig_duo.add_vline(x=0, line_color="#9FB0CC", line_width=1.0)
            fig_duo.update_layout(
                paper_bgcolor=BG_PANEL,
                plot_bgcolor="#0F1A2B",
                font_color="#F3F6FC",
                height=340,
                margin=dict(l=10, r=20, t=20, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            st.plotly_chart(fig_duo, use_container_width=True)

        # Deep match-by-match drill-down for the selected CB / DM_CM pair
        sel_duo = st.selectbox("Inspeccionar partido a partido de una pareja:", duo_df["duo_label"].tolist(), key="sel_duo_drill")
        dm_df = query_df(
            "SELECT * FROM v_huesca_duo_match_on_off WHERE duo_label = ? ORDER BY round_number",
            [sel_duo],
        )
        all_dm_lbl = f"Todos ({len(dm_df)})"
        dm_filter = st.radio(
            "Filtrar partidos de la pareja:",
            [all_dm_lbl, "Jugaron JUNTOS", "Separados", "Solo Casa", "Solo Fuera", "Rivales Top-6"],
            horizontal=True,
            key="dm_oo_filter",
        )
        if dm_filter == "Jugaron JUNTOS":
            dm_df = dm_df[dm_df["played_together"]]
        elif dm_filter == "Separados":
            dm_df = dm_df[~dm_df["played_together"]]
        elif dm_filter == "Solo Casa":
            dm_df = dm_df[dm_df["is_home"]]
        elif dm_filter == "Solo Fuera":
            dm_df = dm_df[~dm_df["is_home"]]
        elif dm_filter == "Rivales Top-6":
            dm_df = dm_df[dm_df["opp_rank_xpts"] <= 6]

        if not dm_df.empty:
            _render_on_off_match_explorer(dm_df, sel_duo, is_duo=True, key_prefix="duo_oo")

    st.divider()
    st.subheader("3. Diagnóstico Táctico: Game State, Tramos de 15' y Situaciones de Tiro")

    gs_df = query_df("SELECT * FROM v_huesca_game_state")
    tb_df = query_df("SELECT * FROM v_huesca_time_bands")
    sit_df = query_df("SELECT * FROM v_huesca_shot_situations")

    col_gs, col_tb = st.columns(2)
    with col_gs:
        st.markdown("**Rendimiento por Estado del Marcador (Game State)**")
        fig_gs = go.Figure()
        fig_gs.add_bar(name="NPxG/90", x=gs_df["game_state"], y=gs_df["npxg_p90"], marker_color=HUESCA_BLUE_BRIGHT, text=gs_df["npxg_p90"], textposition="outside")
        fig_gs.add_bar(name="NPxGA/90", x=gs_df["game_state"], y=gs_df["npxga_p90"], marker_color=HUESCA_GARNET_BRIGHT, text=gs_df["npxga_p90"], textposition="outside")
        fig_gs.update_layout(
            barmode="group",
            paper_bgcolor=BG_PANEL,
            plot_bgcolor="#0F1A2B",
            font_color="#F3F6FC",
            height=330,
            margin=dict(l=20, r=20, t=25, b=25),
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig_gs, use_container_width=True)
        gs_disp = gs_df[["game_state", "minutes", "pct_time", "npxg_p90", "npxga_p90", "npxgd_p90", "goals_for", "goals_against"]]
        st.dataframe(gs_disp, use_container_width=True, hide_index=True, column_config=auto_column_config(gs_disp))

    with col_tb:
        st.markdown("**Saldo NPxG vs. NPxGA por Franjas de 15 Minutos**")
        fig_tb = go.Figure()
        fig_tb.add_bar(name="NPxG", x=tb_df["time_band"], y=tb_df["npxg"], marker_color=HUESCA_BLUE_BRIGHT)
        fig_tb.add_bar(name="NPxGA", x=tb_df["time_band"], y=tb_df["npxga"], marker_color=HUESCA_GARNET_BRIGHT)
        fig_tb.update_layout(
            barmode="group",
            paper_bgcolor=BG_PANEL,
            plot_bgcolor="#0F1A2B",
            font_color="#F3F6FC",
            height=330,
            margin=dict(l=20, r=20, t=25, b=25),
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig_tb, use_container_width=True)
        tb_disp = tb_df[["time_band", "npxg", "npxga", "npxgd", "shots_for", "shots_against", "goals_for", "goals_against"]]
        st.dataframe(tb_disp, use_container_width=True, hide_index=True, column_config=auto_column_config(tb_disp))

    st.markdown("**Desglose por Situación de Tiro: Casa (El Alcoraz) vs. Fuera**")
    sit_ha = sit_df[sit_df["venue"].isin(["HOME", "AWAY"])].copy()
    fig_sit = px.bar(
        sit_ha,
        x="situation_group",
        y="xg_diff",
        color="venue",
        barmode="group",
        text="xg_diff",
        color_discrete_map={"HOME": HUESCA_BLUE_BRIGHT, "AWAY": HUESCA_GARNET_BRIGHT},
        labels={"situation_group": "Situación de tiro", "xg_diff": "Saldo xG (Favor − Contra)", "venue": "Localía"},
    )
    fig_sit.add_hline(y=0, line_color="#9FB0CC", line_width=1.0)
    fig_sit.update_layout(
        paper_bgcolor=BG_PANEL,
        plot_bgcolor="#0F1A2B",
        font_color="#F3F6FC",
        height=340,
        margin=dict(l=20, r=20, t=25, b=25),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig_sit, use_container_width=True)
    st.dataframe(sit_df, use_container_width=True, hide_index=True, column_config=auto_column_config(sit_df))


def render_tab_prematch_report() -> None:
    """Tab 6: Pre-Match Opponent Scouting Report (Huesca vs any of the other 19 Grupo 2 teams)."""
    render_tab_intro(
        "<b>Qué muestra esta pestaña:</b> dossier automático pre-partido frente a cualquiera de los otros 19 equipos del Grupo 2. "
        "Detecta <b>Alertas Rojas</b> (donde el rival es Top-6 atacando y el Huesca Bottom-7 defendiendo) y <b>Oportunidades Verdes</b> (cruce inverso), "
        "además de mostrar los mapas de tiros del rival y los <code>PyPizza</code> de sus 3 jugadores más peligrosos."
    )
    rivals_df = query_df(
        """
        SELECT team_id, team_name, rank_pts, rank_xpts
        FROM v_team_season_summary
        WHERE split = 'ALL' AND team_id != ?
        ORDER BY rank_xpts
        """,
        [HUESCA_TEAM_ID],
    )

    c1, c2, c3 = st.columns([1.4, 1.3, 1.5])
    rival_names = rivals_df["team_name"].tolist()
    sel_rival_name = c1.selectbox("Rival del Grupo 2:", rival_names, index=0)
    rival_id = int(rivals_df[rivals_df["team_name"] == sel_rival_name].iloc[0]["team_id"])

    venue_opt = c2.radio(
        "Sede del encuentro:",
        ["HUESCA_HOME", "HUESCA_AWAY"],
        format_func=lambda x: "SD Huesca en El Alcoraz" if x == "HUESCA_HOME" else "SD Huesca fuera de casa",
        horizontal=True,
        help="Define si el partido se juega en El Alcoraz o a domicilio para calcular los splits exactos de sede.",
    )
    sample_opt = c3.radio(
        "Muestra comparativa:",
        ["ALL", "VENUE_SPLIT"],
        format_func=lambda x: (
            "Temporada completa (ALL)"
            if x == "ALL"
            else ("Split exacto: Huesca Casa vs. Rival Fuera" if venue_opt == "HUESCA_HOME" else "Split exacto: Huesca Fuera vs. Rival Casa")
        ),
        horizontal=True,
        help="ALL compara el rendimiento global (16 PJ); Split exacto enfrenta el rendimiento del Huesca en esa sede contra el del rival en la sede contraria (8 PJ).",
    )

    h_split = "ALL" if sample_opt == "ALL" else ("HOME" if venue_opt == "HUESCA_HOME" else "AWAY")
    r_split = "ALL" if sample_opt == "ALL" else ("AWAY" if venue_opt == "HUESCA_HOME" else "HOME")

    # --- BLOQUE A: KPI Face-Off + H2H + Automatic Tactical Alerts ---
    st.subheader(f"A. Cara a Cara: SD Huesca ({h_split}) vs. {sel_rival_name} ({r_split})")

    sum_df = query_df(
        """
        SELECT * FROM v_team_season_summary
        WHERE (team_id = ? AND split = ?) OR (team_id = ? AND split = ?)
        """,
        [HUESCA_TEAM_ID, h_split, rival_id, r_split],
    )
    h_row = sum_df[sum_df["team_id"] == HUESCA_TEAM_ID].iloc[0]
    r_row = sum_df[sum_df["team_id"] == rival_id].iloc[0]

    def _last5_form(tid: int) -> str:
        l5 = query_df(
            """
            SELECT result, pts FROM v_team_match_wide
            WHERE team_id = ?
            ORDER BY match_date DESC, round_number DESC
            LIMIT 5
            """,
            [tid],
        )
        if l5.empty:
            return "—"
        seq = "-".join(l5["result"].tolist()[::-1])
        return f"{seq} ({int(l5['pts'].sum())} pts)"

    faceoff_tbl = pd.DataFrame(
        [
            {"Métrica": "Puntos (Rank G2)", "SD Huesca": f"{int(h_row['pts'])} ({int(h_row['rank_pts'])}º)", sel_rival_name: f"{int(r_row['pts'])} ({int(r_row['rank_pts'])}º)"},
            {"Métrica": "xPts (Rank G2)", "SD Huesca": f"{h_row['xpts']:.2f} ({int(h_row['rank_xpts'])}º)", sel_rival_name: f"{r_row['xpts']:.2f} ({int(r_row['rank_xpts'])}º)"},
            {"Métrica": "NPxG / partido", "SD Huesca": f"{h_row['npxg_pm']:.2f}", sel_rival_name: f"{r_row['npxg_pm']:.2f}"},
            {"Métrica": "NPxGA / partido", "SD Huesca": f"{h_row['npxga_pm']:.2f}", sel_rival_name: f"{r_row['npxga_pm']:.2f}"},
            {"Métrica": "NPxGD total (Rank)", "SD Huesca": f"{h_row['npxgd']:+.2f} ({int(h_row['rank_npxgd'])}º)", sel_rival_name: f"{r_row['npxgd']:+.2f} ({int(r_row['rank_npxgd'])}º)"},
            {"Métrica": "Field Tilt % (Rank)", "SD Huesca": f"{h_row['field_tilt_pct']:.1f}% ({int(h_row['rank_field_tilt'])}º)", sel_rival_name: f"{r_row['field_tilt_pct']:.1f}% ({int(r_row['rank_field_tilt'])}º)"},
            {"Métrica": "PPDA Proxy (Rank)", "SD Huesca": f"{h_row['ppda_proxy']:.2f} ({int(h_row['rank_ppda'])}º)", sel_rival_name: f"{r_row['ppda_proxy']:.2f} ({int(r_row['rank_ppda'])}º)"},
            {"Métrica": "Racha últimos 5J (global)", "SD Huesca": _last5_form(HUESCA_TEAM_ID), sel_rival_name: _last5_form(rival_id)},
        ]
    )

    col_f1, col_f2 = st.columns([1.15, 1.15])
    with col_f1:
        st.dataframe(faceoff_tbl, use_container_width=True, hide_index=True)

        # H2H Precedent card if already played this season
        h2h = query_df(
            """
            SELECT round_number, match_date, is_home, gf, ga, xg, xga, xpts, possession, field_tilt_pct
            FROM v_team_match_wide
            WHERE team_id = ? AND opp_team_id = ?
            ORDER BY round_number DESC
            """,
            [HUESCA_TEAM_ID, rival_id],
        )
        if not h2h.empty:
            for m in h2h.itertuples(index=False):
                score_str = f"Huesca {int(m.gf)}-{int(m.ga)} {sel_rival_name}" if m.is_home else f"{sel_rival_name} {int(m.ga)}-{int(m.gf)} Huesca"
                st.info(
                    f"📅 **Precedente H2H (J{int(m.round_number)}, {m.match_date}):** **{score_str}** | "
                    f"xG Huesca `{m.xg:.2f}` vs. Rival `{m.xga:.2f}` | xPts Huesca `{m.xpts:.2f}` | Field Tilt `{m.field_tilt_pct:.1f}%`"
                )
        else:
            st.caption("Sin precedente directo esta temporada todavía.")

    # Load situations & time bands for Alerts + Block B
    sit_df = query_df(
        """
        SELECT * FROM v_league_shot_situations
        WHERE (team_id = ? AND split = ?) OR (team_id = ? AND split = ?)
        ORDER BY sort_order
        """,
        [HUESCA_TEAM_ID, h_split, rival_id, r_split],
    )
    tb_df = query_df(
        """
        SELECT * FROM v_league_time_bands
        WHERE team_id IN (?, ?)
        ORDER BY sort_order
        """,
        [HUESCA_TEAM_ID, rival_id],
    )

    # Automatic Tactical Alerts (Red = Rival Top-6 attack vs Huesca Bottom-7 defense; Green = inverse)
    red_alerts: list[str] = []
    green_alerts: list[str] = []

    for skey in ("open_play", "set_piece", "fast_break"):
        hs = sit_df[(sit_df["team_id"] == HUESCA_TEAM_ID) & (sit_df["situation_key"] == skey)]
        rs = sit_df[(sit_df["team_id"] == rival_id) & (sit_df["situation_key"] == skey)]
        if hs.empty or rs.empty:
            continue
        h_s, r_s = hs.iloc[0], rs.iloc[0]
        lbl = str(h_s["situation_label"])
        if int(r_s["rank_xg_for"]) <= 6 and int(h_s["rank_xg_against"]) >= 14:
            red_alerts.append(
                f"🔴 **Peligro en {lbl}:** {sel_rival_name} es **{int(r_s['rank_xg_for'])}º** atacando ({r_s['xg_for_pm']:.2f} xG/p) "
                f"y el Huesca es **{int(h_s['rank_xg_against'])}º** defendiendo ({h_s['xg_against_pm']:.2f} xGA/p)."
            )
        if int(h_s["rank_xg_for"]) <= 6 and int(r_s["rank_xg_against"]) >= 14:
            green_alerts.append(
                f"🟢 **Oportunidad en {lbl}:** el Huesca es **{int(h_s['rank_xg_for'])}º** atacando ({h_s['xg_for_pm']:.2f} xG/p) "
                f"y {sel_rival_name} es **{int(r_s['rank_xg_against'])}º** defendiendo ({r_s['xg_against_pm']:.2f} xGA/p)."
            )

    for band in ("0-15", "16-30", "31-45+", "46-60", "61-75", "76-90+"):
        hb = tb_df[(tb_df["team_id"] == HUESCA_TEAM_ID) & (tb_df["time_band"] == band)]
        rb = tb_df[(tb_df["team_id"] == rival_id) & (tb_df["time_band"] == band)]
        if hb.empty or rb.empty:
            continue
        h_b, r_b = hb.iloc[0], rb.iloc[0]
        if int(r_b["rank_npxg"]) <= 6 and int(h_b["rank_npxga"]) >= 14:
            red_alerts.append(
                f"🔴 **Tramo crítico {band}':** {sel_rival_name} es **{int(r_b['rank_npxg'])}º** en NPxG ({r_b['npxg']:.2f}) "
                f"y el Huesca es **{int(h_b['rank_npxga'])}º** en NPxGA ({h_b['npxga']:.2f})."
            )
        if int(h_b["rank_npxg"]) <= 6 and int(r_b["rank_npxga"]) >= 14:
            green_alerts.append(
                f"🟢 **Ventana de gol {band}':** el Huesca es **{int(h_b['rank_npxg'])}º** en NPxG ({h_b['npxg']:.2f}) "
                f"y {sel_rival_name} es **{int(r_b['rank_npxga'])}º** en NPxGA ({r_b['npxga']:.2f})."
            )

    with col_f2:
        st.markdown("**Alertas Tácticas Automáticas (Top-6 ataque vs. Bottom-7 defensa en G2)**")
        if red_alerts:
            for a in red_alerts:
                st.error(a)
        else:
            st.caption("Sin alertas rojas críticas de choque Top-6 vs. Bottom-7.")
        if green_alerts:
            for a in green_alerts:
                st.success(a)
        else:
            st.caption("Sin ventajas extremas Top-6 vs. Bottom-7 detectadas para este split.")

    # --- BLOQUE B: Choque por Situación de Tiro y Franjas de 15 min ---
    st.divider()
    st.subheader("B. Choque Táctico: Situaciones de Tiro y Franjas de 15 Minutos")
    cb1, cb2 = st.columns(2)

    with cb1:
        sit_plot = sit_df[sit_df["situation_key"] != "penalty"].copy()
        fig_s = go.Figure()
        h_sit = sit_plot[sit_plot["team_id"] == HUESCA_TEAM_ID]
        r_sit = sit_plot[sit_plot["team_id"] == rival_id]
        fig_s.add_bar(name="Huesca xG/p (Favor)", x=h_sit["situation_label"], y=h_sit["xg_for_pm"], marker_color=HUESCA_BLUE_BRIGHT)
        fig_s.add_bar(name=f"{sel_rival_name} xGA/p (Concede)", x=r_sit["situation_label"], y=r_sit["xg_against_pm"], marker_color="#38BDF8", opacity=0.65)
        fig_s.add_bar(name=f"{sel_rival_name} xG/p (Favor)", x=r_sit["situation_label"], y=r_sit["xg_for_pm"], marker_color=HUESCA_GARNET_BRIGHT)
        fig_s.add_bar(name="Huesca xGA/p (Concede)", x=h_sit["situation_label"], y=h_sit["xg_against_pm"], marker_color="#F5B700", opacity=0.65)
        fig_s.update_layout(
            title="Cruce Ataque vs. Defensa por Situación (xG / partido)",
            barmode="group",
            paper_bgcolor=BG_PANEL,
            plot_bgcolor="#0F1A2B",
            font_color="#F3F6FC",
            height=360,
            margin=dict(l=20, r=20, t=40, b=25),
            legend=dict(orientation="h", yanchor="bottom", y=-0.30),
        )
        st.plotly_chart(fig_s, use_container_width=True)

    with cb2:
        h_tb = tb_df[tb_df["team_id"] == HUESCA_TEAM_ID]
        r_tb = tb_df[tb_df["team_id"] == rival_id]
        fig_t = go.Figure()
        fig_t.add_bar(name="Huesca NPxGD", x=h_tb["time_band"], y=h_tb["npxgd"], marker_color=HUESCA_BLUE_BRIGHT)
        fig_t.add_bar(name=f"{sel_rival_name} NPxGD", x=r_tb["time_band"], y=r_tb["npxgd"], marker_color=HUESCA_GARNET_BRIGHT)
        fig_t.add_hline(y=0, line_color="#9FB0CC", line_width=1.0)
        fig_t.update_layout(
            title="Saldo NPxGD por Franjas de 15 Minutos (Temporada)",
            barmode="group",
            paper_bgcolor=BG_PANEL,
            plot_bgcolor="#0F1A2B",
            font_color="#F3F6FC",
            height=360,
            margin=dict(l=20, r=20, t=40, b=25),
            legend=dict(orientation="h", yanchor="bottom", y=-0.25),
        )
        st.plotly_chart(fig_t, use_container_width=True)

    # --- BLOQUE C: Mapas de Tiros del Rival ---
    st.divider()
    st.subheader(f"C. Mapas de Tiros del Rival — {sel_rival_name} (J1–J16)")
    cc1, cc2 = st.columns(2)
    with cc1:
        st.image(render_cached_png("team_shotmap", team_id=rival_id, mode="for"), use_container_width=True)
    with cc2:
        st.image(render_cached_png("team_shotmap", team_id=rival_id, mode="against"), use_container_width=True)
    render_chart_guide("shotmap")

    # --- BLOQUE D: Los 3 Jugadores Más Peligrosos del Rival ---
    st.divider()
    st.subheader(f"D. Los 3 Jugadores Más Peligrosos de {sel_rival_name}")
    r_players = query_df(
        """
        SELECT p.player_id, p.player_name, p.team_name, r.tactical_role,
               p.matches_played, p.minutes_played, p.is_qualified_sample, p.avg_rating,
               ROUND(p.npxg_p90, 2) AS npxg90, ROUND(p.xa_p90, 2) AS xa90,
               ROUND(p.npxg_xa_p90, 2) AS npxg_xa90, ROUND(p.shots_p90, 2) AS shots90,
               ROUND(p.key_pass_p90, 2) AS kp90, ROUND(p.total_progression_p90, 1) AS prog90,
               ROUND(p.prog_carries_p90, 2) AS pcar90
        FROM v_player_season_p90 p
        JOIN player_tactical_roles r ON r.player_id = p.player_id
        WHERE p.team_id = ? AND p.position != 'G' AND p.minutes_played >= 270
        """,
        [rival_id],
    )

    pool = r_players[r_players["is_qualified_sample"]].copy()
    if len(pool) < 3:
        pool = r_players.copy()

    top2 = pool.sort_values(["npxg_xa90", "minutes_played"], ascending=[False, False]).head(2).copy()
    top2["tag"] = "Amenaza Gol/Asist (NPxG+xA/90)"
    rem = pool[~pool["player_id"].isin(top2["player_id"])]
    engine = rem.sort_values(["prog90", "xa90"], ascending=[False, False]).head(1).copy()
    engine["tag"] = "Motor de Progresión"
    danger_df = pd.concat([top2, engine], ignore_index=True)

    danger_disp = danger_df[
        ["tag", "player_name", "tactical_role", "matches_played", "minutes_played", "avg_rating", "npxg90", "xa90", "npxg_xa90", "kp90", "prog90"]
    ]
    st.dataframe(
        danger_disp,
        use_container_width=True,
        hide_index=True,
        column_config=auto_column_config(danger_disp),
    )

    p_cols = st.columns(3)
    for idx, prow in danger_df.iterrows():
        with p_cols[idx]:
            st.caption(f"**{prow['tag']}** — {prow['player_name']} ({prow['tactical_role']})")
            if bool(prow["is_qualified_sample"]):
                st.image(
                    render_cached_png("pizza", player_name=prow["player_name"], team_name=prow["team_name"]),
                    use_container_width=True,
                )
                render_pizza_legend(str(prow["tactical_role"]))
            else:
                st.info(f"Muestra <432 min ({int(prow['minutes_played'])} min); sin percentil cualificado.")


def main() -> None:
    # Clean, structured sidebar navigation (4 logical sections, 1 active page at a time)
    with st.sidebar:
        st.markdown(
            """
            <div style="background:linear-gradient(135deg,#004D98,#A50044);padding:12px 14px;border-radius:10px;margin-bottom:14px;">
                <div style="font-size:1.1rem;font-weight:800;color:#FFF;">⚽ SD HUESCA</div>
                <div style="font-size:0.78rem;color:#E2E8F0;">Scouting & Análisis · 1ª RFEF G2</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        area = st.radio(
            "Bloque de análisis:",
            [
                "📖 Inicio (Resumen Fácil)",
                "🏟️ Equipo y Modelos de Juego",
                "👤 Jugadores y Scouting",
                "🔬 Profundidad y Partidos",
            ],
        )
        st.divider()
        if area == "📖 Inicio (Resumen Fácil)":
            page = "Resumen Fácil"
            st.caption("Estadísticas clásicas para todos los públicos, traductor Simple → Avanzado y radiografía xGOT.")
        elif area == "🏟️ Equipo y Modelos de Juego":
            page = st.radio(
                "Vista de equipo:",
                [
                    "📊 Rendimiento y Clasificación",
                    "🧠 Estilos de Juego (ADN Grupo 2)",
                    "🔄 Comparador por Etapas (Entrenador)",
                ],
            )
        elif area == "👤 Jugadores y Scouting":
            page = st.radio(
                "Vista de jugadores:",
                [
                    "👤 Perfil Individual (Pizza + Heatmap)",
                    "🗺️ 7 Mapas de Liga por Rol (Scatters)",
                    "🎯 Scouting & Comparador Cara a Cara",
                ],
            )
        else:
            page = st.radio(
                "Vista avanzada:",
                [
                    "🔬 Impacto ON vs. OFF (Jugadores y Parejas)",
                    "📊 Centro de Partido (J1–J16)",
                    "🎯 Informe Pre-Partido (Rival)",
                ],
            )
        st.divider()
        st.caption("Datos: Opta / SofaScore · 160 partidos (J1–J16)")

    st.markdown(
        f"""
        <div class="huesca-banner">
            <h1>⚽ SD Huesca — {page}</h1>
            <p>Primera Federación Grupo 2 (26/27) &nbsp;|&nbsp; DuckDB + Opta/SofaScore + mplsoccer + Plotly &nbsp;|&nbsp; 160 partidos (J1–J16)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if page == "Resumen Fácil":
        render_simple_overview_tab(query_df)
    elif page == "📊 Rendimiento y Clasificación":
        _render_team_overview_main()
    elif page == "🧠 Estilos de Juego (ADN Grupo 2)":
        render_team_styles_tab(query_df)
    elif page == "🔄 Comparador por Etapas (Entrenador)":
        render_era_comparator_tab(query_df)
    elif page == "👤 Perfil Individual (Pizza + Heatmap)":
        _render_player_individual_profile()
    elif page == "🗺️ 7 Mapas de Liga por Rol (Scatters)":
        render_scatter_gallery(query_df)
    elif page == "🎯 Scouting & Comparador Cara a Cara":
        render_tab_scouting()
    elif page == "🔬 Impacto ON vs. OFF (Jugadores y Parejas)":
        render_tab_deep_analysis()
    elif page == "📊 Centro de Partido (J1–J16)":
        render_tab_match_center()
    elif page == "🎯 Informe Pre-Partido (Rival)":
        render_tab_prematch_report()


if __name__ == "__main__":
    main()
