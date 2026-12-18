"""Interactive 7-Map League-Wide Role Scatter Gallery (Plotly) for Streamlit."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import HUESCA_TEAM_ID

PLOT_BG = "#0E1117"
PANEL_BG = "#141B29"
HUESCA_COLOR = "#A50044"
RIVAL_COLOR = "#F5B700"
NEUTRAL_COLOR = "rgba(148, 163, 184, 0.45)"

MAP_DEFINITIONS: dict[str, dict[str, Any]] = {
    "1. 🎯 Definición y Selección de Tiro": {
        "default_role": "ST",
        "lock_role": None,
        "intro": "Evalúa cuánto remata un jugador, qué calidad tienen sus ocasiones y si convierte por encima o por debajo de lo esperado (sin penaltis).",
    },
    "2. ⚡ Desequilibrio 1v1 y Conducción": {
        "default_role": "AM_W",
        "lock_role": None,
        "intro": "Mide la capacidad de romper líneas mediante regates completados y conducciones progresivas con balón.",
    },
    "3. 🔥 Proxy de Work Rate (Actividad sin/con balón)": {
        "default_role": "AM_W",
        "lock_role": None,
        "intro": "Combina volumen defensivo ajustado por posesión (entradas + intercepciones + recuperaciones PAdj) con implicación ofensiva/toques y duelos.",
    },
    "4. 🎨 Creación y Último Pase": {
        "default_role": "AM_W",
        "lock_role": None,
        "intro": "Identifica a los generadores de ocasiones: volumen de pases clave frente a calidad esperada de pase (xA/90) y grandes ocasiones creadas.",
    },
    "5. 🧭 Construcción y Riesgo en Pase": {
        "default_role": "DM_CM",
        "lock_role": None,
        "intro": "Distingue entre organizadores seguros, progresadores agresivos en campo rival y lanzadores en largo.",
    },
    "6. 🧱 Dominio Aéreo": {
        "default_role": "CB",
        "lock_role": None,
        "intro": "Cruza volumen de duelos aéreos ganados/90 con porcentaje de éxito aéreo (filtrando ≥1,0 duelo aéreo disputado/90).",
    },
    "7. 🧤 Porteros: Bajo Palos vs. Pies": {
        "default_role": "GK",
        "lock_role": "GK",
        "intro": "Enfrenta el rendimiento puro bajo palos (Goles Evitados/90) contra la fiabilidad con los pies (% pase o balones largos precisos/90).",
    },
}

ROLE_OPTIONS = ["ST", "AM_W", "DM_CM", "FB", "CB", "GK", "Todos los de campo"]


def _normalize_sizes(series: pd.Series, min_px: float = 11.0, max_px: float = 34.0) -> np.ndarray:
    vals = pd.to_numeric(series, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    vals = np.maximum(vals, 0.0)
    v_min, v_max = float(np.min(vals)), float(np.max(vals))
    if v_max - v_min < 1e-9:
        return np.full_like(vals, (min_px + max_px) / 2.0)
    return min_px + ((vals - v_min) / (v_max - v_min)) * (max_px - min_px)


def _select_outlier_ids(df: pd.DataFrame, x_col: str, y_col: str, n_outliers: int = 4) -> set[int]:
    """Select top 3-4 extreme non-Huesca outliers (top X, top Y, top X+Y z-score) for clean labeling."""
    rest = df[df["team_id"] != HUESCA_TEAM_ID].copy()
    if rest.empty:
        return set()
    x = pd.to_numeric(rest[x_col], errors="coerce").fillna(0.0)
    y = pd.to_numeric(rest[y_col], errors="coerce").fillna(0.0)
    zx = (x - x.mean()) / (x.std() if x.std() > 1e-9 else 1.0)
    zy = (y - y.mean()) / (y.std() if y.std() > 1e-9 else 1.0)
    rest["_score"] = np.sqrt(np.maximum(zx, 0) ** 2 + np.maximum(zy, 0) ** 2) + 0.35 * (zx + zy)

    picked: list[int] = []
    for idx in [x.idxmax(), y.idxmax()]:
        pid = int(rest.loc[idx, "player_id"])
        if pid not in picked:
            picked.append(pid)
    for pid in rest.sort_values("_score", ascending=False)["player_id"].astype(int).tolist():
        if pid not in picked:
            picked.append(pid)
        if len(picked) >= n_outliers:
            break
    return set(picked)


def _build_scatter_figure(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    x_label: str,
    y_label: str,
    size_col: str | None = None,
    size_label: str = "",
    color_col: str | None = None,
    color_label: str = "",
    diverging_color: bool = False,
    quadrant_labels: tuple[str, str, str, str] | None = None,
    add_diagonal_yx: bool = False,
    highlight_team_id: int | None = None,
    hover_extra_cols: list[tuple[str, str, str]] | None = None,
    title: str = "",
) -> go.Figure:
    """Build a polished dark-theme Plotly scatter highlighting SD Huesca + optional rival + role medians."""
    plot_df = df.dropna(subset=[x_col, y_col]).copy()
    fig = go.Figure()

    if plot_df.empty:
        fig.update_layout(
            paper_bgcolor=PLOT_BG,
            plot_bgcolor=PANEL_BG,
            font_color="#F3F6FC",
            title="Sin datos suficientes para los filtros actuales.",
            height=460,
        )
        return fig

    plot_df["_size"] = _normalize_sizes(plot_df[size_col]) if size_col else 15.0
    x_med = float(plot_df[x_col].median())
    y_med = float(plot_df[y_col].median())

    outlier_ids = _select_outlier_ids(plot_df, x_col, y_col, n_outliers=4)

    def _build_hover_text(sub: pd.DataFrame) -> list[str]:
        texts: list[str] = []
        for r in sub.itertuples(index=False):
            lines = [
                f"<b>{r.player_name}</b> ({r.team_name})",
                f"Rol: {r.tactical_role} | {int(r.minutes_played)} min | Rating: {r.avg_rating:.2f}" if pd.notna(r.avg_rating) else f"Rol: {r.tactical_role} | {int(r.minutes_played)} min",
                f"{x_label}: <b>{getattr(r, x_col):.2f}</b>",
                f"{y_label}: <b>{getattr(r, y_col):.2f}</b>",
            ]
            if size_col and size_col not in (x_col, y_col):
                v = getattr(r, size_col)
                lines.append(f"{size_label}: <b>{v:.2f}</b>" if pd.notna(v) else f"{size_label}: —")
            if color_col and color_col not in (x_col, y_col, size_col):
                v = getattr(r, color_col)
                lines.append(f"{color_label}: <b>{v:+.2f}</b>" if (diverging_color and pd.notna(v)) else (f"{color_label}: <b>{v:.2f}</b>" if pd.notna(v) else f"{color_label}: —"))
            if hover_extra_cols:
                for col_k, lbl_k, fmt_k in hover_extra_cols:
                    if col_k in sub.columns:
                        v = getattr(r, col_k)
                        lines.append(f"{lbl_k}: <b>{format(v, fmt_k)}</b>" if pd.notna(v) else f"{lbl_k}: —")
            texts.append("<br>".join(lines))
        return texts

    # Split into Rest of Grupo 2, Optional Rival, and SD Huesca
    is_huesca = plot_df["team_id"] == HUESCA_TEAM_ID
    is_rival = (plot_df["team_id"] == highlight_team_id) if highlight_team_id else pd.Series(False, index=plot_df.index)
    rest_df = plot_df[~is_huesca & ~is_rival]
    rival_df = plot_df[is_rival]
    huesca_df = plot_df[is_huesca]

    # 1. Rest of Grupo 2 (continuous color scale if color_col provided, else neutral slate)
    if not rest_df.empty:
        rest_labels = [
            r.player_name if int(r.player_id) in outlier_ids else ""
            for r in rest_df.itertuples(index=False)
        ]
        if color_col and color_col in rest_df.columns:
            c_vals = pd.to_numeric(rest_df[color_col], errors="coerce").fillna(0.0)
            c_scale = "RdYlGn" if diverging_color else "Blues"
            marker_dict: dict[str, Any] = dict(
                size=rest_df["_size"],
                color=c_vals,
                colorscale=c_scale,
                opacity=0.68,
                line=dict(color="rgba(255,255,255,0.25)", width=0.8),
                colorbar=dict(
                    title=dict(text=color_label, font=dict(size=10, color="#9FB0CC")),
                    tickfont=dict(size=9, color="#9FB0CC"),
                    thickness=12,
                    len=0.65,
                ),
            )
            if diverging_color:
                cmax = max(0.5, float(np.max(np.abs(plot_df[color_col].fillna(0.0)))))
                marker_dict["cmin"] = -cmax
                marker_dict["cmax"] = cmax
        else:
            marker_dict = dict(
                size=rest_df["_size"],
                color=NEUTRAL_COLOR,
                line=dict(color="rgba(255,255,255,0.2)", width=0.8),
            )

        fig.add_trace(
            go.Scatter(
                x=rest_df[x_col],
                y=rest_df[y_col],
                mode="markers+text",
                name="Grupo 2 (resto)",
                text=rest_labels,
                textposition="top center",
                textfont=dict(size=9.5, color="#9FB0CC"),
                marker=marker_dict,
                hovertext=_build_hover_text(rest_df),
                hoverinfo="text",
            )
        )

    # 2. Optional highlighted second team (Gold)
    if not rival_df.empty:
        rival_name = str(rival_df.iloc[0]["team_name"])
        fig.add_trace(
            go.Scatter(
                x=rival_df[x_col],
                y=rival_df[y_col],
                mode="markers+text",
                name=f"Resaltado: {rival_name}",
                text=rival_df["player_name"],
                textposition="top center",
                textfont=dict(size=10.5, color=RIVAL_COLOR),
                marker=dict(
                    size=rival_df["_size"] + 2,
                    color=RIVAL_COLOR,
                    opacity=0.95,
                    line=dict(color="#0E1117", width=1.4),
                ),
                hovertext=_build_hover_text(rival_df),
                hoverinfo="text",
            )
        )

    # 3. SD Huesca players (Garnet #A50044 with crisp white border & always-visible name)
    if not huesca_df.empty:
        fig.add_trace(
            go.Scatter(
                x=huesca_df[x_col],
                y=huesca_df[y_col],
                mode="markers+text",
                name="SD Huesca",
                text=huesca_df["player_name"],
                textposition="top center",
                textfont=dict(size=11, color="#FFFFFF", family="Arial Black, DejaVu Sans"),
                marker=dict(
                    size=huesca_df["_size"] + 3,
                    color=HUESCA_COLOR,
                    opacity=1.0,
                    line=dict(color="#FFFFFF", width=2.0),
                ),
                hovertext=_build_hover_text(huesca_df),
                hoverinfo="text",
            )
        )

    # Dashed role median lines
    fig.add_vline(x=x_med, line_dash="dash", line_color="#64748B", line_width=1.2, opacity=0.8)
    fig.add_hline(y=y_med, line_dash="dash", line_color="#64748B", line_width=1.2, opacity=0.8)

    # Optional diagonal y = x reference line (e.g. NPxG/90 vs NPG/90)
    if add_diagonal_yx:
        lo = min(float(plot_df[x_col].min()), float(plot_df[y_col].min()))
        hi = max(float(plot_df[x_col].max()), float(plot_df[y_col].max())) * 1.05
        fig.add_trace(
            go.Scatter(
                x=[lo, hi],
                y=[lo, hi],
                mode="lines",
                name="y = x (conversión neutra)",
                line=dict(color="#F5B700", dash="dot", width=1.6),
                hoverinfo="skip",
            )
        )

    # Quadrant corner annotations (top-right, top-left, bottom-right, bottom-left)
    if quadrant_labels:
        q_tr, q_tl, q_br, q_bl = quadrant_labels
        annotations = [
            dict(x=0.99, y=0.99, xref="paper", yref="paper", text=q_tr, showarrow=False, xanchor="right", yanchor="top", font=dict(size=9.5, color="#2ECC71"), bgcolor="rgba(14,17,23,0.70)", borderpad=4),
            dict(x=0.01, y=0.99, xref="paper", yref="paper", text=q_tl, showarrow=False, xanchor="left", yanchor="top", font=dict(size=9.5, color="#38BDF8"), bgcolor="rgba(14,17,23,0.70)", borderpad=4),
            dict(x=0.99, y=0.01, xref="paper", yref="paper", text=q_br, showarrow=False, xanchor="right", yanchor="bottom", font=dict(size=9.5, color="#F5B700"), bgcolor="rgba(14,17,23,0.70)", borderpad=4),
            dict(x=0.01, y=0.01, xref="paper", yref="paper", text=q_bl, showarrow=False, xanchor="left", yanchor="bottom", font=dict(size=9.5, color="#94A3B8"), bgcolor="rgba(14,17,23,0.70)", borderpad=4),
        ]
    else:
        annotations = []

    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#F3F6FC"), x=0.01),
        xaxis=dict(title=x_label, gridcolor="#22304A", zerolinecolor="#3B4D6B"),
        yaxis=dict(title=y_label, gridcolor="#22304A", zerolinecolor="#3B4D6B"),
        paper_bgcolor=PLOT_BG,
        plot_bgcolor=PANEL_BG,
        font_color="#F3F6FC",
        height=570,
        margin=dict(l=45, r=30, t=55, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0, bgcolor="rgba(0,0,0,0)"),
        annotations=annotations,
    )
    return fig


def _render_interpretation_box(
    what_shows: str,
    axes_guide: list[str],
) -> None:
    """Render a clean collapsible interpretation card explaining High vs Low and quadrants."""
    with st.expander("ℹ️ Cómo interpretar este mapa (qué significa Alto / Bajo y los cuadrantes)", expanded=False):
        st.markdown(f"**Qué muestra:** {what_shows}")
        st.markdown("\n".join(f"- {line}" for line in axes_guide))


def render_scatter_gallery(query_df: Callable[[str, list | None], pd.DataFrame]) -> None:
    """Render the 7 Interactive League-Wide Role Scatter Maps inside Tab 2."""
    st.markdown(
        "Explora el rendimiento de todos los jugadores del **Grupo 2** en mapas interactivos con **medianas por rol** "
        "(líneas discontinuas que dividen 4 cuadrantes). La **SD Huesca** aparece siempre destacada en **azulgrana (#A50044)** "
        "y puedes resaltar un segundo equipo (por ejemplo, el próximo rival) en **dorado**."
    )

    df_all = query_df(
        """
        SELECT p.*, r.tactical_role
        FROM v_player_season_p90 p
        JOIN player_tactical_roles r ON r.player_id = p.player_id
        WHERE p.minutes_played > 0
        """,
        None,
    )
    teams_df = query_df("SELECT team_id, name FROM dim_teams_g2 WHERE team_id != ? ORDER BY name", [HUESCA_TEAM_ID])

    # Top controls
    c1, c2, c3, c4 = st.columns([1.85, 1.0, 0.95, 1.15])
    map_keys = list(MAP_DEFINITIONS.keys())
    sel_map = c1.selectbox(
        "Seleccionar Mapa de Liga:",
        map_keys,
        help="Cada mapa analiza un bloque táctico diferente y preselecciona automáticamente el rol más adecuado.",
    )
    meta = MAP_DEFINITIONS[sel_map]

    # Auto-sync default role when changing map
    if st.session_state.get("_last_scatter_map") != sel_map:
        st.session_state["_last_scatter_map"] = sel_map
        st.session_state["_scatter_role_sel"] = meta["default_role"]

    if meta["lock_role"] is not None:
        sel_role = meta["lock_role"]
        c2.selectbox("Rol táctico (fijo):", [sel_role], disabled=True)
    else:
        default_idx = ROLE_OPTIONS.index(st.session_state.get("_scatter_role_sel", meta["default_role"]))
        sel_role = c2.selectbox(
            "Rol táctico:",
            ROLE_OPTIONS,
            index=default_idx,
            help="Filtra el universo de comparación y las líneas de mediana al rol táctico seleccionado.",
        )
        st.session_state["_scatter_role_sel"] = sel_role

    min_mins = c3.slider(
        "Minutos mínimos:",
        min_value=180,
        max_value=1200,
        value=432,
        step=45,
        help="Umbral mínimo de minutos jugados (432 min = 30% de la liga en J16).",
    )

    rival_opts = ["Ninguno"] + teams_df["name"].tolist()
    sel_rival = c4.selectbox(
        "Resaltar 2º equipo (dorado):",
        rival_opts,
        help="Opcional: destaca en color dorado a todos los jugadores de un rival concreto.",
    )
    rival_id = int(teams_df[teams_df["name"] == sel_rival].iloc[0]["team_id"]) if sel_rival != "Ninguno" else None

    st.caption(f"📌 **{sel_map}:** {meta['intro']}")

    # Filter by minutes & role
    sub = df_all[df_all["minutes_played"] >= min_mins].copy()
    if sel_role == "Todos los de campo":
        sub = sub[sub["tactical_role"] != "GK"]
    else:
        sub = sub[sub["tactical_role"] == sel_role]

    if sub.empty:
        st.warning("No hay jugadores suficientes con los filtros actuales. Baja el umbral de minutos.")
        return

    # Dispatch to the selected map
    if sel_map.startswith("1."):
        view = st.radio(
            "Sub-vista:",
            [
                "Vista A — Selección y Eficacia",
                "Vista B — Conversión Real vs. Esperada (y = x)",
                "Vista C — Calidad de Golpeo: NPxGOT vs. NPxG (y = x)",
            ],
            horizontal=True,
        )
        if view.startswith("Vista A"):
            fig = _build_scatter_figure(
                sub,
                x_col="total_shots_p90",
                y_col="npxg_per_shot",
                x_label="Tiros totales / 90",
                y_label="NPxG / tiro (calidad media de ocasión)",
                size_col="npxg_p90",
                size_label="NPxG / 90",
                color_col="npg_minus_npxg",
                color_label="NPG − NPxG",
                diverging_color=True,
                quadrant_labels=(
                    "Alto volumen + Alta calidad (Élite)",
                    "Selectivo / Rematador de área",
                    "Alto volumen / Tiros lejanos",
                    "Bajo volumen y baja calidad",
                ),
                highlight_team_id=rival_id,
                hover_extra_cols=[("npg_p90", "Goles SP/90", ".2f"), ("big_chance_missed_p90", "G. Ocas. Falladas/90", ".2f")],
                title=f"Definición y Selección de Tiro ({sel_role} | ≥{min_mins}' | n={len(sub)})",
            )
            st.plotly_chart(fig, use_container_width=True)
            _render_interpretation_box(
                "Cruza cuánto remata el jugador (X) con lo claras que son sus ocasiones (Y). El color verde/rojo indica si marca más o menos goles sin penalti de los esperados.",
                [
                    "**Eje X alto (derecha):** remata con mucha frecuencia; **bajo (izquierda):** participa poco en finalización.",
                    "**Eje Y alto (arriba):** elige remates de alta probabilidad (área pequeña/centrados); **bajo (abajo):** abusa de tiros lejanos o forzados.",
                    "**Color verde (`NPG − NPxG > 0`):** definición clínica por encima de lo esperado; **rojo (`< 0`):** le falta acierto frente a sus ocasiones.",
                ],
            )
        elif view.startswith("Vista B"):
            fig = _build_scatter_figure(
                sub,
                x_col="npxg_p90",
                y_col="npg_p90",
                x_label="NPxG / 90 (goles esperados sin penalti)",
                y_label="NPG / 90 (goles reales sin penalti)",
                size_col="total_shots_p90",
                size_label="Tiros / 90",
                color_col="xgot_minus_npxg",
                color_label="xGOT − NPxG",
                diverging_color=True,
                add_diagonal_yx=True,
                quadrant_labels=(
                    "Alto NPxG + Alta conversión",
                    "Sobre-rendimiento goleador",
                    "Genera mucho, convierte poco",
                    "Baja amenaza goleadora",
                ),
                highlight_team_id=rival_id,
                hover_extra_cols=[("npg_minus_npxg", "NPG − NPxG", "+.2f"), ("npxg_per_shot", "NPxG/tiro", ".3f")],
                title=f"Conversión Real vs. Esperada ({sel_role} | ≥{min_mins}' | n={len(sub)})",
            )
            st.plotly_chart(fig, use_container_width=True)
            _render_interpretation_box(
                "Compara goles reales sin penalti (Y) frente a goles esperados sin penalti (X). La línea diagonal dorada `y = x` marca la conversión exacta esperada.",
                [
                    "**Por encima de `y = x`:** sobre-rendimiento goleador (marca más de lo esperado).",
                    "**Por debajo de `y = x`:** infra-rendimiento (falla más de lo esperado; posible oportunidad de regresión positiva si su NPxG es alto).",
                    "**Color (`xGOT − NPxG`):** positivo (verde) indica que sus remates van muy bien colocados a las esquinas; negativo (rojo) indica tiros centrados o fuera.",
                ],
            )
        else:
            fig = _build_scatter_figure(
                sub,
                x_col="npxg_p90",
                y_col="np_xgot_p90",
                x_label="NPxG / 90 (Calidad de la ocasión ANTES de rematar)",
                y_label="NPxGOT / 90 (Calidad del golpeo A PUERTA)",
                size_col="total_shots_p90",
                size_label="Tiros / 90",
                color_col="npg_minus_np_xgot",
                color_label="NPG − NPxGOT (vs. Porteros)",
                diverging_color=True,
                add_diagonal_yx=True,
                quadrant_labels=(
                    "Genera mucho + Golpeo élite (Encima y=x)",
                    "Mejora ocasiones con gran colocación",
                    "Genera mucho / Remate impreciso o fuera",
                    "Bajo volumen y baja amenaza a puerta",
                ),
                highlight_team_id=rival_id,
                hover_extra_cols=[("xgot_minus_npxg", "NPxGOT − NPxG (Colocación)", "+.2f"), ("np_goals", "Goles SP", ".0f")],
                title=f"Calidad de Golpeo: NPxGOT vs. NPxG ({sel_role} | ≥{min_mins}' | n={len(sub)})",
            )
            st.plotly_chart(fig, use_container_width=True)
            _render_interpretation_box(
                "Separa el desmarque (X: calidad de ocasión antes de tirar) de la ejecución técnica (Y: calidad del disparo a puerta). **Encima de la diagonal `y = x`** = añade valor al rematar (coloca a escuadras/raso); **debajo de `y = x`** = resta valor (tiros fuera o centrados).",
                [
                    "**Encima de `y = x` con color rojo (`NPG − NPxGOT < 0`):** el delantero está rematando bien a puerta pero los porteros rivales le están parando mucho (mala suerte → suele corregir al alza).",
                    "**Debajo de `y = x`:** pierde valor al ejecutar (tira mucho fuera o demasiado centrado).",
                ],
            )

    elif sel_map.startswith("2."):
        view = st.radio(
            "Sub-vista:",
            ["Vista A — 1v1 vs. Conducción Progresiva", "Vista B — Volumen vs. Eficiencia de Regate (≥1,0 regate/90)"],
            horizontal=True,
        )
        if view.startswith("Vista A"):
            fig = _build_scatter_figure(
                sub,
                x_col="won_contest_p90",
                y_col="progressive_ball_carries_p90",
                x_label="Regates completados / 90",
                y_label="Conducciones progresivas / 90",
                size_col="total_ball_carries_distance_p90",
                size_label="Dist. conducciones / 90",
                color_col="contest_win_pct",
                color_label="% Éxito regate",
                quadrant_labels=(
                    "Desequilibrio total (1v1 + Conducción)",
                    "Conductor vertical (sin tanto 1v1)",
                    "Regateador puro en corto",
                    "Perfil asociativo / sin conducción",
                ),
                highlight_team_id=rival_id,
                hover_extra_cols=[("was_fouled_p90", "Faltas recibidas/90", ".2f"), ("dribble_value_avg", "Valor regate", ".2f")],
                title=f"Desequilibrio 1v1 y Conducción ({sel_role} | ≥{min_mins}' | n={len(sub)})",
            )
            st.plotly_chart(fig, use_container_width=True)
            _render_interpretation_box(
                "Mide cómo supera rivales el jugador: regateando en 1v1 (X) o ganando metros en conducción (Y).",
                [
                    "**Cuadrante superior derecho:** jugadores diferenciales capaces de eliminar rivales y trasladar el balón hacia campo contrario.",
                    "**Tamaño:** distancia total conducida/90; **Color:** `%` de éxito en regates (más intenso = más fiable en 1v1).",
                ],
            )
        else:
            sub_dr = sub[sub["total_contest_p90"] >= 1.0].copy()
            fig = _build_scatter_figure(
                sub_dr,
                x_col="won_contest_p90",
                y_col="contest_win_pct",
                x_label="Regates completados / 90",
                y_label="% Éxito en regates",
                size_col="total_contest_p90",
                size_label="Regates intentados / 90",
                color_col="was_fouled_p90",
                color_label="Faltas recibidas / 90",
                quadrant_labels=(
                    "Alto volumen + Alta eficacia (Élite 1v1)",
                    "Regateador seguro / selectivo",
                    "Alto volumen / Alto riesgo",
                    "Bajo impacto en 1v1",
                ),
                highlight_team_id=rival_id,
                hover_extra_cols=[("progressive_ball_carries_p90", "Cond. prog./90", ".2f")],
                title=f"Volumen vs. Eficiencia de Regate ({sel_role} | ≥1,0 intentado/90 | n={len(sub_dr)})",
            )
            st.plotly_chart(fig, use_container_width=True)
            _render_interpretation_box(
                "Separa a los regateadores de alto volumen y eficacia (arriba derecha) de los que arriesgan mucho con menor acierto (abajo derecha). Filtra `≥1,0` regate intentado/90 para evitar falsos `100%`.",
                [
                    "**Eje X alto:** supera muchos rivales por partido; **Eje Y alto:** rara vez pierde el balón al intentar regatear.",
                    "**Color:** faltas recibidas/90 (cuánto castigan las defensas rivales su desequilibrio).",
                ],
            )

    elif sel_map.startswith("3."):
        y_opt = st.radio(
            "Eje Y (Implicación ofensiva):",
            ["touches_p90", "total_progression_p90"],
            format_func=lambda k: "Toques / 90" if k == "touches_p90" else "Progresión total / 90",
            horizontal=True,
        )
        y_lbl = "Toques / 90" if y_opt == "touches_p90" else "Progresión total / 90"
        fig = _build_scatter_figure(
            sub,
            x_col="def_actions_padj_p90",
            y_col=y_opt,
            x_label="Acciones defensivas PAdj / 90 (Entr. + Interc. + Recup.)",
            y_label=y_lbl,
            size_col="duels_contested_p90",
            size_label="Duelos disputados / 90",
            color_col="duel_win_pct",
            color_label="% Duelos ganados",
            quadrant_labels=(
                "Motor Box-to-Box (Alta carga DEF + OF)",
                "Muy participativo / Baja carga DEF",
                "Presionador / Recuperador sin tanto toque",
                "Baja intervención en eventos",
            ),
            highlight_team_id=rival_id,
            hover_extra_cols=[("won_tackle_padj_p90", "Entr. gan. PAdj/90", ".2f"), ("ball_recovery_padj_p90", "Recup. PAdj/90", ".2f")],
            title=f"Proxy de Work Rate ({sel_role} | ≥{min_mins}' | n={len(sub)})",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "⚠️ **Nota metodológica:** Este mapa es un *proxy* basado en **event data** (acciones con balón y defensivas registradas por Opta); "
            "no mide kilómetros recorridos ni sprints sin balón (*tracking* físico)."
        )
        _render_interpretation_box(
            "Mide el volumen de trabajo defensivo ajustado por posesión (X, sin duplicar entradas dentro de duelos) frente a la implicación ofensiva (Y).",
            [
                "**Eje X alto (derecha):** gran volumen de entradas, intercepciones y recuperaciones cuando el rival tiene el balón.",
                "**Tamaño:** duelos disputados/90 (intensidad física); **Color:** `%` de duelos ganados (eficacia en el choque).",
            ],
        )

    elif sel_map.startswith("4."):
        fig = _build_scatter_figure(
            sub,
            x_col="key_pass_p90",
            y_col="xa_p90",
            x_label="Pases clave / 90",
            y_label="xA / 90 (Asistencias esperadas)",
            size_col="big_chance_created_p90",
            size_label="Grandes ocasiones creadas / 90",
            color_col="pass_value_avg",
            color_label="Valor pase (Opta)",
            quadrant_labels=(
                "Creador élite (Volumen + Calidad)",
                "Último pase muy peligroso (xA alto)",
                "Mucho volumen / Ocasiones bajas",
                "Baja generación de ocasiones",
            ),
            highlight_team_id=rival_id,
            hover_extra_cols=[("assists_p90", "Asistencias/90", ".2f"), ("accurate_opp_half_passes_p90", "Pases campo rival/90", ".1f")],
            title=f"Creación y Último Pase ({sel_role} | ≥{min_mins}' | n={len(sub)})",
        )
        st.plotly_chart(fig, use_container_width=True)
        _render_interpretation_box(
            "Diferencia entre jugadores que dan muchos pases previos a tiros lejanos (X alto, Y bajo) y verdaderos generadores de ocasiones claras (arriba derecha).",
            [
                "**Eje X alto:** habilita muchos remates; **Eje Y alto:** esos remates tienen alto xG.",
                "**Tamaño:** grandes ocasiones creadas/90; **Color:** modelo de valor de pase normalizado de Opta.",
            ],
        )

    elif sel_map.startswith("5."):
        fig = _build_scatter_figure(
            sub,
            x_col="accurate_opp_half_passes_p90",
            y_col="pass_acc_pct",
            x_label="Pases precisos en campo rival / 90",
            y_label="% Acierto en el pase",
            size_col="total_progression_p90",
            size_label="Progresión total / 90",
            color_col="accurate_long_balls_p90",
            color_label="Balones largos prec. / 90",
            quadrant_labels=(
                "Dominador territorial preciso",
                "Seguro en base / Juego horizontal",
                "Vertical / Alto riesgo en campo rival",
                "Poco volumen y baja precisión",
            ),
            highlight_team_id=rival_id,
            hover_extra_cols=[("accurate_pass_p90", "Pases precisos/90", ".1f"), ("pass_value_avg", "Valor pase", ".2f")],
            title=f"Construcción y Riesgo en Pase ({sel_role} | ≥{min_mins}' | n={len(sub)})",
        )
        st.plotly_chart(fig, use_container_width=True)
        _render_interpretation_box(
            "Muestra el equilibrio entre volumen ofensivo de pase (X) y seguridad con balón (Y).",
            [
                "**Arriba derecha:** organizadores capaces de instalar al equipo en campo rival sin perder balones.",
                "**Abajo derecha:** pasadores verticales/arriesgados que buscan filtrar balones difíciles.",
                "**Tamaño:** progresión total/90; **Color:** balones largos precisos/90 (cambios de orientación).",
            ],
        )

    elif sel_map.startswith("6."):
        sub_aer = sub[sub["aerials_contested_p90"] >= 1.0].copy()
        fig = _build_scatter_figure(
            sub_aer,
            x_col="aerial_won_p90",
            y_col="aerial_win_pct",
            x_label="Duelos aéreos ganados / 90",
            y_label="% Duelos aéreos ganados",
            size_col="total_clearance_padj_p90",
            size_label="Despejes PAdj / 90",
            color_col="def_actions_padj_p90",
            color_label="Acciones DEF PAdj / 90",
            quadrant_labels=(
                "Dominador aéreo total (Volumen + %)",
                "Eficaz en el juego aéreo",
                "Mucho volumen / Menor eficacia",
                "Vulnerable por alto",
            ),
            highlight_team_id=rival_id,
            hover_extra_cols=[("aerials_contested_p90", "Aéreos disputados/90", ".2f"), ("height", "Altura (cm)", ".0f")],
            title=f"Dominio Aéreo ({sel_role} | ≥1,0 aéreo/90 | n={len(sub_aer)})",
        )
        st.plotly_chart(fig, use_container_width=True)
        _render_interpretation_box(
            "Evalúa qué centrales o delanteros dominan el juego aéreo en volumen (X) y porcentaje de éxito (Y), filtrando jugadores con al menos `1,0` duelo aéreo disputado/90.",
            [
                "**Arriba derecha:** auténticos seguros en balón parado y centros laterales.",
                "**Tamaño:** despejes PAdj/90; **Color:** actividad defensiva PAdj/90 total.",
            ],
        )

    elif sel_map.startswith("7."):
        y_gk = st.radio(
            "Eje Y (Juego con los pies):",
            ["pass_acc_pct", "accurate_long_balls_p90"],
            format_func=lambda k: "% Acierto en el pase" if k == "pass_acc_pct" else "Balones largos precisos / 90",
            horizontal=True,
        )
        y_gk_lbl = "% Acierto en el pase" if y_gk == "pass_acc_pct" else "Balones largos precisos / 90"
        fig = _build_scatter_figure(
            sub,
            x_col="goals_prevented_p90",
            y_col=y_gk,
            x_label="Goles evitados / 90 (xGOT recibido − Goles encajados)",
            y_label=y_gk_lbl,
            size_col="saves_p90",
            size_label="Paradas / 90",
            color_col="keeper_save_value_avg",
            color_label="Keeper Save Value",
            quadrant_labels=(
                "Portero completo (Para + Juega bien)",
                "Buen juego de pies / Mejorable bajo palos",
                "Parador puro / Juego directo",
                "Bajo rendimiento en ambas áreas",
            ),
            highlight_team_id=rival_id,
            hover_extra_cols=[("save_pct", "% Paradas", ".1f"), ("goals_conceded_p90", "Goles encaj./90", ".2f")],
            title=f"Porteros: Bajo Palos vs. Pies (GK | ≥{min_mins}' | n={len(sub)})",
        )
        st.plotly_chart(fig, use_container_width=True)
        _render_interpretation_box(
            "Cruza el impacto salvando goles (X > 0 = para por encima de lo esperado según xGOT) con la fiabilidad en salida de balón (Y).",
            [
                "**Eje X > 0 (derecha):** portero que gana puntos bajo palos; **Eje X < 0 (izquierda):** encaja más de lo esperado por la calidad de los tiros recibidos.",
                "**Tamaño:** paradas/90 (volumen de trabajo); **Color:** modelo de valor de paradas Opta (`keeperSaveValue`).",
            ],
        )
