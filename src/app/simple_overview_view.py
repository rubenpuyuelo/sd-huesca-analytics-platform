"""Accessible fan-friendly overview: All 20 teams in classic stats + Data-Driven Simple -> Advanced Translator."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import HUESCA_TEAM_ID

PLOT_BG = "#0E1117"
PANEL_BG = "#141B29"
HUESCA_BLUE = "#2B7DE9"
HUESCA_GARNET = "#A50044"
ACCENT_GOLD = "#F5B700"
ACCENT_GREEN = "#2ECC71"


def _scatter_20_teams(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    x_lbl: str,
    y_lbl: str,
    color_col: str,
    color_lbl: str,
    focus_team_id: int,
    title: str,
    colorscale: str = "RdYlGn",
    reverse_color: bool = False,
    add_diagonal: bool = False,
) -> go.Figure:
    """Clean 20-team Plotly scatter highlighting the selected team + Huesca with medians."""
    fig = go.Figure()
    x_med = float(df[x_col].median())
    y_med = float(df[y_col].median())

    hover_txt = [
        (
            f"<b>{r.team_name}</b><br>"
            f"{x_lbl}: <b>{getattr(r, x_col):.2f}</b><br>"
            f"{y_lbl}: <b>{getattr(r, y_col):.2f}</b><br>"
            f"{color_lbl}: <b>{getattr(r, color_col):.1f}</b>"
        )
        for r in df.itertuples(index=False)
    ]

    is_focus = df["team_id"] == focus_team_id
    sizes = [22 if f else 14 for f in is_focus]
    line_w = [2.8 if f else 1.0 for f in is_focus]
    line_c = ["#FFFFFF" if f else "#0E1117" for f in is_focus]

    fig.add_trace(
        go.Scatter(
            x=df[x_col],
            y=df[y_col],
            mode="markers+text",
            text=df["team_name"],
            textposition="top center",
            textfont=dict(size=9.5, color="#F3F6FC"),
            marker=dict(
                size=sizes,
                color=df[color_col],
                colorscale=colorscale,
                reversescale=reverse_color,
                opacity=0.90,
                line=dict(color=line_c, width=line_w),
                colorbar=dict(title=dict(text=color_lbl, font=dict(size=9.5)), thickness=11, len=0.72),
            ),
            hovertext=hover_txt,
            hoverinfo="text",
            showlegend=False,
        )
    )

    fig.add_vline(x=x_med, line_dash="dash", line_color="#64748B", line_width=1.1)
    fig.add_hline(y=y_med, line_dash="dash", line_color="#64748B", line_width=1.1)

    if add_diagonal:
        lo = min(float(df[x_col].min()), float(df[y_col].min()))
        hi = max(float(df[x_col].max()), float(df[y_col].max()))
        fig.add_trace(
            go.Scatter(
                x=[lo, hi],
                y=[lo, hi],
                mode="lines",
                line=dict(color=ACCENT_GOLD, dash="dot", width=1.4),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    fig.update_layout(
        title=dict(text=title, font=dict(size=13, color="#F3F6FC"), x=0.01),
        xaxis=dict(title=x_lbl, gridcolor="#22304A"),
        yaxis=dict(title=y_lbl, gridcolor="#22304A"),
        paper_bgcolor=PLOT_BG,
        plot_bgcolor=PANEL_BG,
        font_color="#F3F6FC",
        height=440,
        margin=dict(l=40, r=20, t=45, b=40),
    )
    return fig


def render_simple_overview_tab(query_df: Callable[[str, list | None], pd.DataFrame]) -> None:
    """Render an intuitive overview for all 20 teams showing WHY simple stats lead to advanced metrics."""
    st.markdown(
        '<div class="tab-intro">'
        "<b>Del fútbol de siempre al dato avanzado (los 20 equipos del Grupo 2):</b> aquí puedes consultar las estadísticas clásicas "
        "(tiros dentro/fuera del área, recuperaciones, entradas, centros, córners, paradas) de <b>cualquier equipo</b> y ver con "
        "<b>ejemplos reales de la liga</b> por qué el dato simple a veces engaña y cómo lo explica el dato avanzado (<code>xG</code>, <code>xGOT</code>, <code>Field Tilt</code>, <code>PAdj</code>)."
        "</div>",
        unsafe_allow_html=True,
    )

    league_classic = query_df(
        """
        WITH m_agg AS (
            SELECT
                team_id,
                team_name,
                COUNT(*) AS pj,
                AVG(shots) AS tiros_p,
                AVG(shots_on_target) AS a_puerta_p,
                AVG(shots_inside_box) AS dentro_area_p,
                AVG(shots_outside_box) AS fuera_area_p,
                AVG(big_chances) AS grandes_oc_p,
                AVG(ball_recovery) AS recup_p,
                AVG(total_tackle) AS entradas_p,
                AVG(interception_won) AS interc_p,
                AVG(total_clearance) AS despejes_p,
                AVG(accurate_passes) AS pases_ok_p,
                AVG(passes) AS pases_tot_p,
                AVG(corners) AS corners_p,
                AVG(gk_saves) AS paradas_p,
                AVG(fouls) AS faltas_p,
                AVG(yellow_cards) AS amarillas_p,
                AVG(possession) AS pos_pct,
                AVG(field_tilt_pct) AS field_tilt,
                AVG(xg) AS xg_p,
                AVG(npxg) AS npxg_p,
                AVG(xgot) AS xgot_p,
                AVG(ppda_proxy) AS ppda,
                SUM(xg) / NULLIF(SUM(shots), 0) AS xg_por_tiro
            FROM v_team_match_wide
            GROUP BY team_id, team_name
        ),
        crosses AS (
            SELECT team_id, SUM(COALESCE(total_cross, 0)) * 1.0 / COUNT(DISTINCT match_id) AS centros_p
            FROM player_match_stats
            GROUP BY team_id
        )
        SELECT
            m.*,
            COALESCE(c.centros_p, 0) AS centros_p,
            (m.fuera_area_p * 100.0 / NULLIF(m.dentro_area_p + m.fuera_area_p, 0)) AS pct_fuera_area,
            (m.entradas_p + m.interc_p + m.despejes_p) AS acc_def_brutas_p,
            (m.field_tilt - m.pos_pct) AS ft_minus_pos
        FROM m_agg m
        LEFT JOIN crosses c ON c.team_id = m.team_id
        ORDER BY m.tiros_p DESC
        """,
        None,
    )

    team_names = sorted(league_classic["team_name"].tolist())
    default_idx = team_names.index("Huesca") if "Huesca" in team_names else 0
    sel_team = st.selectbox("Equipo protagonista para las tarjetas y plantilla (resaltado con borde blanco en los mapas):", team_names, index=default_idx)
    t_row = league_classic[league_classic["team_name"] == sel_team].iloc[0]
    sel_tid = int(t_row["team_id"])

    def _rk(col: str, ascending: bool = False) -> int:
        ranks = league_classic[col].rank(ascending=ascending, method="min")
        return int(ranks.loc[league_classic["team_id"] == sel_tid].iloc[0])

    # --- BLOQUE 1: Números Clásicos del Equipo Elegido vs Media Liga ---
    st.subheader(f"1. {sel_team} en Números Sencillos (media por partido vs. Liga)")

    r1 = st.columns(4)
    r1[0].metric("Tiros por partido", f"{t_row['tiros_p']:.1f}", f"Media liga: {league_classic['tiros_p'].mean():.1f} ({_rk('tiros_p')}º)")
    r1[1].metric("Dentro / Fuera del área", f"{t_row['dentro_area_p']:.1f} / {t_row['fuera_area_p']:.1f}", f"{t_row['pct_fuera_area']:.0f}% desde fuera del área")
    r1[2].metric("Tiros a puerta / partido", f"{t_row['a_puerta_p']:.1f}", f"Media liga: {league_classic['a_puerta_p'].mean():.1f} ({_rk('a_puerta_p')}º)")
    r1[3].metric("Grandes ocasiones / p", f"{t_row['grandes_oc_p']:.2f}", f"Media liga: {league_classic['grandes_oc_p'].mean():.2f} ({_rk('grandes_oc_p')}º)")

    r2 = st.columns(4)
    r2[0].metric("Recuperaciones / partido", f"{t_row['recup_p']:.1f}", f"Media liga: {league_classic['recup_p'].mean():.1f} ({_rk('recup_p')}º)")
    r2[1].metric("Entradas + Interc. + Desp.", f"{t_row['acc_def_brutas_p']:.1f}", f"{t_row['entradas_p']:.1f} entr. | {t_row['interc_p']:.1f} int. | {t_row['despejes_p']:.1f} desp.")
    r2[2].metric("Pases buenos / partido", f"{t_row['pases_ok_p']:.0f}", f"{(t_row['pases_ok_p'] / max(t_row['pases_tot_p'], 1)) * 100:.1f}% acierto ({_rk('pases_ok_p')}º)")
    r2[3].metric("Centros y Córners / p", f"{t_row['centros_p']:.1f} / {t_row['corners_p']:.1f}", f"Paradas GK: {t_row['paradas_p']:.1f}/p | Amarillas: {t_row['amarillas_p']:.1f}/p")

    st.divider()

    # --- BLOQUE 2: TRANSICIÓN DE LO SIMPLE A LO AVANZADO CON CASOS REALES DE LOS 20 EQUIPOS ---
    st.subheader("2. Del Dato Simple al Dato Avanzado: 3 Demostraciones Reales en el Grupo 2")
    st.caption("Selecciona cada ejemplo para ver a los **20 equipos** y comprobar con datos reales por qué el dato clásico necesita contexto avanzado.")

    demo_tab1, demo_tab2, demo_tab3 = st.tabs(
        [
            "🎯 1. Tiros vs. xG (¿Por qué tirar mucho ≠ generar mucho?)",
            "🗺️ 2. Posesión vs. Field Tilt (¿Tener el balón = dominar?)",
            "🛡️ 3. Defensas Brutas vs. Posesión (¿Por qué existe el PAdj?)",
        ]
    )

    with demo_tab1:
        # Find real examples: high shots / low xG per shot (lots of outside-box shots) vs clinical inside-box team
        high_vol_low_qual = league_classic.sort_values(["pct_fuera_area", "xg_por_tiro"], ascending=[False, True]).iloc[0]
        high_qual_box = league_classic.sort_values("xg_por_tiro", ascending=False).iloc[0]

        st.info(
            f"💡 **Ejemplo real en el Grupo 2 (el efecto 'tirar desde lejos'):** "
            f"**{high_vol_low_qual['team_name']}** realiza **{high_vol_low_qual['tiros_p']:.1f} tiros/p**, pero el **{high_vol_low_qual['pct_fuera_area']:.0f}%** "
            f"son desde **fuera del área**, por lo que cada tiro suyo solo vale **`{high_vol_low_qual['xg_por_tiro']:.3f}` xG** (`{high_vol_low_qual['xg_p']:.2f}` xG/p). "
            f"En el extremo opuesto, **{high_qual_box['team_name']}** logra **`{high_qual_box['xg_por_tiro']:.3f}` xG/tiro** "
            f"porque solo el **{high_qual_box['pct_fuera_area']:.0f}%** de sus tiros son desde fuera (`{high_qual_box['dentro_area_p']:.1f}` tiros/p dentro del área)."
        )

        col_d1, col_d2 = st.columns([1.15, 1.0])
        with col_d1:
            fig_s1 = _scatter_20_teams(
                league_classic,
                x_col="tiros_p",
                y_col="xg_p",
                x_lbl="Dato Simple: Tiros totales / partido",
                y_lbl="Dato Avanzado: xG / partido",
                color_col="pct_fuera_area",
                color_lbl="% Tiros fuera área",
                focus_team_id=sel_tid,
                title="Tiros/partido vs. xG/partido (Color = % de tiros desde fuera del área)",
                colorscale="RdYlGn",
                reverse_color=True,
            )
            st.plotly_chart(fig_s1, use_container_width=True)

        with col_d2:
            sh_sorted = league_classic.sort_values("dentro_area_p", ascending=True)
            fig_box = go.Figure()
            fig_box.add_bar(
                name="Dentro del área / p",
                y=sh_sorted["team_name"],
                x=sh_sorted["dentro_area_p"],
                orientation="h",
                marker_color=[HUESCA_GARNET if tid == sel_tid else HUESCA_BLUE for tid in sh_sorted["team_id"]],
            )
            fig_box.add_bar(
                name="Fuera del área / p",
                y=sh_sorted["team_name"],
                x=sh_sorted["fuera_area_p"],
                orientation="h",
                marker_color=[ACCENT_GOLD if tid == sel_tid else "#475569" for tid in sh_sorted["team_id"]],
            )
            fig_box.update_layout(
                title=dict(text="Desglose de los 20 equipos: Dentro vs. Fuera del área", font=dict(size=13, color="#F3F6FC"), x=0.01),
                barmode="stack",
                xaxis_title="Tiros / partido",
                paper_bgcolor=PLOT_BG,
                plot_bgcolor=PANEL_BG,
                font_color="#F3F6FC",
                height=440,
                margin=dict(l=20, r=15, t=45, b=40),
                legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
            )
            st.plotly_chart(fig_box, use_container_width=True)

    with demo_tab2:
        # Real examples: team with highest Field Tilt vs Possession gap (+ vs -)
        most_vertical_dom = league_classic.sort_values("ft_minus_pos", ascending=False).iloc[0]
        most_sterile_poss = league_classic.sort_values("ft_minus_pos", ascending=True).iloc[0]
        st.info(
            f"💡 **Ejemplo real en el Grupo 2 (posesión estéril vs. dominio territorial):** "
            f"**{most_vertical_dom['team_name']}** tiene un **{most_vertical_dom['pos_pct']:.1f}%** de posesión pero un **{most_vertical_dom['field_tilt']:.1f}%** de Field Tilt "
            f"(`{most_vertical_dom['ft_minus_pos']:+.1f}` puntos: cuando tiene el balón, vive en campo rival). "
            f"En cambio, **{most_sterile_poss['team_name']}** promedia **{most_sterile_poss['pos_pct']:.1f}%** de posesión pero baja a **{most_sterile_poss['field_tilt']:.1f}%** en Field Tilt "
            f"(`{most_sterile_poss['ft_minus_pos']:+.1f}` puntos: circula mucho en campo propio)."
        )
        fig_s2 = _scatter_20_teams(
            league_classic,
            x_col="pos_pct",
            y_col="field_tilt",
            x_lbl="Dato Simple: Posesión (%)",
            y_lbl="Dato Avanzado: Field Tilt (% pases en campo rival)",
            color_col="npxg_p",
            color_lbl="NPxG / partido",
            focus_team_id=sel_tid,
            title="Posesión vs. Field Tilt (encima de la diagonal = juega más en campo rival que su posesión)",
            colorscale="Viridis",
            add_diagonal=True,
        )
        st.plotly_chart(fig_s2, use_container_width=True)

    with demo_tab3:
        most_def_low_poss = league_classic.sort_values("acc_def_brutas_p", ascending=False).iloc[0]
        least_def_high_poss = league_classic.sort_values("pos_pct", ascending=False).iloc[0]
        corr_val = float(league_classic["pos_pct"].corr(league_classic["acc_def_brutas_p"]))
        st.info(
            f"💡 **Ejemplo real en el Grupo 2 (correlación posesión vs. acciones defensivas = `{corr_val:+.2f}`):** "
            f"**{most_def_low_poss['team_name']}** ({most_def_low_poss['pos_pct']:.1f}% posesión) promedia **{most_def_low_poss['acc_def_brutas_p']:.1f}** acciones defensivas brutas/p "
            f"(entradas + intercepciones + despejes), mientras **{least_def_high_poss['team_name']}** ({least_def_high_poss['pos_pct']:.1f}% posesión) solo necesita "
            f"**{least_def_high_poss['acc_def_brutas_p']:.1f}**/p. **Por eso creamos el ajuste `PAdj`**: sin él, los defensas de equipos con poca posesión siempre parecerían 'mejores' solo por defender más minutos."
        )
        fig_s3 = _scatter_20_teams(
            league_classic,
            x_col="pos_pct",
            y_col="acc_def_brutas_p",
            x_lbl="Posesión media (%)",
            y_lbl="Dato Simple: Entradas + Intercepciones + Despejes / partido",
            color_col="recup_p",
            color_lbl="Recuperaciones / p",
            focus_team_id=sel_tid,
            title="A menor posesión, más acciones defensivas brutas (justificación visual del ajuste PAdj)",
            colorscale="Blues",
        )
        st.plotly_chart(fig_s3, use_container_width=True)

    st.divider()

    # --- BLOQUE 3: Tabla Clásica Completa de los 20 Equipos ---
    st.subheader("3. Comparativa Clásica de los 20 Equipos del Grupo 2 (por partido)")
    tbl_20 = league_classic[
        [
            "team_name", "tiros_p", "dentro_area_p", "fuera_area_p", "pct_fuera_area",
            "a_puerta_p", "xg_p", "xg_por_tiro", "pos_pct", "field_tilt",
            "recup_p", "entradas_p", "interc_p", "despejes_p", "centros_p", "corners_p", "paradas_p",
        ]
    ].rename(
        columns={
            "team_name": "Equipo",
            "tiros_p": "Tiros/p",
            "dentro_area_p": "Dentro área/p",
            "fuera_area_p": "Fuera área/p",
            "pct_fuera_area": "% Fuera área",
            "a_puerta_p": "A puerta/p",
            "xg_p": "xG/p",
            "xg_por_tiro": "xG/tiro",
            "pos_pct": "Posesión %",
            "field_tilt": "Field Tilt %",
            "recup_p": "Recup./p",
            "entradas_p": "Entradas/p",
            "interc_p": "Interc./p",
            "despejes_p": "Despejes/p",
            "centros_p": "Centros/p",
            "corners_p": "Córners/p",
            "paradas_p": "Paradas GK/p",
        }
    )
    for c in tbl_20.columns[1:]:
        dec = 3 if c == "xG/tiro" else (2 if c == "xG/p" else 1)
        tbl_20[c] = tbl_20[c].round(dec)
    st.dataframe(tbl_20, use_container_width=True, hide_index=True, height=420)

    st.divider()

    # --- BLOQUE 4: Radiografía xGOT de los Delanteros del Equipo Seleccionado + Plantilla Clásica ---
    st.subheader(f"4. Delanteros de {sel_team} (NPxG → NPxGOT → Goles) y Plantilla Clásica")
    strikers = query_df(
        """
        SELECT p.player_name, p.minutes_played AS mins, p.np_shots AS tiros_sp,
               p.shots_on_target AS a_puerta,
               ROUND(p.npxg, 2) AS npxg,
               ROUND(p.np_xgot, 2) AS np_xgot,
               p.np_goals AS goles_sp,
               ROUND(p.xgot_minus_npxg, 2) AS colocacion,
               ROUND(p.npg_minus_np_xgot, 2) AS vs_porteros
        FROM v_player_season_p90 p
        JOIN player_tactical_roles r ON r.player_id = p.player_id
        WHERE p.team_id = ? AND r.tactical_role = 'ST'
        ORDER BY p.npxg DESC
        """,
        [sel_tid],
    )

    if not strikers.empty:
        cs1, cs2 = st.columns([1.2, 1.0])
        with cs1:
            fig_st = go.Figure()
            fig_st.add_bar(name="1. Ocasiones (NPxG)", x=strikers["player_name"], y=strikers["npxg"], marker_color=HUESCA_BLUE, text=strikers["npxg"], textposition="outside")
            fig_st.add_bar(name="2. Calidad tiro a puerta (NPxGOT)", x=strikers["player_name"], y=strikers["np_xgot"], marker_color=ACCENT_GOLD, text=strikers["np_xgot"], textposition="outside")
            fig_st.add_bar(name="3. Goles reales (sin penalti)", x=strikers["player_name"], y=strikers["goles_sp"], marker_color=ACCENT_GREEN, text=strikers["goles_sp"], textposition="outside")
            fig_st.update_layout(
                barmode="group",
                yaxis_title="Goles / Goles esperados (sin penaltis)",
                paper_bgcolor=PLOT_BG,
                plot_bgcolor=PANEL_BG,
                font_color="#F3F6FC",
                height=340,
                margin=dict(l=25, r=20, t=25, b=30),
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            st.plotly_chart(fig_st, use_container_width=True)

        with cs2:
            st.markdown(f"**Lectura rápida `xGOT` de los delanteros de {sel_team}:**")
            for row in strikers.itertuples(index=False):
                if row.colocacion >= 0.15 and row.vs_porteros < -0.5:
                    diag = "Remata bien a puerta (+colocación), pero los porteros rivales le están parando mucho (mala suerte)."
                elif row.colocacion >= 0.15 and row.vs_porteros >= 0:
                    diag = "Gran calidad de golpeo y acierto goleador por encima de lo esperado."
                elif row.colocacion < -0.4:
                    diag = "Genera ocasiones, pero pierde peligro al golpear (tiros fuera o centrados)."
                else:
                    diag = "Colocación acorde a sus ocasiones; margen de mejora en eficacia final."
                st.markdown(
                    f"- **{row.player_name}** ({int(row.mins)}'): `{row.npxg:.2f}` NPxG → `{row.np_xgot:.2f}` NPxGOT → **{int(row.goles_sp)} goles**. _{diag}_"
                )

    squad = query_df(
        """
        SELECT p.player_name AS Jugador,
               r.tactical_role AS Rol,
               p.matches_played AS PJ,
               CAST(p.minutes_played AS INTEGER) AS Minutos,
               p.goals AS Goles,
               p.assists AS Asistencias,
               p.total_shots AS Tiros,
               p.shots_on_target AS "A puerta",
               ROUND(p.npxg, 2) AS "NPxG (Ocas.)",
               ROUND(p.np_xgot, 2) AS "NPxGOT (Tiro)",
               p.accurate_pass AS "Pases buenos",
               p.won_contest AS Regates,
               p.ball_recovery AS Recuperaciones,
               p.won_tackle AS "Entradas gan.",
               p.aerial_won AS "Aéreos gan."
        FROM v_player_season_p90 p
        LEFT JOIN player_tactical_roles r ON r.player_id = p.player_id
        WHERE p.team_id = ?
        ORDER BY p.minutes_played DESC
        """,
        [sel_tid],
    )
    st.dataframe(squad, use_container_width=True, hide_index=True, height=380)
