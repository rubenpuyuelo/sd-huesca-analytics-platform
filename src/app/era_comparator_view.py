"""Team Era / Matchday-Split Comparator (e.g., Coach Change Analysis) with Opponent Context Asterisks."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import HUESCA_TEAM_ID

PLOT_BG = "#0E1117"
PANEL_BG = "#141B29"
ERA_A_COLOR = "#64748B"      # Slate (Before)
ERA_B_COLOR = "#A50044"      # Huesca Garnet (After / New Coach)
ERA_B_ACCENT = "#2B7DE9"     # Huesca Blue


def _load_enriched_team_matches(
    query_df: Callable[[str, list | None], pd.DataFrame],
    team_id: int,
) -> pd.DataFrame:
    """Load all matches for `team_id` enriched with:
    - Point-in-time opponent form BEFORE that match (pre-match pts/m & pre-match rolling-5 pts/NPxGD)
    - Opponent season strength (rank_xpts, npxgd) & playstyle archetype (v_team_playstyles)
    - Own match style metrics (long_ball_pct, crosses, open_play/set_piece/fast_break xG)
    """
    return query_df(
        """
        WITH opp_timeline AS (
            SELECT
                match_id,
                team_id,
                round_number,
                match_date,
                -- Strictly BEFORE this match (ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
                AVG(pts) OVER (
                    PARTITION BY team_id ORDER BY match_date, round_number, match_id
                    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                ) AS pre_pts_pm,
                AVG(npxgd) OVER (
                    PARTITION BY team_id ORDER BY match_date, round_number, match_id
                    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                ) AS pre_npxgd_pm,
                AVG(pts) OVER (
                    PARTITION BY team_id ORDER BY match_date, round_number, match_id
                    ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING
                ) AS pre_5_pts_pm,
                AVG(npxgd) OVER (
                    PARTITION BY team_id ORDER BY match_date, round_number, match_id
                    ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING
                ) AS pre_5_npxgd_pm,
                COUNT(*) OVER (
                    PARTITION BY team_id ORDER BY match_date, round_number, match_id
                    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                ) AS pre_matches_played
            FROM v_team_match_wide
        ),
        own_pms AS (
            SELECT
                match_id,
                team_id,
                SUM(COALESCE(total_long_balls, 0)) * 100.0 / NULLIF(SUM(COALESCE(total_pass, 0)), 0) AS long_ball_pct,
                SUM(COALESCE(total_cross, 0)) AS total_crosses
            FROM player_match_stats
            GROUP BY match_id, team_id
        ),
        own_sit AS (
            SELECT
                match_id,
                team_id,
                SUM(CASE WHEN LOWER(COALESCE(situation, '')) IN ('assisted', 'regular') THEN COALESCE(xg, 0.0) ELSE 0.0 END) AS open_play_xg,
                SUM(CASE WHEN LOWER(COALESCE(situation, '')) IN ('corner', 'set-piece', 'free-kick', 'throw-in-set-piece') THEN COALESCE(xg, 0.0) ELSE 0.0 END) AS set_piece_xg,
                SUM(CASE WHEN LOWER(COALESCE(situation, '')) = 'fast-break' THEN COALESCE(xg, 0.0) ELSE 0.0 END) AS fast_break_xg
            FROM shots
            WHERE NOT COALESCE(is_own_goal, FALSE)
            GROUP BY match_id, team_id
        )
        SELECT
            w.*,
            COALESCE(op.long_ball_pct, 0.0) AS long_ball_pct,
            COALESCE(op.total_crosses, 0) AS total_crosses,
            COALESCE(os.open_play_xg, 0.0) AS open_play_xg,
            COALESCE(os.set_piece_xg, 0.0) AS set_piece_xg,
            COALESCE(os.fast_break_xg, 0.0) AS fast_break_xg,
            -- Opponent point-in-time context (BEFORE the match)
            ot.pre_pts_pm AS opp_pre_pts_pm,
            ot.pre_npxgd_pm AS opp_pre_npxgd_pm,
            ot.pre_5_pts_pm AS opp_pre_5_pts_pm,
            ot.pre_5_npxgd_pm AS opp_pre_5_npxgd_pm,
            ot.pre_matches_played AS opp_pre_matches,
            -- Opponent structural strength & playstyle
            os_sum.rank_xpts AS opp_rank_xpts,
            os_sum.rank_pts AS opp_rank_pts,
            os_sum.npxgd AS opp_season_npxgd,
            ps.playstyle_archetype AS opp_archetype,
            ps.idx_possession AS opp_idx_poss,
            ps.idx_pressing AS opp_idx_press,
            ps.idx_transitions AS opp_idx_trans,
            ps.idx_directness AS opp_idx_direct,
            ps.idx_def_solidity AS opp_idx_solid
        FROM v_team_match_wide w
        LEFT JOIN opp_timeline ot ON ot.match_id = w.match_id AND ot.team_id = w.opp_team_id
        LEFT JOIN own_pms op ON op.match_id = w.match_id AND op.team_id = w.team_id
        LEFT JOIN own_sit os ON os.match_id = w.match_id AND os.team_id = w.team_id
        LEFT JOIN v_team_season_summary os_sum ON os_sum.team_id = w.opp_team_id AND os_sum.split = 'ALL'
        LEFT JOIN v_team_playstyles ps ON ps.team_id = w.opp_team_id
        WHERE w.team_id = ?
        ORDER BY w.round_number, w.match_date, w.match_id
        """,
        [team_id],
    )


def _summarize_era(df: pd.DataFrame) -> dict[str, float]:
    n = len(df)
    if n == 0:
        return {}
    return {
        "matches": float(n),
        "wins": float((df["result"] == "W").sum()),
        "draws": float((df["result"] == "D").sum()),
        "losses": float((df["result"] == "L").sum()),
        "pts_pm": float(df["pts"].mean()),
        "xpts_pm": float(df["xpts"].mean()),
        "gf_pm": float(df["gf"].mean()),
        "ga_pm": float(df["ga"].mean()),
        "npxg_pm": float(df["npxg"].mean()),
        "npxga_pm": float(df["npxga"].mean()),
        "npxgd_pm": float(df["npxgd"].mean()),
        "shots_for_pm": float(df["shots"].mean()),
        "shots_against_pm": float(df["shots_against"].mean()),
        "possession": float(df["possession"].mean()),
        "field_tilt": float(df["field_tilt_pct"].mean()),
        "ppda_proxy": float(df["ppda_proxy"].mean()),
        "long_ball_pct": float(df["long_ball_pct"].mean()),
        "crosses_pm": float(df["total_crosses"].mean()),
        "prog_pm": float(df["total_progression"].mean()),
        "open_play_xg_pm": float(df["open_play_xg"].mean()),
        "set_piece_xg_pm": float(df["set_piece_xg"].mean()),
        "fast_break_xg_pm": float(df["fast_break_xg"].mean()),
        # Context asterisks
        "home_pct": float(df["is_home"].mean() * 100.0),
        "opp_pre_pts_pm": float(df["opp_pre_pts_pm"].dropna().mean()) if not df["opp_pre_pts_pm"].dropna().empty else np.nan,
        "opp_pre_5_pts_pm": float(df["opp_pre_5_pts_pm"].dropna().mean()) if not df["opp_pre_5_pts_pm"].dropna().empty else np.nan,
        "opp_pre_5_npxgd_pm": float(df["opp_pre_5_npxgd_pm"].dropna().mean()) if not df["opp_pre_5_npxgd_pm"].dropna().empty else np.nan,
        "opp_season_npxgd": float(df["opp_season_npxgd"].mean()),
        "opp_rank_xpts": float(df["opp_rank_xpts"].mean()),
        "opp_top6_pct": float((df["opp_rank_xpts"] <= 6).mean() * 100.0),
        "opp_idx_poss": float(df["opp_idx_poss"].mean()),
        "opp_idx_press": float(df["opp_idx_press"].mean()),
        "opp_idx_trans": float(df["opp_idx_trans"].mean()),
        "opp_idx_direct": float(df["opp_idx_direct"].mean()),
    }


def render_era_comparator_tab(query_df: Callable[[str, list | None], pd.DataFrame]) -> None:
    """Render the interactive Team Era / Coach-Change Comparator with Opponent Context Asterisks."""
    st.markdown(
        '<div class="tab-intro">'
        "<b>Qué muestra esta sección:</b> divide la temporada de cualquier equipo en <b>dos etapas de jornadas</b> "
        "(p. ej. <i>Antes vs. Después de un cambio de entrenador o sistema</i>) y evalúa tanto el salto de rendimiento/estilo "
        "como los <b>asteriscos de calendario</b>: localía, <b>estado de forma del rival en el momento exacto en que se enfrentaron</b> "
        "(puntos y NPxGD previos del rival) y <b>estilos de juego de los rivales</b> de cada tramo."
        "</div>",
        unsafe_allow_html=True,
    )

    teams_df = query_df("SELECT team_id, name FROM dim_teams_g2 ORDER BY name", None)
    team_names = teams_df["name"].tolist()
    huesca_idx = team_names.index("Huesca") if "Huesca" in team_names else 0

    c1, c2, c3, c4 = st.columns([1.2, 1.0, 1.1, 1.1])
    sel_team = c1.selectbox("Equipo a analizar:", team_names, index=huesca_idx)
    team_id = int(teams_df[teams_df["name"] == sel_team].iloc[0]["team_id"])

    df = _load_enriched_team_matches(query_df, team_id)
    if df.empty:
        st.warning("No hay partidos disponibles para este equipo.")
        return

    min_r = int(df["round_number"].min())
    max_r = int(df["round_number"].max())

    split_round = c2.slider(
        "Primera jornada de la Etapa B (Nuevo entrenador / cambio):",
        min_value=min_r + 1,
        max_value=max_r,
        value=min(max_r, max(min_r + 1, 9)),
        step=1,
        help="Etapa A = jornadas anteriores a este corte; Etapa B = desde esta jornada hasta el final (o el rango que ajustes).",
    )
    era_a_name = c3.text_input("Nombre Etapa A:", value=f"Etapa A (J{min_r}–J{split_round - 1})")
    era_b_name = c4.text_input("Nombre Etapa B:", value=f"Etapa B (J{split_round}–J{max_r})")

    df_a = df[df["round_number"] < split_round].copy()
    df_b = df[df["round_number"] >= split_round].copy()

    sa = _summarize_era(df_a)
    sb = _summarize_era(df_b)

    # --- AUTOMATIC CONTEXT ASTERISK ALERTS ---
    asterisks: list[str] = []
    home_diff = sb["home_pct"] - sa["home_pct"]
    if abs(home_diff) >= 12.0:
        side_txt = "más partidos en Casa" if home_diff > 0 else "más partidos Fuera"
        asterisks.append(
            f"🏟️ **Asterisco de localía:** en **{era_b_name}** jugó {side_txt} "
            f"({sb['home_pct']:.0f}% Casa vs. {sa['home_pct']:.0f}% en {era_a_name})."
        )

    if pd.notna(sa["opp_pre_5_pts_pm"]) and pd.notna(sb["opp_pre_5_pts_pm"]):
        form_diff = sb["opp_pre_5_pts_pm"] - sa["opp_pre_5_pts_pm"]
        if abs(form_diff) >= 0.25:
            lbl_f = "en mejor momento de forma" if form_diff > 0 else "en peor momento de forma"
            asterisks.append(
                f"🔥 **Asterisco de forma puntual del rival:** los rivales de **{era_b_name}** llegaban {lbl_f} "
                f"(`{sb['opp_pre_5_pts_pm']:.2f}` pts/p en sus 5J previas vs. `{sa['opp_pre_5_pts_pm']:.2f}` en {era_a_name})."
            )

    opp_str_diff = sb["opp_season_npxgd"] - sa["opp_season_npxgd"]
    if abs(opp_str_diff) >= 2.0:
        lbl_s = "más exigente (rivales más fuertes)" if opp_str_diff > 0 else "más asequible (rivales más débiles)"
        asterisks.append(
            f"⚔️ **Asterisco de dificultad estructural:** el calendario de **{era_b_name}** fue {lbl_s} "
            f"(NPxGD medio rival `{sb['opp_season_npxgd']:+.2f}`, rank xPts medio `{sb['opp_rank_xpts']:.1f}º` vs. "
            f"`{sa['opp_season_npxgd']:+.2f}`, `{sa['opp_rank_xpts']:.1f}º` en {era_a_name})."
        )

    style_shifts: list[str] = []
    for k, lbl in [
        ("opp_idx_poss", "Posicionales"),
        ("opp_idx_press", "Presión Alta"),
        ("opp_idx_trans", "Transiciones"),
        ("opp_idx_direct", "Juego Directo"),
    ]:
        d_st = sb[k] - sa[k]
        if abs(d_st) >= 12.0:
            dir_t = "más" if d_st > 0 else "menos"
            style_shifts.append(f"{dir_t} rivales de **{lbl}** ({sb[k]:.0f} vs. {sa[k]:.0f})")
    if style_shifts:
        asterisks.append("🧠 **Asterisco de estilo de rivales enfrentados:** en " + era_b_name + " se midió a " + "; ".join(style_shifts) + ".")

    if asterisks:
        st.subheader("⚠️ Asteriscos de Contexto y Dificultad de Calendario")
        for msg in asterisks:
            st.warning(msg)
    else:
        st.success("✅ Calendario muy equilibrado entre ambas etapas en localía, dificultad y estilo de rivales.")

    # --- TOP KPI COMPARISON CARDS ---
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric(
        "Pts / partido",
        f"{sb['pts_pm']:.2f}",
        f"{sb['pts_pm'] - sa['pts_pm']:+.2f} vs. {sa['pts_pm']:.2f}",
        help="Media de puntos reales por partido en Etapa B comparada con Etapa A.",
    )
    k2.metric(
        "xPts / partido",
        f"{sb['xpts_pm']:.2f}",
        f"{sb['xpts_pm'] - sa['xpts_pm']:+.2f} vs. {sa['xpts_pm']:.2f}",
        help="Puntos esperados (Monte Carlo) por partido en Etapa B frente a Etapa A.",
    )
    k3.metric(
        "NPxGD / partido",
        f"{sb['npxgd_pm']:+.2f}",
        f"{sb['npxgd_pm'] - sa['npxgd_pm']:+.2f} vs. {sa['npxgd_pm']:+.2f}",
        help="Saldo NPxG − NPxGA por partido en Etapa B frente a Etapa A.",
    )
    k4.metric(
        "NPxGA / partido",
        f"{sb['npxga_pm']:.2f}",
        f"{sb['npxga_pm'] - sa['npxga_pm']:+.2f} vs. {sa['npxga_pm']:.2f}",
        delta_color="inverse",
        help="Peligro concedido sin penaltis por partido (negativo en verde = mejora defensiva).",
    )
    k5.metric(
        "Field Tilt %",
        f"{sb['field_tilt']:.1f}%",
        f"{sb['field_tilt'] - sa['field_tilt']:+.1f}% vs. {sa['field_tilt']:.1f}%",
        help="Dominio territorial en campo rival en Etapa B frente a Etapa A.",
    )
    k6.metric(
        "PPDA Proxy",
        f"{sb['ppda_proxy']:.2f}",
        f"{sb['ppda_proxy'] - sa['ppda_proxy']:+.2f} vs. {sa['ppda_proxy']:.2f}",
        delta_color="inverse",
        help="Intensidad defensiva frente a la salida rival (más bajo = presión más intensa).",
    )

    st.divider()

    # --- BLOQUE 1: Timeline con línea divisoria + Tabla de Cambio de Rendimiento y Estilo ---
    col_t1, col_t2 = st.columns([1.3, 1.0])
    with col_t1:
        st.subheader("1. Evolución Partido a Partido (NPxGD) con Corte de Etapa")
        df_plot = df.copy()
        df_plot["etapa"] = np.where(df_plot["round_number"] < split_round, era_a_name, era_b_name)
        df_plot["x_lbl"] = df_plot.apply(
            lambda r: f"J{int(r['round_number'])} ({'C' if r['is_home'] else 'F'})", axis=1
        )
        fig_tl = go.Figure()
        for etapa_lbl, col_hex in ((era_a_name, ERA_A_COLOR), (era_b_name, ERA_B_COLOR)):
            sub_e = df_plot[df_plot["etapa"] == etapa_lbl]
            hover_t = [
                (
                    f"<b>J{int(r.round_number)} vs {r.opp_team_name} ({'Casa' if r.is_home else 'Fuera'})</b><br>"
                    f"Marcador: {int(r.gf)}-{int(r.ga)} ({int(r.pts)} pts | xPts {r.xpts:.2f})<br>"
                    f"NPxG: {r.npxg:.2f} | NPxGA: {r.npxga:.2f} | <b>NPxGD: {r.npxgd:+.2f}</b><br>"
                    f"Rival: {r.opp_archetype} (Rk xPts {int(r.opp_rank_xpts)}º)<br>"
                    f"Forma previa rival (5J): {r.opp_pre_5_pts_pm:.2f} pts/p" if pd.notna(r.opp_pre_5_pts_pm) else
                    f"<b>J{int(r.round_number)} vs {r.opp_team_name}</b><br>NPxGD: {r.npxgd:+.2f} | Rival: {r.opp_archetype}"
                )
                for r in sub_e.itertuples(index=False)
            ]
            fig_tl.add_bar(
                x=sub_e["x_lbl"],
                y=sub_e["npxgd"],
                name=etapa_lbl,
                marker_color=col_hex,
                hovertext=hover_t,
                hoverinfo="text",
            )
        # Vertical cut line right before split_round
        cut_pos = len(df_a) - 0.5
        fig_tl.add_vline(x=cut_pos, line_dash="dash", line_color="#F5B700", line_width=2.0)
        fig_tl.add_annotation(
            x=cut_pos,
            y=1.02,
            yref="paper",
            text=f"Cambio (J{split_round})",
            showarrow=False,
            font=dict(color="#F5B700", size=10),
        )
        fig_tl.add_hline(y=0, line_color="#9FB0CC", line_width=1.0)
        fig_tl.update_layout(
            yaxis_title="NPxGD del partido (Favor − Contra)",
            paper_bgcolor=PLOT_BG,
            plot_bgcolor=PANEL_BG,
            font_color="#F3F6FC",
            height=410,
            margin=dict(l=35, r=20, t=35, b=45),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_tl, use_container_width=True)

    with col_t2:
        st.subheader("2. Perfil de Cambio (Rendimiento, Estilo y Calendario)")
        cmp_rows = [
            ("Rendimiento", "Puntos / partido", sa["pts_pm"], sb["pts_pm"], 2),
            ("Rendimiento", "xPts / partido", sa["xpts_pm"], sb["xpts_pm"], 2),
            ("Rendimiento", "NPxG / partido", sa["npxg_pm"], sb["npxg_pm"], 2),
            ("Rendimiento", "NPxGA / partido", sa["npxga_pm"], sb["npxga_pm"], 2),
            ("Rendimiento", "NPxGD / partido", sa["npxgd_pm"], sb["npxgd_pm"], 2),
            ("Estilo", "Posesión (%)", sa["possession"], sb["possession"], 1),
            ("Estilo", "Field Tilt (%)", sa["field_tilt"], sb["field_tilt"], 1),
            ("Estilo", "PPDA Proxy (↓ = +presión)", sa["ppda_proxy"], sb["ppda_proxy"], 2),
            ("Estilo", "% Balón largo", sa["long_ball_pct"], sb["long_ball_pct"], 1),
            ("Estilo", "xG Jugada abierta / p", sa["open_play_xg_pm"], sb["open_play_xg_pm"], 2),
            ("Estilo", "xG Balón parado / p", sa["set_piece_xg_pm"], sb["set_piece_xg_pm"], 2),
            ("Estilo", "xG Transición / p", sa["fast_break_xg_pm"], sb["fast_break_xg_pm"], 2),
            ("Calendario", "% Partidos en Casa", sa["home_pct"], sb["home_pct"], 1),
            ("Calendario", "Forma rival previa 5J (pts/p)", sa["opp_pre_5_pts_pm"], sb["opp_pre_5_pts_pm"], 2),
            ("Calendario", "NPxGD rival (temporada)", sa["opp_season_npxgd"], sb["opp_season_npxgd"], 2),
            ("Calendario", "% Rivales Top-6 xPts", sa["opp_top6_pct"], sb["opp_top6_pct"], 1),
        ]
        cmp_df = pd.DataFrame(
            [
                {
                    "Bloque": blk,
                    "Métrica": m_lbl,
                    era_a_name: round(va, dec) if pd.notna(va) else None,
                    era_b_name: round(vb, dec) if pd.notna(vb) else None,
                    "Δ (B − A)": round(vb - va, dec) if (pd.notna(va) and pd.notna(vb)) else None,
                }
                for blk, m_lbl, va, vb, dec in cmp_rows
            ]
        )
        st.dataframe(cmp_df, use_container_width=True, hide_index=True, height=410)

    st.divider()

    # --- BLOQUE 2: Estilos de Rivales Enfrentados (Etapa A vs Etapa B) ---
    st.subheader("3. ¿Contra qué estilos de juego se enfrentó en cada etapa?")
    cs1, cs2 = st.columns([1.05, 1.25])

    with cs1:
        st_cats = ["Rivales Posicionales", "Rivales Presión Alta", "Rivales Transición", "Rivales Juego Directo"]
        va_s = [sa["opp_idx_poss"], sa["opp_idx_press"], sa["opp_idx_trans"], sa["opp_idx_direct"]]
        vb_s = [sb["opp_idx_poss"], sb["opp_idx_press"], sb["opp_idx_trans"], sb["opp_idx_direct"]]
        fig_opp_s = go.Figure()
        fig_opp_s.add_bar(name=era_a_name, x=st_cats, y=va_s, marker_color=ERA_A_COLOR, text=[f"{v:.0f}" for v in va_s], textposition="outside")
        fig_opp_s.add_bar(name=era_b_name, x=st_cats, y=vb_s, marker_color=ERA_B_ACCENT, text=[f"{v:.0f}" for v in vb_s], textposition="outside")
        fig_opp_s.add_hline(y=50, line_dash="dot", line_color="#64748B")
        fig_opp_s.update_layout(
            title="Índice medio (0–100) del estilo de los rivales enfrentados",
            barmode="group",
            yaxis=dict(range=[0, 105], title="Índice medio rival (0–100)"),
            paper_bgcolor=PLOT_BG,
            plot_bgcolor=PANEL_BG,
            font_color="#F3F6FC",
            height=350,
            margin=dict(l=30, r=20, t=40, b=30),
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig_opp_s, use_container_width=True)

    with cs2:
        st.markdown("**Detalle de partidos y contexto exacto del rival (momento del partido)**")
        det = df.copy()
        det["Etapa"] = np.where(det["round_number"] < split_round, "A", "B")
        det["Sede"] = np.where(det["is_home"], "Casa", "Fuera")
        det["Marcador"] = det["gf"].astype(int).astype(str) + "-" + det["ga"].astype(int).astype(str)
        det_disp = det[
            [
                "Etapa", "round_number", "Sede", "opp_team_name", "Marcador", "pts", "xpts",
                "npxgd", "field_tilt_pct", "opp_pre_5_pts_pm", "opp_rank_xpts", "opp_archetype",
            ]
        ].rename(
            columns={
                "round_number": "J",
                "opp_team_name": "Rival",
                "pts": "Pts",
                "xpts": "xPts",
                "npxgd": "NPxGD",
                "field_tilt_pct": "FT%",
                "opp_pre_5_pts_pm": "Rival Pts/p (5J prev.)",
                "opp_rank_xpts": "Rk xPts Rival",
                "opp_archetype": "Estilo del Rival",
            }
        )
        for c_r in ("xPts", "NPxGD", "Rival Pts/p (5J prev.)"):
            det_disp[c_r] = det_disp[c_r].round(2)
        det_disp["FT%"] = det_disp["FT%"].round(1)
        st.dataframe(det_disp, use_container_width=True, hide_index=True, height=350)
