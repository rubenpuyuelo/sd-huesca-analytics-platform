"""Interactive Team Playstyles & Tactical Identity view for Streamlit."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import HUESCA_TEAM_ID

PLOT_BG = "#0E1117"
PANEL_BG = "#141B29"

STYLE_AXES: list[tuple[str, str]] = [
    ("idx_possession", "Posesión / Posicional"),
    ("idx_pressing", "Presión Alta"),
    ("idx_transitions", "Transiciones"),
    ("idx_directness", "Juego Directo"),
    ("idx_set_piece", "Balón Parado"),
    ("idx_def_solidity", "Solidez Defensiva"),
]

ARCHETYPE_COLORS: dict[str, str] = {
    "Posicional y Presión Alta": "#2B7DE9",
    "Posicional / Asociativo": "#38BDF8",
    "Vertical y Transiciones": "#F97316",
    "Presión Alta y Verticalidad": "#EC4899",
    "Juego Directo y Estrategia": "#F5B700",
    "Bloque Bajo y Juego Directo": "#A78BFA",
    "Bloque Sólido / Reactivo": "#2ECC71",
    "Equilibrado / Híbrido": "#94A3B8",
}


def render_team_styles_tab(query_df: Callable[[str, list | None], pd.DataFrame]) -> None:
    """Render the interactive Team Playstyles & Tactical Models sub-tab."""
    st.markdown(
        '<div class="tab-intro">'
        "<b>Qué muestra esta sección:</b> clasifica a los <b>20 equipos del Grupo 2</b> según su modelo de juego real en "
        "<b>6 ejes tácticos normalizados (0–100)</b>: Posesión/Posicional, Presión Alta, Transiciones, Juego Directo, Balón Parado y Solidez Defensiva. "
        "Un valor cercano a <b>100</b> indica que el equipo es de los más extremos de la categoría en ese rasgo; cercano a <b>0</b> indica lo opuesto."
        "</div>",
        unsafe_allow_html=True,
    )

    df = query_df("SELECT * FROM v_team_playstyles ORDER BY idx_possession DESC", None)
    if df.empty:
        st.warning("No se encontró la tabla v_team_playstyles. Ejecuta `python run_pipeline.py --skip-scrape`.")
        return

    h_row = df[df["team_id"] == HUESCA_TEAM_ID].iloc[0]

    # Top SD Huesca Tactical DNA Strip
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Arquetipo Huesca", str(h_row["playstyle_archetype"]).split(" ")[0], str(h_row["playstyle_archetype"]), help="Arquetipo táctico asignado automáticamente a la SD Huesca según sus 6 ejes de estilo.")
    k2.metric("Posicional (0–100)", f"{h_row['idx_possession']:.0f}", f"Pos {h_row['possession_avg']:.1f}% | FT {h_row['field_tilt_pct']:.1f}%", help="Índice compuesto de posesión, volumen/precisión de pase y Field Tilt.")
    k3.metric("Presión Alta (0–100)", f"{h_row['idx_pressing']:.0f}", f"PPDA {h_row['ppda_proxy']:.2f}", help="Índice compuesto de PPDA invertido + Field Tilt + recuperaciones + pérdidas provocadas al rival.")
    k4.metric("Transiciones (0–100)", f"{h_row['idx_transitions']:.0f}", f"{h_row['fast_break_xg_pm']:.2f} xG/p trans.", help="Índice compuesto de xG y tiros en contragolpe, peso de las transiciones y conducciones progresivas.")
    k5.metric("Juego Directo (0–100)", f"{h_row['idx_directness']:.0f}", f"Largo {h_row['long_ball_pct']:.1f}% | {h_row['crosses_pm']:.1f} centr.", help="Índice compuesto de % balón largo, centros por partido y proporción de duelos aéreos.")
    k6.metric("Balón Parado (0–100)", f"{h_row['idx_set_piece']:.0f}", f"{h_row['set_piece_xg_pm']:.2f} xG/p BP", help="Índice compuesto de xG a balón parado/partido, cuota sobre xG total y córners/partido.")

    st.divider()

    # --- BLOQUE 1: Mapa de Modelos de Juego (3 planos tácticos) ---
    st.subheader("1. Mapa de Modelos de Juego en Primera Federación Grupo 2")
    plane = st.radio(
        "Elegir plano táctico:",
        [
            "Identidad Base: Posicional vs. Presión Alta",
            "Cómo Atacan: Juego Directo vs. Transiciones",
            "Origen del Peligro: Jugada Abierta vs. Balón Parado (xG/p)",
        ],
        horizontal=True,
    )

    if plane.startswith("Identidad"):
        x_col, y_col = "idx_possession", "idx_pressing"
        x_lbl, y_lbl = "Índice Juego Posicional / Posesión (0–100)", "Índice Presión Alta / Intensidad (0–100)"
        quads = (
            "Posicional + Presión Alta (Dominadores)",
            "Presión Alta / Caos (Sin tanta posesión)",
            "Posicional / Posesión Pausada",
            "Bloque Medio-Bajo / Reactivo",
        )
        x_ref, y_ref = 50.0, 50.0
    elif plane.startswith("Cómo"):
        x_col, y_col = "idx_directness", "idx_transitions"
        x_lbl, y_lbl = "Índice Juego Directo / Centros (0–100)", "Índice Amenaza en Transición (0–100)"
        quads = (
            "Vertical + Directo (Peligro al espacio)",
            "Transiciones Asociativas / Conducción",
            "Juego Directo / Centros / Físico",
            "Ataque Posicional / Elaboración en corto",
        )
        x_ref, y_ref = 50.0, 50.0
    else:
        x_col, y_col = "open_play_xg_pm", "set_piece_xg_pm"
        x_lbl, y_lbl = "xG Jugada Abierta / partido", "xG Balón Parado / partido"
        quads = (
            "Peligro total (Abierto + Estrategia)",
            "Especialistas a Balón Parado",
            "Generadores en Jugada Abierta",
            "Baja producción ofensiva",
        )
        x_ref = float(df[x_col].median())
        y_ref = float(df[y_col].median())

    fig_map = go.Figure()
    for arch, grp in df.groupby("playstyle_archetype"):
        color = ARCHETYPE_COLORS.get(str(arch), "#94A3B8")
        hover_txt = [
            (
                f"<b>{r.team_name}</b> ({r.playstyle_archetype})<br>"
                f"Señas: {r.top_traits}<br>"
                f"Posesión: {r.possession_avg:.1f}% | Field Tilt: {r.field_tilt_pct:.1f}% | PPDA: {r.ppda_proxy:.2f}<br>"
                f"Balón largo: {r.long_ball_pct:.1f}% | Transición xG/p: {r.fast_break_xg_pm:.2f} | BP xG/p: {r.set_piece_xg_pm:.2f}<br>"
                f"Pts: {int(r.pts)} | xPts: {r.xpts:.1f}"
            )
            for r in grp.itertuples(index=False)
        ]
        is_h = grp["team_id"] == HUESCA_TEAM_ID
        line_widths = [3.0 if h else 1.0 for h in is_h]
        line_cols = ["#FFFFFF" if h else "#0E1117" for h in is_h]
        sizes = [22 if h else 15 for h in is_h]

        fig_map.add_trace(
            go.Scatter(
                x=grp[x_col],
                y=grp[y_col],
                mode="markers+text",
                name=str(arch),
                text=grp["team_name"],
                textposition="top center",
                textfont=dict(size=10, color="#F3F6FC"),
                marker=dict(size=sizes, color=color, opacity=0.92, line=dict(color=line_cols, width=line_widths)),
                hovertext=hover_txt,
                hoverinfo="text",
            )
        )

    fig_map.add_vline(x=x_ref, line_dash="dash", line_color="#64748B", line_width=1.2)
    fig_map.add_hline(y=y_ref, line_dash="dash", line_color="#64748B", line_width=1.2)
    q_tr, q_tl, q_br, q_bl = quads
    fig_map.update_layout(
        xaxis=dict(title=x_lbl, gridcolor="#22304A"),
        yaxis=dict(title=y_lbl, gridcolor="#22304A"),
        paper_bgcolor=PLOT_BG,
        plot_bgcolor=PANEL_BG,
        font_color="#F3F6FC",
        height=540,
        margin=dict(l=40, r=25, t=40, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, font=dict(size=10)),
        annotations=[
            dict(x=0.99, y=0.99, xref="paper", yref="paper", text=q_tr, showarrow=False, xanchor="right", yanchor="top", font=dict(size=9.5, color="#2ECC71"), bgcolor="rgba(14,17,23,0.72)", borderpad=4),
            dict(x=0.01, y=0.99, xref="paper", yref="paper", text=q_tl, showarrow=False, xanchor="left", yanchor="top", font=dict(size=9.5, color="#38BDF8"), bgcolor="rgba(14,17,23,0.72)", borderpad=4),
            dict(x=0.99, y=0.01, xref="paper", yref="paper", text=q_br, showarrow=False, xanchor="right", yanchor="bottom", font=dict(size=9.5, color="#F5B700"), bgcolor="rgba(14,17,23,0.72)", borderpad=4),
            dict(x=0.01, y=0.01, xref="paper", yref="paper", text=q_bl, showarrow=False, xanchor="left", yanchor="bottom", font=dict(size=9.5, color="#94A3B8"), bgcolor="rgba(14,17,23,0.72)", borderpad=4),
        ],
    )
    st.plotly_chart(fig_map, use_container_width=True)

    st.divider()

    # --- BLOQUE 2: Radar Comparativo de ADN Táctico (6 ejes) + Equipos Más Similares ---
    st.subheader("2. Comparador de ADN Táctico (6 Ejes 0–100)")
    col_rad, col_sim = st.columns([1.25, 1.0])

    other_teams = df[df["team_id"] != HUESCA_TEAM_ID]["team_name"].tolist()
    with col_rad:
        sel_cmp = st.selectbox("Comparar ADN de la SD Huesca contra:", other_teams, index=0)
        c_row = df[df["team_name"] == sel_cmp].iloc[0]

        cats = [lbl for _, lbl in STYLE_AXES] + [STYLE_AXES[0][1]]
        h_vals = [float(h_row[col]) for col, _ in STYLE_AXES] + [float(h_row[STYLE_AXES[0][0]])]
        c_vals = [float(c_row[col]) for col, _ in STYLE_AXES] + [float(c_row[STYLE_AXES[0][0]])]
        avg_vals = [50.0] * len(cats)

        fig_rad = go.Figure()
        fig_rad.add_trace(
            go.Scatterpolar(
                r=avg_vals,
                theta=cats,
                mode="lines",
                name="Media Grupo 2 (50)",
                line=dict(color="#64748B", dash="dot", width=1.4),
            )
        )
        fig_rad.add_trace(
            go.Scatterpolar(
                r=h_vals,
                theta=cats,
                fill="toself",
                name=f"SD Huesca ({h_row['playstyle_archetype']})",
                line=dict(color="#A50044", width=2.6),
                fillcolor="rgba(165, 0, 68, 0.30)",
            )
        )
        fig_rad.add_trace(
            go.Scatterpolar(
                r=c_vals,
                theta=cats,
                fill="toself",
                name=f"{sel_cmp} ({c_row['playstyle_archetype']})",
                line=dict(color="#F5B700", width=2.4),
                fillcolor="rgba(245, 183, 0, 0.22)",
            )
        )
        fig_rad.update_layout(
            polar=dict(
                bgcolor=PANEL_BG,
                radialaxis=dict(visible=True, range=[0, 100], gridcolor="#263652", tickfont=dict(size=9, color="#9FB0CC")),
                angularaxis=dict(gridcolor="#263652", tickfont=dict(size=10.5, color="#F3F6FC")),
            ),
            paper_bgcolor=PLOT_BG,
            font_color="#F3F6FC",
            height=430,
            margin=dict(l=45, r=45, t=35, b=35),
            legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_rad, use_container_width=True)

    with col_sim:
        st.markdown("**Equipos con Modelo de Juego Más Parecido y Más Opuesto a la SD Huesca**")
        axis_cols = [c for c, _ in STYLE_AXES]
        h_vec = h_row[axis_cols].to_numpy(dtype=float)
        sim_list = []
        for _, r in df[df["team_id"] != HUESCA_TEAM_ID].iterrows():
            v = r[axis_cols].to_numpy(dtype=float)
            dist = float(np.linalg.norm(h_vec - v))
            # Convert Euclidean distance in 6D [0,100] space to intuitive 0..100 similarity
            max_dist = np.sqrt(6 * (100.0 ** 2))
            sim_score = round((1.0 - dist / max_dist) * 100.0, 1)
            sim_list.append(
                {
                    "Equipo": r["team_name"],
                    "Similitud %": sim_score,
                    "Arquetipo": r["playstyle_archetype"],
                    "Señas principales": r["top_traits"],
                }
            )
        sim_df = pd.DataFrame(sim_list).sort_values("Similitud %", ascending=False)
        st.caption("🔵 **Top-4 estilos más parecidos al Huesca:**")
        st.dataframe(sim_df.head(4), use_container_width=True, hide_index=True)
        st.caption("🟠 **Top-4 estilos más opuestos al Huesca:**")
        st.dataframe(sim_df.tail(4).sort_values("Similitud %", ascending=True), use_container_width=True, hide_index=True)

    st.divider()

    # --- BLOQUE 3: Matriz Panorámica (Heatmap) de los 20 Equipos x 6 Ejes ---
    st.subheader("3. Radiografía Completa de los 20 Equipos del Grupo 2 (Heatmap 0–100)")
    hm_df = df.sort_values(["playstyle_archetype", "idx_possession"], ascending=[True, False]).reset_index(drop=True)
    z_mat = hm_df[[c for c, _ in STYLE_AXES]].to_numpy(dtype=float)
    y_labels = [
        f"★ {r.team_name} ({r.playstyle_archetype})" if r.team_id == HUESCA_TEAM_ID else f"{r.team_name} ({r.playstyle_archetype})"
        for r in hm_df.itertuples(index=False)
    ]
    fig_hm = go.Figure(
        data=go.Heatmap(
            z=z_mat,
            x=[lbl for _, lbl in STYLE_AXES],
            y=y_labels,
            colorscale="RdBu",
            zmin=0,
            zmax=100,
            text=np.round(z_mat, 0).astype(int),
            texttemplate="%{text}",
            textfont=dict(size=10),
            colorbar=dict(title="Índice 0–100", thickness=12),
        )
    )
    fig_hm.update_layout(
        paper_bgcolor=PLOT_BG,
        plot_bgcolor=PANEL_BG,
        font_color="#F3F6FC",
        height=640,
        margin=dict(l=20, r=20, t=20, b=30),
        yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig_hm, use_container_width=True)

    with st.expander("ℹ️ Cómo leer los 6 ejes de Estilo de Juego", expanded=False):
        st.markdown(
            """
- **Posesión / Posicional (0–100):** alto = equipos que dominan el balón, encadenan muchos pases precisos e instalan al rival en su campo (*Field Tilt* alto).
- **Presión Alta (0–100):** alto = equipos agresivos tras pérdida (PPDA bajo combinado con *Field Tilt* alto, recuperaciones y pérdidas forzadas al rival).
- **Transiciones (0–100):** alto = equipos letales al contragolpe (alto xG y tiros en `fast-break` + muchas conducciones progresivas).
- **Juego Directo (0–100):** alto = alto `%` de balones largos, muchos centros al área y alto volumen de duelos aéreos.
- **Balón Parado (0–100):** alto = gran producción de xG y volumen de córners/faltas en estrategia.
- **Solidez Defensiva (0–100):** alto = conceden muy poco NPxGA, pocas grandes ocasiones y pocos tiros dentro del área.
"""
        )
