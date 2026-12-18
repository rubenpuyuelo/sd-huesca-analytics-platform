"""Build a broadcast-ready 16:9 PowerPoint deck for TV presentation of the SD Huesca analytics model.

Output:
    outputs/SD_Huesca_Analisis_Avanzado_TV.pptx
"""

from __future__ import annotations

import logging
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

from src.config import PROJECT_ROOT
from src.viz.theme import OUTPUTS_VIZ_DIR
from src.viz.tv_deck_charts import TV_CHARTS_DIR, generate_all_tv_charts

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

OUTPUT_PPTX = PROJECT_ROOT / "outputs" / "SD_Huesca_Analisis_Avanzado_TV.pptx"

# Corporate SD Huesca Dark TV Palette
C_BG = RGBColor(0x0B, 0x12, 0x20)
C_PANEL = RGBColor(0x13, 0x1E, 0x33)
C_BORDER = RGBColor(0x28, 0x3B, 0x5C)
C_BLUE = RGBColor(0x00, 0x4D, 0x98)
C_BLUE_BRIGHT = RGBColor(0x2B, 0x7D, 0xE9)
C_GARNET = RGBColor(0xA5, 0x00, 0x44)
C_GARNET_BRIGHT = RGBColor(0xE0, 0x31, 0x6C)
C_GOLD = RGBColor(0xF5, 0xB7, 0x00)
C_GREEN = RGBColor(0x2E, 0xCC, 0x71)
C_RED = RGBColor(0xE7, 0x4C, 0x3C)
C_TEXT = RGBColor(0xF3, 0xF6, 0xFC)
C_SUB = RGBColor(0x9F, 0xB0, 0xCC)
C_MUTED = RGBColor(0x6D, 0x7F, 0x9E)

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


def _new_dark_slide(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank layout
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = C_BG
    return slide


def _add_rect(slide, left, top, width, height, fill_color: RGBColor, border_color: RGBColor | None = None, radius: bool = False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shape.line.color.rgb = border_color
        shape.line.width = Pt(1.0)
    else:
        shape.line.fill.background()
    return shape


def _add_textbox(
    slide,
    left,
    top,
    width,
    height,
    text: str,
    font_size: int = 14,
    bold: bool = False,
    color: RGBColor = C_TEXT,
    align=PP_ALIGN.LEFT,
):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = "Segoe UI"
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = color
    return tb


def _add_header_footer(slide, section_tag: str, title: str, subtitle: str, slide_num: int, total_slides: int) -> None:
    # Top dual accent bar (Blue + Garnet)
    _add_rect(slide, Inches(0), Inches(0), Inches(8.8), Inches(0.09), C_BLUE)
    _add_rect(slide, Inches(8.8), Inches(0), Inches(4.533), Inches(0.09), C_GARNET)

    # Section tag pill
    _add_textbox(slide, Inches(0.55), Inches(0.22), Inches(6.0), Inches(0.28), section_tag.upper(), font_size=10, bold=True, color=C_GOLD)
    # Main title
    _add_textbox(slide, Inches(0.55), Inches(0.46), Inches(12.2), Inches(0.50), title, font_size=24, bold=True, color=C_TEXT)
    # Subtitle
    _add_textbox(slide, Inches(0.55), Inches(0.95), Inches(12.2), Inches(0.36), subtitle, font_size=12.5, bold=False, color=C_SUB)

    # Bottom footer line + text
    _add_rect(slide, Inches(0.55), Inches(7.05), Inches(12.23), Inches(0.015), C_BORDER)
    _add_textbox(
        slide,
        Inches(0.55),
        Inches(7.10),
        Inches(9.5),
        Inches(0.30),
        "SD Huesca — Inteligencia Deportiva & Scouting Avanzado | 1ª Federación Grupo 2 (26/27 · J1–J16) | Datos Opta",
        font_size=9,
        color=C_MUTED,
    )
    _add_textbox(
        slide,
        Inches(11.3),
        Inches(7.10),
        Inches(1.48),
        Inches(0.30),
        f"{slide_num} / {total_slides}",
        font_size=9.5,
        bold=True,
        color=C_SUB,
        align=PP_ALIGN.RIGHT,
    )


def _add_kpi_card(slide, left, top, width, height, label: str, value: str, sub: str, accent: RGBColor = C_BLUE_BRIGHT) -> None:
    _add_rect(slide, left, top, width, height, C_PANEL, border_color=C_BORDER, radius=True)
    _add_rect(slide, left, top, Inches(0.08), height, accent)
    _add_textbox(slide, left + Inches(0.18), top + Inches(0.10), width - Inches(0.25), Inches(0.25), label.upper(), font_size=9.5, bold=True, color=C_SUB)
    _add_textbox(slide, left + Inches(0.18), top + Inches(0.34), width - Inches(0.25), Inches(0.45), value, font_size=22, bold=True, color=C_TEXT)
    _add_textbox(slide, left + Inches(0.18), top + Inches(0.80), width - Inches(0.25), Inches(0.30), sub, font_size=9.5, color=accent)


def _add_bullet_panel(slide, left, top, width, height, heading: str, bullets: list[tuple[str, str]], accent: RGBColor = C_GARNET_BRIGHT) -> None:
    _add_rect(slide, left, top, width, height, C_PANEL, border_color=C_BORDER, radius=True)
    _add_rect(slide, left, top, width, Inches(0.06), accent)
    _add_textbox(slide, left + Inches(0.20), top + Inches(0.16), width - Inches(0.40), Inches(0.35), heading, font_size=14, bold=True, color=C_GOLD)

    tb = slide.shapes.add_textbox(left + Inches(0.20), top + Inches(0.55), width - Inches(0.38), height - Inches(0.65))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, (lead, body) in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(10)
        r1 = p.add_run()
        r1.text = f"▸ {lead} "
        r1.font.name = "Segoe UI"
        r1.font.size = Pt(11.5)
        r1.font.bold = True
        r1.font.color.rgb = C_TEXT

        r2 = p.add_run()
        r2.text = body
        r2.font.name = "Segoe UI"
        r2.font.size = Pt(11.2)
        r2.font.color.rgb = C_SUB


def _add_notes(slide, notes_text: str) -> None:
    slide.notes_slide.notes_text_frame.text = notes_text.strip()


def _add_picture_fit(slide, img_path: Path, left, top, max_w, max_h) -> None:
    """Insert image scaled proportionally to fit cleanly inside (max_w, max_h) centered."""
    from PIL import Image

    with Image.open(img_path) as im:
        w_px, h_px = im.size
    aspect = w_px / h_px
    box_w = float(max_w)
    box_h = float(max_h)
    if box_w / box_h > aspect:
        final_h = box_h
        final_w = final_h * aspect
    else:
        final_w = box_w
        final_h = final_w / aspect

    x = float(left) + (box_w - final_w) / 2.0
    y = float(top) + (box_h - final_h) / 2.0
    slide.shapes.add_picture(str(img_path), int(x), int(y), width=int(final_w), height=int(final_h))


def build_tv_deck(output_path: Path = OUTPUT_PPTX) -> Path:
    """Generate the complete 14-slide TV presentation."""
    charts = generate_all_tv_charts()

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    TOTAL = 14

    # =========================================================================
    # SLIDE 1 — PORTADA DE IMPACTO
    # =========================================================================
    s1 = _new_dark_slide(prs)
    _add_rect(s1, Inches(0), Inches(0), Inches(0.32), SLIDE_H, C_GARNET)
    _add_rect(s1, Inches(0.32), Inches(0), Inches(0.14), SLIDE_H, C_BLUE)

    _add_textbox(s1, Inches(1.1), Inches(1.2), Inches(11.2), Inches(0.4), "INTELIGENCIA DEPORTIVA · MODELO PROPIO DE DATOS OPTA", font_size=13, bold=True, color=C_GOLD)
    _add_textbox(s1, Inches(1.1), Inches(1.75), Inches(11.4), Inches(1.4), "SD HUESCA\nANÁLISIS AVANZADO & SCOUTING", font_size=44, bold=True, color=C_TEXT)
    _add_textbox(
        s1,
        Inches(1.1),
        Inches(3.45),
        Inches(10.8),
        Inches(0.9),
        "Cómo los datos explican el rendimiento real, el modelo de juego, el impacto de cada jugador y el mercado de la Primera Federación (Grupo 2 · Temporada 26/27 · J1–J16)",
        font_size=17,
        color=C_SUB,
    )

    _add_kpi_card(s1, Inches(1.1), Inches(4.85), Inches(2.55), Inches(1.25), "Partidos analizados", "160", "100% del Grupo 2 (J1–J16)", C_BLUE_BRIGHT)
    _add_kpi_card(s1, Inches(3.95), Inches(4.85), Inches(2.55), Inches(1.25), "Eventos de tiro Opta", "4.237", "xG, xGOT y coordenadas exactas", C_GARNET_BRIGHT)
    _add_kpi_card(s1, Inches(6.80), Inches(4.85), Inches(2.55), Inches(1.25), "Jugadores perfilados", "564", "311 cualificados en 6 roles", C_GOLD)
    _add_kpi_card(s1, Inches(9.65), Inches(4.85), Inches(2.55), Inches(1.25), "Simulaciones xPts", "10.000", "Monte Carlo por cada partido", C_GREEN)

    _add_notes(
        s1,
        "APERTURA EN PLATÓ: Hoy no venimos a hablar de sensaciones ni de estadísticas vacías de 'quién tiró más'. "
        "Hemos construido un sistema profesional con los 160 partidos del Grupo 2, 4.237 tiros con coordenadas exactas, 564 jugadores y 10.000 simulaciones por partido "
        "para explicar con rigor qué le pasa exactamente a la SD Huesca y qué potencial tienen los datos en el fútbol actual.",
    )

    # =========================================================================
    # SLIDE 2 — DEL DATO SIMPLE AL DATO AVANZADO
    # =========================================================================
    s2 = _new_dark_slide(prs)
    _add_header_footer(
        s2,
        "1. Pedagogía del dato",
        "¿Por qué los datos clásicos engañan? Del tiro simple al xG",
        "No vale lo mismo disparar desde 28 metros que rematar solo en el área pequeña: la ubicación lo cambia todo",
        2,
        TOTAL,
    )
    _add_picture_fit(s2, charts["simple_vs_xg"], Inches(0.50), Inches(1.45), Inches(8.15), Inches(5.45))
    _add_bullet_panel(
        s2,
        Inches(8.85),
        Inches(1.50),
        Inches(3.95),
        Inches(5.30),
        "Cómo leer este salto",
        [
            ("El fallo del dato clásico:", "Contar solo 'tiros totales' mete en el mismo saco un penalti (79% de gol) y un disparo desde 30 metros (2% de gol)."),
            ("El color revela el truco:", "Los equipos en rojo abusan de tiros desde fuera del área: tiran mucho pero generan poco peligro real (xG)."),
            ("La SD Huesca:", "Promedia 10,9 tiros/p, con 6,6 desde dentro del área (60%), logrando una calidad media sólida (0,113 xG/tiro)."),
            ("Siguiente nivel (xGOT):", "El xG mide la ocasión ANTES de chutar; el xGOT mide la colocación real DEL DISPARO a puerta."),
        ],
        accent=C_GOLD,
    )
    _add_notes(
        s2,
        "PUNTO PARA EL PÚBLICO GENERAL: Muchas veces en retransmisiones decimos 'han tirado 15 veces'. "
        "En este gráfico demostramos con los 20 equipos del Grupo 2 que la clave es DESDE DÓNDE se tira. "
        "Por eso usamos xG (probabilidad de gol según posición) y xGOT (calidad del golpeo a puerta).",
    )

    # =========================================================================
    # SLIDE 3 — POSICIÓN REAL VS MERECIMIENTO (xPts + MAPA EFICIENCIA)
    # =========================================================================
    s3 = _new_dark_slide(prs)
    _add_header_footer(
        s3,
        "2. Radiografía de la Liga",
        "SD Huesca en el Grupo 2: ¿Está donde merece estar?",
        "Comparativa de rendimiento real (21 pts, 12º) frente a rendimiento esperado sin penaltis (NPxG vs. NPxGA)",
        3,
        TOTAL,
    )
    _add_picture_fit(s3, charts["league_efficiency"], Inches(0.50), Inches(1.45), Inches(8.15), Inches(5.45))
    _add_kpi_card(s3, Inches(8.85), Inches(1.50), Inches(1.90), Inches(1.22), "Puntos reales", "21 pts", "12º en Grupo 2", C_BLUE_BRIGHT)
    _add_kpi_card(s3, Inches(10.90), Inches(1.50), Inches(1.90), Inches(1.22), "Puntos esperados", "21,29", "12º en xPts (-0,29)", C_GOLD)
    _add_bullet_panel(
        s3,
        Inches(8.85),
        Inches(2.90),
        Inches(3.95),
        Inches(3.90),
        "Diagnóstico de liga",
        [
            ("Clasificación justa:", "12º en puntos y 12º en xPts. El Huesca no está sufriendo una crisis de 'mala suerte global', sino un techo de generación/concesión."),
            ("La élite del grupo:", "AD Alcorcón (32,3 xPts) y Real Zaragoza (31,5 xPts) dominan el cuadrante superior derecho."),
            ("El gran contraste:", "4º en dominio territorial (Field Tilt 55,5%), pero solo 12º en saldo de áreas (NPxGD -1,61)."),
        ],
        accent=C_GARNET_BRIGHT,
    )
    _add_notes(
        s3,
        "TITULAR DE PLATÓ: La primera gran conclusión del modelo es clara y honesta: el Huesca es 12º con 21 puntos y el modelo de 10.000 simulaciones le da 21,29 xPts (12º). "
        "No es solo mala suerte: el equipo domina el campo (4º en Field Tilt), pero no convierte ese dominio en superioridad en las áreas.",
    )

    # =========================================================================
    # SLIDE 4 — ADN TÁCTICO DE LA SD HUESCA (6 EJES)
    # =========================================================================
    s4 = _new_dark_slide(prs)
    _add_header_footer(
        s4,
        "3. Modelo de juego",
        "¿A qué juega la SD Huesca? ADN Táctico en 6 dimensiones",
        "Clasificación automática de los 20 equipos del Grupo 2 en índices 0–100 frente al líder (Real Zaragoza)",
        4,
        TOTAL,
    )
    _add_picture_fit(s4, charts["playstyle_radar"], Inches(0.55), Inches(1.42), Inches(6.95), Inches(5.48))
    _add_bullet_panel(
        s4,
        Inches(7.75),
        Inches(1.50),
        Inches(5.05),
        Inches(5.30),
        "Arquetipo: Posicional y Presión Alta",
        [
            ("Posicional (85 / 100):", "53,4% de posesión y 55,5% de Field Tilt (4º de la liga). Es un equipo protagonista que instala al rival en su campo."),
            ("Presión Alta (88 / 100):", "Uno de los equipos más intensos tras pérdida de todo el Grupo 2 (PPDA 4,85 global; 2º mejor fuera de casa con 4,40)."),
            ("Debilidad 1 — Balón Parado (25 / 100):", "Muy poca producción ofensiva en estrategia comparada con rivales directos (Zaragoza 85, Cartagena 95, Hércules 100)."),
            ("Debilidad 2 — Solidez Defensiva (45 / 100):", "Concede más ocasiones claras de las que debería un equipo dominador (Castilla 90, Zaragoza 95, Alcorcón 100)."),
            ("Conclusión táctica:", "El Huesca tiene ADN de equipo grande con balón y en presión, pero sin colmillo en estrategia ni candado atrás."),
        ],
        accent=C_BLUE_BRIGHT,
    )
    _add_notes(
        s4,
        "EN PLATÓ: Este radar resume el ADN del Huesca frente al líder y la media de la liga. "
        "Fijaos en el desequilibrio: en Posesión (85) y Presión Alta (88) el Huesca compite con los mejores de la categoría, "
        "pero en Balón Parado (25) y Solidez Defensiva (45) se cae a la zona media-baja.",
    )

    # =========================================================================
    # SLIDE 5 — EVOLUCIÓN TEMPORAL (J1–J16)
    # =========================================================================
    s5 = _new_dark_slide(prs)
    _add_header_footer(
        s5,
        "4. Tendencia de temporada",
        "Evolución J1–J16: Rachas de juego (NPxG) y curva de Puntos vs. xPts",
        "Media móvil de 5 jornadas para eliminar el ruido semanal y detectar exactamente cuándo gira la dinámica",
        5,
        TOTAL,
    )
    _add_picture_fit(s5, OUTPUTS_VIZ_DIR / "trends_huesca.png", Inches(0.45), Inches(1.42), Inches(12.43), Inches(5.52))
    _add_notes(
        s5,
        "EXPLICACIÓN DEL GRÁFICO: Arriba vemos el juego real sin penaltis en ventanas de 5 partidos. "
        "Entre la J5 y la J10 el Huesca vive su mejor tramo (relleno verde: genera más de lo que concede). "
        "A partir de la J11 se invierte la tendencia y aumenta la fragilidad defensiva (línea grana por encima de la azul).",
    )

    # =========================================================================
    # SLIDE 6 — EL ALCORAZ VS FUERA DE CASA POR SITUACIÓN DE TIRO
    # =========================================================================
    s6 = _new_dark_slide(prs)
    _add_header_footer(
        s6,
        "5. Diagnóstico Casa vs. Fuera",
        "Dos equipos distintos: Dominador en El Alcoraz, vulnerable fuera",
        "El desglose por fase de juego explica exactamente dónde se escapan los puntos a domicilio",
        6,
        TOTAL,
    )
    _add_picture_fit(s6, charts["home_away_situations"], Inches(0.50), Inches(1.45), Inches(8.05), Inches(5.40))
    _add_bullet_panel(
        s6,
        Inches(8.75),
        Inches(1.50),
        Inches(4.05),
        Inches(5.30),
        "Las 3 claves del contraste",
        [
            ("En El Alcoraz (+2,39 NPxGD):", "Superior al rival en jugada abierta (+1,48 xG), balón parado (+0,54) y transición (+0,38). Solo le castigan 3 penaltis en contra y la falta de puntería (3 goles de 6,00 xG en jugada abierta)."),
            ("Fuera — Sangría a Balón Parado (-1,46 xG):", "Concede 32 remates y 2,67 xG en estrategia a domicilio frente a solo 1,21 xG generados."),
            ("Fuera — Transiciones (-1,46 xG):", "Al presionar alto lejos de casa (2º en PPDA), expone la espalda: 14 contragolpes rivales concedidos (2,20 xG)."),
            ("Hoja de ruta:", "Ajustar vigilancia tras pérdida y marcajes a balón parado fuera de casa cambiaría por completo la clasificación."),
        ],
        accent=C_GARNET_BRIGHT,
    )
    _add_notes(
        s6,
        "UNO DE LOS GRÁFICOS MÁS POTENTES PARA TV: En casa el Huesca gana las 3 fases del juego abierto. "
        "Fuera de casa pierde casi 3 goles esperados entre balón parado (-1,46) y contragolpes rivales (-1,46). "
        "Aquí el dato no solo describe el problema, le dice al entrenador exactamente qué entrenar el martes.",
    )

    # =========================================================================
    # SLIDE 7 — TRAMOS DE 15' Y GAME STATE
    # =========================================================================
    s7 = _new_dark_slide(prs)
    _add_header_footer(
        s7,
        "6. Gestión de partidos",
        "¿Cuándo se escapan los partidos? El agujero del 31–45+' y el marcador adverso",
        "Análisis minuto a minuto por franjas de 15 minutos y estado del marcador (regla pre-shot)",
        7,
        TOTAL,
    )
    _add_picture_fit(s7, charts["timebands_gamestate"], Inches(0.50), Inches(1.45), Inches(12.33), Inches(4.25))
    _add_kpi_card(s7, Inches(0.55), Inches(5.78), Inches(3.85), Inches(1.12), "Gran arranque (01–30')", "+1,16 NPxGD", "60 tiros a favor vs. 41 en contra", C_GREEN)
    _add_kpi_card(s7, Inches(4.74), Inches(5.78), Inches(3.85), Inches(1.12), "Desconexión 31–45+'", "-2,24 NPxGD", "21 tiros a favor vs. 42 concedidos (¡el doble!)", C_RED)
    _add_kpi_card(s7, Inches(8.93), Inches(5.78), Inches(3.85), Inches(1.12), "Yendo por debajo (Perdiendo)", "-0,54 NPxGD/90", "1,00 NPxG/90 vs. 1,54 NPxGA/90 (3 GF / 7 GC)", C_GOLD)
    _add_notes(
        s7,
        "DATO DEMOSTRABLE AL MINUTO: El Huesca sale enchufadísimo la primera media hora (+1,16 NPxGD), "
        "pero entre el minuto 31 y el descanso sufre un apagón tremendo: concede 42 remates por solo 21 propios (-2,24 NPxGD). "
        "Además, cuando encaja primero y va perdiendo, se desordena y concede 1,54 NPxGA por cada 90 minutos.",
    )

    # =========================================================================
    # SLIDE 8 — MAPAS DE TIROS Y PORTERÍA (xG + xGOT)
    # =========================================================================
    s8 = _new_dark_slide(prs)
    _add_header_footer(
        s8,
        "7. Visualización táctica Opta",
        "Mapa de Tiros y Vista Frontal de Portería — SD Huesca (J1–J16)",
        "Cada remate geolocalizado en el campo (tamaño ∝ xG) y su colocación exacta en la portería (tamaño ∝ xGOT)",
        8,
        TOTAL,
    )
    _add_picture_fit(s8, OUTPUTS_VIZ_DIR / "shotmap_huesca_for.png", Inches(0.45), Inches(1.40), Inches(12.43), Inches(5.55))
    _add_notes(
        s8,
        "VISUALIZACIÓN DE CAMPO + PORTERÍA: A la izquierda vemos desde dónde remata el Huesca (175 tiros, 19,77 xG). "
        "A la derecha vemos la portería frontal: muchos remates se concentran en la zona central/baja donde el portero rival llega cómodo, "
        "lo que explica parte del déficit goleador (17 goles en tiros propios frente a 18,98 xGOT).",
    )

    # =========================================================================
    # SLIDE 9 — EL BOMBAZO DEL xGOT EN LOS DELANTEROS
    # =========================================================================
    s9 = _new_dark_slide(prs)
    _add_header_footer(
        s9,
        "8. Análisis de delanteros",
        "Lo que el xGOT descubre: Diego Collado (mala suerte) vs. Sergi Enrich (precisión)",
        "Separamos el desmarque (NPxG) de la calidad del disparo a puerta (NPxGOT) y el acierto final (Goles)",
        9,
        TOTAL,
    )
    _add_picture_fit(s9, charts["strikers_xgot"], Inches(0.50), Inches(1.45), Inches(8.10), Inches(5.40))
    _add_bullet_panel(
        s9,
        Inches(8.80),
        Inches(1.50),
        Inches(4.00),
        Inches(5.30),
        "El titular que nadie ve sin xGOT",
        [
            ("Déficit conjunto:", "Los 4 delanteros suman 9,95 NPxG pero solo 5 goles sin penalti (-4,95 goles perdidos)."),
            ("Diego Collado (EL HALLAZGO):", "2,27 NPxG → 3,05 NPxGOT (+0,78 de colocación) → 1 gol. Es el ÚNICO punta que mejora sus ocasiones al chutar, pero los porteros rivales le han sacado 2,05 goles cantados."),
            ("Sergi Enrich (EL CONTRASTE):", "1,92 NPxG → 0,55 NPxGOT (-1,37) → 0 goles. De 16 remates solo 3 fueron a puerta: problema de ejecución, no de porteros."),
            ("Cristian Herrera y Juárez:", "Alto volumen de remate (>3,3 tiros/90) y buenas posiciones (NPxG/tiro >0,16), con margen claro de subida."),
        ],
        accent=C_GOLD,
    )
    _add_notes(
        s9,
        "MOMENTO ESTRELLA DEL PROGRAMA: Si miras solo goles, dirías que Collado y Enrich están igual de mal. "
        "El xGOT demuestra que son casos OPUESTOS: Collado coloca sus tiros de maravilla (+0,78) y los porteros le están amargando (-2,05); "
        "Enrich, en cambio, solo mandó 3 de 16 tiros entre palos. Esto cambia decisiones de alineación y confianza en un vestuario.",
    )

    # =========================================================================
    # SLIDE 10 — IMPACTO REAL ON VS OFF (11v11 + MARCADOR NEUTRO)
    # =========================================================================
    s10 = _new_dark_slide(prs)
    _add_header_footer(
        s10,
        "9. Impacto colectivo (True On/Off)",
        "¿Con qué jugadores es mejor el Huesca? Impacto ON vs. OFF en 11v11 y marcador vivo",
        "Reconstrucción exacta minuto a minuto filtrando expulsiones y minutos basura (solo marcador ±1 gol)",
        10,
        TOTAL,
    )
    _add_picture_fit(s10, charts["on_off_neutral"], Inches(0.50), Inches(1.45), Inches(8.15), Inches(5.42))
    _add_bullet_panel(
        s10,
        Inches(8.85),
        Inches(1.50),
        Inches(3.95),
        Inches(5.30),
        "Claves estructurales",
        [
            ("Ander Gorostidi (+0,83 NPxGD/90):", "El ancla absoluta del equipo. Con él en el campo el Huesca concede -0,91 NPxGA/90 menos, ¡incluso enfrentándose a rivales más fuertes!"),
            ("Doble pivote Gorostidi + Sielva:", "En 267 minutos juntos (11v11), el Huesca solo concede 0,46 NPxGA/90 (saldo +0,50/90)."),
            ("Cristian Herrera (+0,58 NPxG/90):", "El mayor acelerador ofensivo del equipo en partido vivo."),
            ("Rigor metodológico:", "Nuestro modelo avisa automáticamente de sesgos de localía, fuerza del rival y estado del marcador."),
        ],
        accent=C_GREEN,
    )
    _add_notes(
        s10,
        "RIGOR PROFESIONAL: Cualquiera puede sacar un plus/minus engañoso. Aquí hemos reconstruido el minuto exacto de cada cambio y expulsión, "
        "aislamos el 11v11 y el marcador neutro (±1 gol), y el resultado es contundente: Ander Gorostidi es la pieza que sostiene defensivamente al Huesca.",
    )

    # =========================================================================
    # SLIDE 11 — PERFILADO INDIVIDUAL (PIZZA PLOT + HEATMAP)
    # =========================================================================
    s11 = _new_dark_slide(prs)
    _add_header_footer(
        s11,
        "10. Perfilado táctico individual",
        "Radiografía de un jugador: Víctor García (Lateral / Carrilero)",
        "Percentiles 0–100 comparados frente a los 57 laterales cualificados del Grupo 2 + Mapa de calor real",
        11,
        TOTAL,
    )
    _add_picture_fit(s11, OUTPUTS_VIZ_DIR / "pizza_victor_garcia_fb.png", Inches(0.45), Inches(1.42), Inches(5.45), Inches(5.52))
    _add_picture_fit(s11, OUTPUTS_VIZ_DIR / "heatmap_victor_garcia_season.png", Inches(6.05), Inches(1.42), Inches(6.83), Inches(5.52))
    _add_notes(
        s11,
        "VISUALIZACIÓN DE JUGADOR: No comparamos a Víctor García con centrales ni delanteros, sino exclusivamente con los otros 57 laterales/carrileros del Grupo 2. "
        "Es P100 en intercepciones ajustadas por posesión, P96 en pases en campo rival y P77 en asistencias esperadas. A la derecha, su mapa de calor real de 1.133 acciones en toda la banda derecha.",
    )

    # =========================================================================
    # SLIDE 12 — SCOUTING INTELIGENTE Y COMPARADOR DE FICHAJES
    # =========================================================================
    s12 = _new_dark_slide(prs)
    _add_header_footer(
        s12,
        "11. Dirección deportiva y mercado",
        "Scouting Inteligente: Detección automática de sustitutos y mejoras",
        "Motor de similitud coseno ponderada por rol táctico: ejemplo real de Víctor García vs. Miguel Cuesta (AD Alcorcón)",
        12,
        TOTAL,
    )
    _add_picture_fit(s12, charts["scouting_pizza"], Inches(0.45), Inches(1.42), Inches(5.65), Inches(5.52))
    _add_bullet_panel(
        s12,
        Inches(6.30),
        Inches(1.50),
        Inches(6.50),
        Inches(5.30),
        "Cómo ahorra meses de trabajo a un club",
        [
            ("Comparación justa por rol:", "El algoritmo estandariza métricas p90 y PAdj dentro de cada rol (GK, CB, FB, DM/CM, AM/W, ST) y busca clones estadísticos en segundos."),
            ("Ejemplo real — Lateral (FB):", "Para Víctor García (6,71 rtg), el modelo detecta a Miguel Cuesta (AD Alcorcón, 88,9% similitud, 6,93 rtg) y Marco Sangalli (Real Zaragoza, 87,0%, 7,04 rtg)."),
            ("Ejemplo real — Mediapunta (AM/W):", "Para Diego Gómez, detecta a Toni Villa (Cartagena, 80,4%, 7,06 rtg) y Joselillo Gaitán (Villarreal B, 79,7%, 7,02 rtg)."),
            ("Clones vs. Mejoras:", "Filtrando por Δ Rating > 0 y minutos mínimos, la dirección deportiva separa sustitutos equivalentes de saltos de calidad inmediatos."),
            ("Escalable a cualquier liga:", "La arquitectura está lista para ingerir LaLiga, Segunda o ligas europeas con el mismo pipeline."),
        ],
        accent=C_BLUE_BRIGHT,
    )
    _add_notes(
        s12,
        "APLICACIÓN PRÁCTICA DE MERCADO: Si mañana se lesiona o se vende a Víctor García, en 1 segundo el sistema nos da los perfiles más parecidos de la categoría "
        "y nos superpone sus dos Pizza Plots para decidir qué fichar.",
    )

    # =========================================================================
    # SLIDE 13 — INFORME PRE-PARTIDO AUTOMÁTICO (EJ. AD ALCORCÓN)
    # =========================================================================
    s13 = _new_dark_slide(prs)
    _add_header_footer(
        s13,
        "12. Preparación del próximo partido",
        "Dossier Pre-Partido Automático: Ejemplo SD Huesca vs. AD Alcorcón",
        "El sistema cruza automáticamente los puntos fuertes del rival (Top-6) contra nuestras debilidades (Bottom-7)",
        13,
        TOTAL,
    )
    _add_kpi_card(s13, Inches(0.55), Inches(1.50), Inches(3.90), Inches(1.30), "Alerta Roja Detectada", "Tramo 31–45+'", "Alcorcón 1º NPxG (7,95) vs. Huesca 16º NPxGA (4,16)", C_RED)
    _add_kpi_card(s13, Inches(4.72), Inches(1.50), Inches(3.90), Inches(1.30), "Perfil del Rival", "1º en xPts (32,3)", "Solidez Defensiva 100/100 | Equilibrado", C_GOLD)
    _add_kpi_card(s13, Inches(8.88), Inches(1.50), Inches(3.90), Inches(1.30), "Claves de Pizarra", "3 amenazas foco", "Selección automática de Top-2 NPxG+xA + Motor", C_BLUE_BRIGHT)

    _add_bullet_panel(
        s13,
        Inches(0.55),
        Inches(3.05),
        Inches(6.00),
        Inches(3.75),
        "Los 3 jugadores más peligrosos (detectados solos)",
        [
            ("1. Esteban Aparicio (ST · 7,37 rtg):", "0,60 NPxG+xA/90 (0,29 NPxG + 0,31 xA). Doble amenaza: remata y asiste."),
            ("2. Davo (ST · 1.374 min):", "0,46 NPxG/90. Rematador puro de área; máxima vigilancia en centros."),
            ("3. Omar Ouhdadi (AM/W · 7,53 rtg):", "Motor de progresión (144,3 m/90) + 0,53 NPxG+xA/90. El desequilibrio del rival."),
        ],
        accent=C_GARNET_BRIGHT,
    )
    _add_bullet_panel(
        s13,
        Inches(6.80),
        Inches(3.05),
        Inches(5.98),
        Inches(3.75),
        "Qué incluye el informe en directo (Streamlit)",
        [
            ("Splits exactos de sede:", "Compara Huesca en El Alcoraz vs. Rival fuera (o viceversa) en un clic."),
            ("Precedente H2H:", "Recupera automáticamente el partido de ida (marcador, xG, xPts y Field Tilt)."),
            ("Mapas de tiros del rival:", "Dónde remata y dónde concede exactamente el rival."),
            ("Comparador de entrenadores:", "Permite partir por cualquier jornada para evaluar cambios de técnico con asteriscos de calendario."),
        ],
        accent=C_GREEN,
    )
    _add_notes(
        s13,
        "PREPARACIÓN SEMANAL: Cada lunes tras la jornada, el programa actualiza los datos en 2 minutos y genera automáticamente el informe del próximo rival: "
        "alertas rojas como el minuto 31–45 contra el Alcorcón, sus mapas de tiros y los 3 jugadores a vigilar con sus Pizza Plots.",
    )

    # =========================================================================
    # SLIDE 14 — CIERRE: ARQUITECTURA Y POTENCIAL PARA TV Y CLUB
    # =========================================================================
    s14 = _new_dark_slide(prs)
    _add_header_footer(
        s14,
        "13. Cierre y demostración en vivo",
        "Una plataforma viva, automatizada y lista para cada jornada",
        "De los datos crudos de partido a gráficos de televisión, scouting y cuadros de mando interactivos en un clic",
        14,
        TOTAL,
    )
    _add_kpi_card(s14, Inches(0.55), Inches(1.55), Inches(2.90), Inches(1.35), "1. Ingesta Incremental", "Playwright + Raw", "Descarga automática tras cada jornada", C_BLUE_BRIGHT)
    _add_kpi_card(s14, Inches(3.66), Inches(1.55), Inches(2.90), Inches(1.35), "2. Base Analítica", "DuckDB + SQL", "160 partidos reconciliados 100%", C_GOLD)
    _add_kpi_card(s14, Inches(6.77), Inches(1.55), Inches(2.90), Inches(1.35), "3. Visualización", "mplsoccer + Plotly", "Gráficos TV, 7 scatters y PyPizzas", C_GARNET_BRIGHT)
    _add_kpi_card(s14, Inches(9.88), Inches(1.55), Inches(2.90), Inches(1.35), "4. App Interactiva", "Streamlit + BI", "7 pestañas listas para directo", C_GREEN)

    _add_bullet_panel(
        s14,
        Inches(0.55),
        Inches(3.20),
        Inches(12.23),
        Inches(3.55),
        "Qué aporta este modelo a un programa de TV de la SD Huesca",
        [
            ("Post-partido inmediato:", "Autopsia del encuentro con curva de Momentum, goles/rojas, mapa de tiros y xPts reales en menos de 5 minutos."),
            ("Sección fija 'Del dato fácil al dato pro':", "Traduce tiros dentro/fuera del área y recuperaciones a xG, xGOT y PAdj para que disfrute toda la audiencia."),
            ("Debates con pruebas objetivas:", "Impacto real ON/OFF por jugador, evolución antes y después de cambios de entrenador con asteriscos de rivales, y scouting de mercado."),
            ("Demo en directo disponible:", "Podemos abrir ahora mismo la aplicación interactiva y consultar cualquier jugador, partido o rival del Grupo 2 en tiempo real."),
        ],
        accent=C_GOLD,
    )
    _add_notes(
        s14,
        "CIERRE EN PLATÓ: Todo esto no es una presentación estática de un día: es una herramienta viva que se actualiza sola cada jornada. "
        "Si queréis, abrimos ahora la app en directo y miramos el jugador, partido o próximo rival que me digáis.",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output_path))
    logger.info("Saved 14-slide TV presentation -> %s (%.1f MB)", output_path, output_path.stat().st_size / (1024 * 1024))
    return output_path


if __name__ == "__main__":
    build_tv_deck()
