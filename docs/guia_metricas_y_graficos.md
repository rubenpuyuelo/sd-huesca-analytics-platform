# Guía de Referencia: Tablas, Métricas y Gráficos — SD Huesca (1ª Federación G2 26/27)

Esta guía documenta la arquitectura analítica de `futbol_scouting.duckdb`, la definición exacta de cada métrica y cómo interpretar los gráficos de las 5 pestañas del dashboard de Streamlit (`src/app/dashboard.py`), ilustrada con datos reales de la **SD Huesca (J1–J16, 160 partidos del Grupo 2)**.

---

## 1. Mapa de Tablas y Vistas en DuckDB (`data/db/futbol_scouting.duckdb`)

| Capa | Tabla / Vista | Granularidad | Uso principal |
| :--- | :--- | :--- | :--- |
| **Dimensiones** | `dim_teams_g2`, `dim_players`, `player_tactical_roles` | 1 fila por equipo (20) / jugador (564) | Filtros y clasificación táctica (`GK`, `CB`, `FB`, `DM_CM`, `AM_W`, `ST`). |
| **Hechos base** | `matches`, `team_match_stats`, `player_match_stats`, `shots`, `heatmaps`, `incidents`, `match_momentum` | Partido, evento o punto `(x, y)` | Fuente inmutable normalizada desde `data/raw/`. |
| **Analítica equipo** | `match_xpts`, `v_team_match_wide`, `v_team_season_summary` | Equipo-partido (320) y temporada × split `ALL/HOME/AWAY` (60) | Real vs. esperado, tendencias 5J y rankings del Grupo 2. |
| **Analítica jugador** | `v_player_season_p90`, `v_player_role_percentiles`, `huesca_scouting_similarity` | Jugador (483 totales / 311 cualificados) | Perfilado `p90`/`PAdj`, percentiles por rol y Top-10 similares. |
| **Análisis profundo v2.0** | `player_match_stints`, `v_huesca_on_off_exact`, `v_huesca_on_off_style`, `v_huesca_duo_impact`, `v_huesca_game_state`, `v_huesca_time_bands`, `v_huesca_shot_situations` | Intervalo minuto a minuto / contexto táctico | Impacto real ON/OFF (11v11), parejas, Game State y fases de juego. |

---

## 2. Glosario de Métricas Avanzadas (con ejemplos reales SD Huesca J1–J16)

### A. Volumen y calidad de remate
- **`xG` / `xGA` (Expected Goals a favor / en contra):** probabilidad (0 a 1) de que cada remate acabe en gol según posición, ángulo, parte del cuerpo y situación. Se calcula excluyendo siempre `is_own_goal = TRUE`.
  - *Ejemplo Huesca (J1–J16):* `19,77 xG` vs. `22,17 xGA` (`xGD = -2,40`, 12º del Grupo 2).
- **`NPxG` / `NPxGA` / `NPxGD` (Non-Penalty xG):** igual que xG pero excluyendo penaltis (`situation = 'penalty'`, valor fijo `~0,79` xG). Mide mejor la generación real en juego continuado.
  - *Ejemplo Huesca:* En El Alcoraz tiene **`NPxGD = +2,39`** (10º), pero fuera cae a **`-4,01`** (13º).
- **`xGOT` / `xGOTA` (Expected Goals on Target):** probabilidad de gol *después* de golpear el balón (solo tiros a puerta), incorporando colocación hacia la escuadra o raso.
  - **`GF − xGOT`:** mide la eficacia ofensiva frente a la calidad de las paradas rivales (negativo = los porteros rivales nos pararon más de lo esperado). *Huesca: `-1,98` en J1–J16.*
  - **`xGOTA − GA`:** mide los goles evitados por nuestra portería (positivo = nuestros porteros rinden por encima de la media). *Gianfranco Gazzaniga: `+0,15` goles evitados/90 (P75 entre porteros).*
- **`xPts` (Expected Points — Monte Carlo 10.000 sims):** simula 10.000 veces cada partido lanzando una Bernoulli por cada tiro (`xg`) para obtener `P(Victoria)`, `P(Empate)` y `P(Derrota)` y calcula `xPts = 3·P(V) + 1·P(E)` con semilla fija (`seed=42`).
  - *Ejemplo Huesca:* `21 pts` reales vs. `21,29 xPts` (`12º` en ambos → clasificación fiel al rendimiento).

### B. Territorio y presión
- **`Field Tilt %`:** porcentaje de pases totales en campo rival realizados por un equipo frente al total de ambos equipos (`opp_half_passes_propios / (propios + rival)`). Mide dominio territorial real en último/penúltimo tercio.
  - *Ejemplo Huesca:* **`55,5%` (4º del Grupo 2)**; en casa sube a **`58,6%`**.
- **`PPDA Proxy` (Passes Allowed Per Defensive Action):** `opp_own_half_passes / (total_tackle + interception_won + fouls)`. Cuanto más **bajo**, mayor actividad defensiva frente a la salida rival.
  - *Nota metodológica:* SofaScore en 1 RFEF no publica coordenadas de zona para entradas/intercepciones, por lo que el denominador agrega acciones de todo el campo. Debe leerse siempre junto a `Field Tilt %` y `Posesión %` para no confundir presión alta con volumen defensivo en bloque bajo.

### C. Normalización de jugadores y Scouting
- **`p90`:** normalización por cada 90 minutos jugados (`métrica * 90 / minutes_played`) para comparar titulares y revulsivos en igualdad de condiciones.
- **`is_qualified_sample` (muestra cualificada dinámica):** jugadores con al menos el **30% de los minutos máximos posibles de liga** (`432 min` en J16 → `311` jugadores cualificados en Grupo 2). Los percentiles y la similitud se calculan *exclusivamente* sobre esta muestra.
- **`PAdj` (Possession-Adjusted Defending):** ajusta las acciones defensivas (`total_tackle`, `won_tackle`, `interception_won`, `ball_recovery`, `total_clearance`, `outfielder_block`, `fouls`) al tiempo sin balón del equipo:
  $$\text{Métrica PAdj} = \text{Métrica}_{p90} \times \frac{50}{100 - \text{Posesión Media Ponderada}}$$
  *Ejemplo:* Como el Huesca promedia `53,4%` de posesión, sus defensas tienen menos tiempo sin balón; el factor `50 / 46,6 ≈ 1,073` corrige esa desventaja al compararlos con equipos del `42%` de posesión.
- **`tactical_role` (`GK`, `CB`, `FB`, `DM_CM`, `AM_W`, `ST`):** asignado combinando minutos exactos en *slots* de formación de `lineups.json` (320/320 alineaciones) + perfil Opta para suplentes. Evita comparar un lateral ofensivo (`Víctor García`, `FB`) contra un central puro (`Yann Kembo`, `CB`).
- **Percentiles por rol (`0–100`):** posición relativa del jugador dentro de su `tactical_role` en el Grupo 2. Un `P96` significa que supera al 96% de los jugadores cualificados de su mismo rol.
- **Similitud Coseno ponderada + `Δ Rating / Δ Percentil`:** estandariza las métricas de cada rol a *z-scores* (`[-3.5, 3.5]`), aplica pesos por bloque táctico y calcula la similitud coseno restringida al mismo rol. Combinar `Sim %` alta con `Δ Rating > 0` permite separar **clones** de **mejoras directas** (ej. *Miguel Cuesta*, `88,9%` sim con Víctor García y `+0,22` en rating).

### D. Análisis Profundo v2.0 (On/Off y Contexto)
- **True On/Off minuto a minuto (`11v11` vs. `ALL`):** reconstruye `[min_in, min_out]` exactos desde sustituciones y expulsiones de `incidents` y asigna cada tiro y punto de momentum a ON u OFF. Incluye controles de sesgo (`home_pct_on/off` y `avg_opp_npxgd_on/off`) y filtro de fiabilidad `reliable_sample` (`≥270 min ON` y `≥270 min OFF`).
  - *Ejemplo Huesca (11v11):* **Ander Gorostidi** presenta `Δ NPxGD/90 = +0,854` (con él `0,91` NPxGA/90 vs. `1,69` sin él, incluso ante rivales más fuertes).
- **Estilo On/Off (`≥60 min` vs. `<30 min`):** mide cómo cambia el modelo de juego del equipo (posesión, Field Tilt, PPDA, `% balón largo`, tiros en área y xPts) cuando un jugador es titular habitual vs. suplente/ausente.
- **Game State / Franjas 15' / Situaciones:** descompone el rendimiento según el marcador (`Ganando / Empatando / Perdiendo`), por bloques de 15 minutos y por fase de juego (`Jugada abierta`, `Balón parado`, `Transición`, `Penalti`) en Casa vs. Fuera.

---

## 3. Cómo leer las 5 pestañas de Streamlit (`src/app/dashboard.py`)

1. **🏟️ Visión de Equipo:**
   - *Curva NPxG vs. NPxGA (media móvil 5J):* relleno **verde** = racha donde el Huesca genera más de lo que concede; relleno **rojo** = racha negativa.
   - *Puntos reales vs. xPts:* si la línea blanca (reales) va por debajo de la dorada discontinua (xPts), el equipo está sumando menos de lo merecido.
   - *Scatter NPxG/p vs. NPxGA/p (eje Y invertido):* cuadrante **superior derecho** = élite (mucho ataque, poca concesión); cuadrante **inferior izquierdo** = zona de peligro.
2. **👤 Análisis de Jugador:**
   - *PyPizza por rol:* 3 bloques de color — **Grana** (Ataque/Finalización), **Azul** (Progresión/Pase/Creación) y **Dorado** (Defensa PAdj/Duelos/Portería).
   - *Mapa de calor táctico:* KDE continuo + cuadrícula `6×4` con `%` de actividad y punto blanco de posición media. Siempre ataca de **izquierda a derecha**.
   - *Mapa de tiros + portería:* en el campo el tamaño refleja `xG` (rombos = penaltis); en la vista frontal de portería el tamaño refleja `xGOT` (solo tiros a puerta/palo).
3. **🎯 Scouting & Comparador:**
   - Filtra por minutos mínimos y marca *"Solo mejoras de rating"* para localizar fichajes de rendimiento superior con el mismo perfil táctico.
   - En el *PyPizza* superpuesto: **Azul** = jugador del Huesca; **Dorado** = candidato del Grupo 2.
4. **📊 Centro de Partido:**
   - *Momentum:* área positiva = dominio del local; negativa = dominio del visitante; iconos `⚽` y `🟥` marcan goles y expulsiones sobre el minuto exacto.
   - *Mapa de tiros del partido:* local ataca hacia la derecha, visitante hacia la izquierda; estrellas = goles.
5. **🔬 Análisis Profundo & On/Off:**
   - *Barras divergentes `Δ NPxGD/90`:* verde hacia la derecha = el equipo mejora con el jugador en el campo; rojo hacia la izquierda = empeora. **Revisa siempre las alertas automáticas de localía y fuerza del rival** antes de sacar conclusiones causales.
   - *Sinergias de parejas:* compara directamente las combinaciones de centrales y doble pivote que hayan compartido ≥180 minutos.
   - *Diagnóstico táctico:* identifica en segundos dónde se escapan los partidos (ej. en el Huesca J1–J16: desconexión en el tramo **`31–45+'` con `-2,24` NPxGD**, fragilidad **perdiendo con `-0,54` NPxGD/90**, y problemas **fuera de casa en balón parado `-1,46` xG y transiciones `-1,46` xG**).
