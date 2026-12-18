# Guía de Conexión y Modelado en Power BI (`futbol_scouting`)

Esta guía describe cómo conectar **Power BI Desktop** a los archivos Parquet exportados por `run_pipeline.py` en `data/exports/parquet/`, configurar el **esquema estrella**, crear las **medidas DAX** clave y estructurar las páginas del informe `.pbix`.

---

## 1. Conexión a `data/exports/parquet/`

1. En Power BI Desktop: **Inicio → Obtener datos → Carpeta** (o **Parquet** archivo por archivo) apuntando a:
   `C:\src\BFSDH\data\exports\parquet\`
2. Importa las siguientes tablas/vistas del esquema estrella:
   - **Dimensiones:**
     - `dim_teams_g2.parquet` *(los 20 equipos del Grupo 2)*
     - `dim_players.parquet` *(maestro de jugadores)*
     - `player_tactical_roles.parquet` *(rol táctico `GK / CB / FB / DM_CM / AM_W / ST`)*
   - **Hechos y agregados analíticos:**
     - `matches.parquet` *(160 partidos J1–J16)*
     - `shots.parquet` *(4.237 tiros con `xg`, `xgot`, `x`, `y`, `is_own_goal`, `situation`)*
     - `v_team_match_wide.parquet` *(320 filas equipo-partido con xPts, Field Tilt, PPDA proxy y medias móviles 5J)*
     - `v_team_season_summary.parquet` *(60 filas = 20 equipos × `ALL` / `HOME` / `AWAY` + rankings)*
     - `v_player_season_p90.parquet` *(483 jugadores con `p90`, `PAdj` y `is_qualified_sample`)*
     - `v_player_role_percentiles.parquet` *(311 jugadores cualificados con percentiles por `tactical_role`)*
     - `huesca_scouting_similarity.parquet` *(Top-10 jugadores más similares del Grupo 2 para cada jugador cualificado del Huesca)*

> [!TIP]
> Cuando ejecutes `python run_pipeline.py` tras una nueva jornada, solo tendrás que pulsar **Actualizar** en Power BI Desktop para refrescar todo el `.pbix` automáticamente.

---

## 2. Esquema Estrella y Relaciones

Configura las relaciones en la **Vista de Modelo** con cardinalidad **Uno a varios (`1:*`)** y dirección de filtro **Única**:

| Tabla origen (`1`) | Columna clave | Tabla destino (`*`) | Columna clave | Estado |
| :--- | :--- | :--- | :--- | :--- |
| `dim_teams_g2` | `team_id` | `v_team_match_wide` | `team_id` | Activa |
| `dim_teams_g2` | `team_id` | `v_team_season_summary` | `team_id` | Activa |
| `dim_teams_g2` | `team_id` | `v_player_season_p90` | `team_id` | Activa |
| `dim_teams_g2` | `team_id` | `shots` | `team_id` | Activa |
| `dim_players` | `player_id` | `player_tactical_roles` | `player_id` | Activa (`1:1`) |
| `dim_players` | `player_id` | `v_player_season_p90` | `player_id` | Activa (`1:1`) |
| `dim_players` | `player_id` | `v_player_role_percentiles` | `player_id` | Activa (`1:1`) |
| `dim_players` | `player_id` | `shots` | `player_id` | Activa |
| `matches` | `match_id` | `v_team_match_wide` | `match_id` | Activa |
| `matches` | `match_id` | `shots` | `match_id` | Activa |
| `dim_players` | `player_id` | `huesca_scouting_similarity` | `source_player_id` | Activa |
| `dim_players` | `player_id` | `huesca_scouting_similarity` | `similar_player_id` | **Inactiva** *(usar con `USERELATIONSHIP` si necesitas atributos del candidato)* |

---

## 3. Medidas DAX listas para copiar y pegar

Crea una tabla vacía `_Medidas` (Inicio → Especificar datos) para centralizar todas las medidas:

### A. Rendimiento de Equipo (Real vs. Esperado)

```dax
Puntos = SUM(v_team_match_wide[pts])

xPts = SUM(v_team_match_wide[xpts])

Pts vs xPts = [Puntos] - [xPts]

Goles Favor = SUM(v_team_match_wide[gf])

Goles Contra = SUM(v_team_match_wide[ga])

xG = SUM(v_team_match_wide[xg])

xGA = SUM(v_team_match_wide[xga])

xGD = [xG] - [xGA]

NPxG = SUM(v_team_match_wide[npxg])

NPxGA = SUM(v_team_match_wide[npxga])

NPxGD = [NPxG] - [NPxGA]

NPxG por Partido = DIVIDE([NPxG], COUNTROWS(v_team_match_wide))

NPxGA por Partido = DIVIDE([NPxGA], COUNTROWS(v_team_match_wide))

Field Tilt % =
DIVIDE(
    SUM(v_team_match_wide[opp_half_passes]),
    SUM(v_team_match_wide[opp_half_passes]) + SUM(v_team_match_wide[opp_opp_half_passes])
) * 100

PPDA Proxy =
DIVIDE(
    SUM(v_team_match_wide[opp_own_half_passes]),
    SUM(v_team_match_wide[total_tackle]) + SUM(v_team_match_wide[interception_won]) + SUM(v_team_match_wide[fouls])
)

Eficacia Ofensiva (GF - xGOT) =
SUM(v_team_match_wide[shot_goals]) - SUM(v_team_match_wide[xgot])

Goles Evitados Porteria (xGOTA - GA) =
SUM(v_team_match_wide[xgota]) - SUM(v_team_match_wide[shot_goals_against])
```

### B. Tiros (excluyendo goles en propia puerta)

```dax
Tiros Validos =
CALCULATE(
    COUNTROWS(shots),
    shots[is_own_goal] = FALSE()
)

xG por Tiro =
DIVIDE(
    CALCULATE(SUM(shots[xg]), shots[is_own_goal] = FALSE()),
    [Tiros Validos]
)

Goles Sin Penalti =
CALCULATE(
    COUNTROWS(shots),
    shots[is_own_goal] = FALSE(),
    shots[is_goal] = TRUE(),
    shots[situation] <> "penalty"
)
```

### C. Scouting y Comparativa de Jugadores

```dax
Jugadores Cualificados =
CALCULATE(
    COUNTROWS(v_player_season_p90),
    v_player_season_p90[is_qualified_sample] = TRUE()
)

Media Rating Rol =
AVERAGE(v_player_role_percentiles[avg_rating])

Delta Rating vs Huesca =
VAR RefRating = SELECTEDVALUE(v_player_role_percentiles[avg_rating])
RETURN
    AVERAGE(huesca_scouting_similarity[similar_avg_rating]) - RefRating
```

---

## 4. Propuesta de Layout de Páginas para el `.pbix`

1. **Página 1 — Resumen SD Huesca & Liga (Grupo 2):**
   - Tarjetas KPI superiores: `Puntos`, `xPts`, `NPxGD`, `Field Tilt %`, `PPDA Proxy`.
   - Segmentador rápido de localía (`ALL / HOME / AWAY`) y rango de jornadas (`round_number`).
   - Dispersión `NPxG por Partido` vs. `NPxGA por Partido` (eje Y invertido) con formato condicional destacando a la SD Huesca (`#004D98` / `#F5B700`).
   - Tabla de clasificación avanzada ordenada por `rank_xpts`.
2. **Página 2 — Evolución por Jornada y Tiros:**
   - Gráfico de líneas con `rolling_5_npxg` vs. `rolling_5_npxga` por `round_number`.
   - Curva acumulada de `Puntos` vs. `xPts`.
   - Imagen dinámica o embebida de `outputs/viz/shotmap_huesca_for.png` y `shotmap_huesca_against.png` (o dispersión nativa sobre `shots[x]` / `shots[y]`).
3. **Página 3 — Perfilado de Plantilla (`p90` + `PAdj`):**
   - Segmentadores: `Equipo` (por defecto `Huesca`), `tactical_role`, `is_qualified_sample = TRUE`.
   - Matriz de plantilla con barras de datos condicionales en `pct_npxg_p90`, `pct_xa_p90`, `pct_total_progression_p90`, `pct_won_tackle_padj_p90`, `pct_interception_won_padj_p90` y `pct_ball_recovery_padj_p90`.
   - Dispersión por rol (ej. `NPxG/90` vs. `xA/90` para `AM_W`/`ST`, o `Progresión/90` vs. `Intercepciones PAdj` para `CB`/`FB`/`DM_CM`).
4. **Página 4 — Radar de Scouting (Sustitutos y Mejoras en Grupo 2):**
   - Segmentador de jugador de referencia del Huesca (`source_player_name`) + filtro de minutos mínimos (`similar_minutes >= 432`).
   - Tabla Top-10 de `huesca_scouting_similarity` con formato condicional verde/rojo en `Delta Rating vs Huesca` para distinguir clones de mejoras inmediatas.
