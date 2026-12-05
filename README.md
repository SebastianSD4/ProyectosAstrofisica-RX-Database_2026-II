# Base de datos de fulguraciones solares en rayos X (2014)

**Juan Sebastian Calixto Pernett** · Astrofísica Computacional, OAN 2026-II · Proyecto 3 (variante de la Opción A)

Pipeline completo de consulta → base de datos → análisis → dashboard sobre las fulguraciones solares de 2014:
las fulguraciones GOES (NOAA/SWPC, vía HEK), sus regiones activas (NOAA Solar Region Summary) y sus
contrapartes en rayos X duros (lista de fulguraciones de RHESSI).

## Contenido

| Archivo | Qué es |
|---|---|
| `notebook.ipynb` | Notebook principal: consulta y limpieza, base de datos, consultas SQL, dashboard, conclusiones |
| `astro_project.db` | Base de datos SQLite generada por el notebook (`flares`, `active_regions`, `ar_daily`, `rhessi_flares`, `metadata` y la vista `ar_summary`) |
| `dashboard.pdf` | Panel con las seis gráficas principales |
| `raw_data.csv` | Fulguraciones GOES después de los cortes de calidad |
| `app.py` | Explorador interactivo de la base de datos (Streamlit) |
| `requirements.txt` | Versiones de los paquetes usados |
| `cache/` | Respuestas guardadas de HEK, el SRS, GOES/XRS y la lista de RHESSI, para ejecutar sin conexión |
| `archivo/` | Versiones anteriores y notas de trabajo |

## Cómo ejecutar

```
python -m pip install -r requirements.txt
```

**Notebook:** abrir `notebook.ipynb` y ejecutar todo (*Restart & Run All*). Con `USE_CACHE = True` usa los datos de
`cache/` y no necesita conexión; con `RESET_DB = True` reconstruye `astro_project.db` desde cero.

**App interactiva:**
```
streamlit run app.py
```
Se abre en `http://localhost:8501`, con filtros, gráficas interactivas con su interpretación y una consola SQL de solo lectura.

## Resultados principales

- 2251 fulguraciones GOES (B 240, C 1788, M 207, X 16) y 319 regiones activas.
- El flujo pico sigue una ley de potencias con α = 2.15 ± 0.04 por encima de C3 (máxima verosimilitud).
- Las regiones δ son el 13 % de las regiones, pero produjeron las 16 fulguraciones X y el 77 % de las M con región.
- El número de fulguraciones de una región crece con su área (r = 0.85).
- La fracción de fulguraciones con emisión ≥ 25 keV en RHESSI crece de 18 % (C) a 87 % (X), y el pico de RHESSI precede
  al de GOES en el 83 % de los casos (mediana −68 s).

## Fuentes

- Heliophysics Event Knowledgebase (HEK): https://www.lmsal.com/hek/
- NOAA/SWPC Solar Region Summary: https://www.swpc.noaa.gov/products/solar-region-summary
- Lista de fulguraciones de RHESSI: https://hesperia.gsfc.nasa.gov/hessidata/dbase/hessi_flare_list.txt
