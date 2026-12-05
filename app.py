"""
Explorador interactivo de fulguraciones solares (GOES + NOAA SRS + RHESSI, 2014).
Lee astro_project.db (generada por notebook2.ipynb) y muestra filtros, indicadores, gráficas
interactivas con su interpretación y una consola SQL de solo lectura.

Ejecutar:   streamlit run app.py
"""
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

DB_PATH = Path(__file__).with_name("astro_project.db")

LETTERS = ["B", "C", "M", "X"]
LETTER_COLOR = {"B": "#8c8c8c", "C": "#4C72B0", "M": "#DD8452", "X": "#C44E52"}
MAG_ORDER = ["alpha", "beta", "beta-gamma", "delta"]
MAG_LABEL = {"alpha": "α", "beta": "β", "beta-gamma": "β-γ", "delta": "δ", "sin región": "sin región"}
MAG_COLOR = {"α": "#4C72B0", "β": "#55A868", "β-γ": "#DD8452", "δ": "#C44E52", "sin región": "#bbbbbb"}

st.set_page_config(page_title="Explorador de fulguraciones solares 2014", page_icon="☀️", layout="wide")


# =============================================================================== datos
def connect_ro():
    '''
    Abre astro_project.db en modo de solo lectura (uri mode=ro): la app nunca modifica la base de datos.
    '''
    return sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)


@st.cache_data
def load_flares():
    '''
    Carga las fulguraciones con los datos de su región (JOIN con active_regions) y su contraparte
    RHESSI principal: la fuente solar confirmada de mayor energía (ROW_NUMBER sobre cada flare_id).
    '''
    sql = """
    WITH rh AS (
        SELECT flare_id, energy_band, energy_lo_kev, peak_cps, peak_time AS rh_peak,
               ROW_NUMBER() OVER (PARTITION BY flare_id ORDER BY energy_lo_kev DESC, peak_cps DESC) AS k
        FROM rhessi_flares
        WHERE solar_confirmed = 1 AND flare_id IS NOT NULL)
    SELECT f.*, a.mag_class, a.mag_class5, a.max_area_mm2, a.hemisphere AS ar_hemisphere,
           rh.energy_band AS rh_band, rh.energy_lo_kev AS rh_emax_kev, rh.peak_cps AS rh_peak_cps,
           (julianday(rh.rh_peak) - julianday(f.peak_time)) * 86400.0 AS rh_dt_s
    FROM flares f
    LEFT JOIN active_regions a ON a.noaa_ar = f.noaa_ar
    LEFT JOIN rh ON rh.flare_id = f.flare_id AND rh.k = 1
    """
    with closing(connect_ro()) as conn:
        df = pd.read_sql(sql, conn, parse_dates=["start_time", "peak_time", "end_time"])
    df["mag"] = df["mag_class"].map(MAG_LABEL).fillna("sin región")
    df["hemisferio"] = np.where(df["hgs_lat"].isna(), "sin posición", np.where(df["hgs_lat"] >= 0, "N", "S"))
    df["con_rhessi"] = df["rh_band"].notna()
    df["fecha"] = df["peak_time"].dt.date
    return df


@st.cache_data
def load_regions():
    '''
    Carga la vista ar_summary (una fila por región) y marca las regiones cuya vida en el disco
    cae entera dentro de la ventana de las fulguraciones (en_ventana).
    '''
    with closing(connect_ro()) as conn:
        ar = pd.read_sql("SELECT * FROM ar_summary", conn, parse_dates=["first_seen", "last_seen"])
        w = dict(conn.execute("SELECT key, value FROM metadata").fetchall())
    t0, t1 = [pd.Timestamp(x.split("(")[0].strip()) for x in w["time_window_utc"].split(" / ")]
    ar["en_ventana"] = (ar["first_seen"] >= t0.normalize()) & (ar["last_seen"] <= t1)
    ar["mag"] = ar["mag_class"].map(MAG_LABEL)
    return ar


@st.cache_data
def load_metadata():
    '''
    Devuelve la tabla metadata como diccionario clave -> valor.
    '''
    with closing(connect_ro()) as conn:
        return dict(conn.execute("SELECT key, value FROM metadata").fetchall())


# =============================================================================== análisis
def fit_power_law(x, lo=1e-6, hi=2e-5, n_min=50):
    '''
    Ley de potencias dN/dF ∝ F^(-alpha) por máxima verosimilitud (Clauset et al. 2009). Prueba como
    F_min cada valor entre lo y hi y elige el de menor distancia de Kolmogorov-Smirnov.
    Devuelve dict(alpha, err, xmin, n) o None si hay menos de n_min datos.
    '''
    x = np.sort(np.asarray(x, dtype=float))
    best = None
    for xmin in np.unique(x[(x >= lo) & (x <= hi)]):
        t = x[x >= xmin]
        if len(t) < n_min:
            break
        a = 1 + len(t) / np.sum(np.log(t / xmin))
        ks = np.max(np.abs(np.arange(1, len(t) + 1) / len(t) - (1 - (t / xmin) ** (1 - a))))
        if best is None or ks < best["ks"]:
            best = {"alpha": a, "err": (a - 1) / np.sqrt(len(t)), "xmin": xmin, "n": len(t), "ks": ks}
    return best


def goes_class_of(flux):
    '''
    Convierte un flujo pico [W m^-2] en la clase GOES (1e-5 -> 'M1.0').
    '''
    for letter, base in [("X", 1e-4), ("M", 1e-5), ("C", 1e-6), ("B", 1e-7), ("A", 1e-8)]:
        if flux >= base:
            return f"{letter}{flux / base:.1f}"
    return "—"


def note(text):
    '''
    Muestra la interpretación de una gráfica en un recuadro discreto debajo de ella.
    '''
    st.caption(text)


def pct(a, b):
    '''
    Porcentaje a/b como texto (o '—' si b es 0).
    '''
    return f"{a / b:.0%}" if b else "—"


# =============================================================================== barra lateral
fl_all, ar_all, meta = load_flares(), load_regions(), load_metadata()

st.sidebar.header("Filtros")
letters = st.sidebar.multiselect("Clase GOES", LETTERS, default=LETTERS)
d0, d1 = fl_all["fecha"].min(), fl_all["fecha"].max()
fechas = st.sidebar.slider("Fecha del pico", min_value=d0, max_value=d1, value=(d0, d1), format="YYYY-MM-DD")
mags = st.sidebar.multiselect("Clase magnética de la región (máxima alcanzada)",
                              [MAG_LABEL[m] for m in MAG_ORDER] + ["sin región"],
                              default=[MAG_LABEL[m] for m in MAG_ORDER] + ["sin región"])
hemis = st.sidebar.multiselect("Hemisferio de la fulguración", ["N", "S", "sin posición"],
                               default=["N", "S", "sin posición"])
solo_pos = st.sidebar.toggle("Solo posiciones verificadas (pos_usable)")
solo_rh = st.sidebar.toggle("Solo con contraparte RHESSI")
solo_completas = st.sidebar.toggle("Regiones: solo las completas en 2014", value=True,
                                   help="Excluye las 12 regiones que cruzan el 1 de enero o el 31 de diciembre: "
                                        "de ellas solo se cuentan sus fulguraciones de 2014.")
st.sidebar.divider()
st.sidebar.markdown(
    f"**Fuentes:** HEK (GOES/SWPC, SSW Latest Events), NOAA SRS, lista de fulguraciones de RHESSI  \n"
    f"**Base de datos:** `{DB_PATH.name}`  \n**Construida:** {meta.get('created_utc', '—')} UTC")

# Aplicar filtros
m = (fl_all["goes_letter"].isin(letters) & fl_all["fecha"].between(*fechas)
     & fl_all["mag"].isin(mags) & fl_all["hemisferio"].isin(hemis))
if solo_pos:
    m &= fl_all["pos_usable"] == 1
if solo_rh:
    m &= fl_all["con_rhessi"]
fl = fl_all[m].copy()

ar = ar_all[ar_all["mag"].isin(mags)].copy()
if solo_completas:
    ar = ar[ar["en_ventana"]]
# Conteos por región recalculados con las fulguraciones filtradas
cnt = fl.groupby("noaa_ar")["goes_letter"].value_counts().unstack(fill_value=0).reindex(columns=LETTERS, fill_value=0)
cnt["n_filtradas"] = cnt.sum(axis=1)
cnt.index = cnt.index.astype("int64")
ar = ar.merge(cnt, left_on="noaa_ar", right_index=True, how="left").fillna({c: 0 for c in LETTERS + ["n_filtradas"]})

# =============================================================================== encabezado
st.title("☀️ Explorador de fulguraciones solares · 2014")
st.caption("Fulguraciones GOES (NOAA/SWPC) con sus regiones activas (NOAA SRS) y contrapartes en rayos X duros "
           "(RHESSI). Astrofísica Computacional, OAN 2026-II · Juan Sebastian Calixto Pernett")

if fl.empty:
    st.warning("Ningún evento cumple los filtros.")
    st.stop()

n_mx = fl["goes_letter"].isin(["M", "X"]).sum()
top = fl.loc[fl["peak_flux_wm2"].idxmax()]
k = st.columns(6, border=True)
k[0].metric("Fulguraciones", f"{len(fl):,}")
k[0].caption(f"{len(fl) / len(fl_all):.0%} de las {len(fl_all):,} de la base")
k[1].metric("Regiones activas", f"{len(ar):,}")
k[1].caption("completas en 2014" if solo_completas else "incluye las que cruzan el año")
k[2].metric("M / X", f"{(fl['goes_letter'] == 'M').sum()} / {(fl['goes_letter'] == 'X').sum()}")
k[2].caption("flujo ≥ 10⁻⁵ / ≥ 10⁻⁴ W m⁻²")
k[3].metric("Más intensa", top["goes_class"])
k[3].caption(f"{top['peak_time']:%Y-%m-%d %H:%M} · AR {'—' if pd.isna(top['noaa_ar']) else int(top['noaa_ar'])}")
k[4].metric("Con RHESSI", pct(fl["con_rhessi"].sum(), len(fl)))
k[4].caption(f"{fl['con_rhessi'].sum():,} con contraparte solar confirmada")
k[5].metric("Duración mediana", f"{fl['duration_min'].median():.0f} min")
k[5].caption("fin − inicio (definición de NOAA)")

tabs = st.tabs(["Resumen", "Fulguraciones", "Regiones activas", "RHESSI", "Correlaciones", "Datos y SQL"])

# =============================================================================== Resumen
with tabs[0]:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Clase magnética de las regiones")
        nm = ar["mag"].value_counts().reindex([MAG_LABEL[x] for x in MAG_ORDER]).dropna()
        fig = px.pie(names=nm.index, values=nm.values, hole=0.45, color=nm.index, color_discrete_map=MAG_COLOR)
        fig.update_traces(textinfo="label+percent", sort=False)
        fig.update_layout(showlegend=False, margin=dict(t=10, b=10))
        st.plotly_chart(fig, width="stretch")
        prod = ((ar["M"] + ar["X"]) > 0).groupby(ar["mag"]).mean()
        note(f"**{nm.get('β', 0):.0f}** de {nm.sum():.0f} regiones son β y **{nm.get('δ', 0):.0f}** llegan a δ "
             f"({pct(nm.get('δ', 0), nm.sum())}). Las δ (umbras de polaridad opuesta dentro de una misma penumbra, "
             f"con campos intensos y cizallados) son una minoría, pero el {pct(prod.get('δ', 0), 1)} de ellas produjo "
             f"al menos una M o X, frente al {pct(prod.get('β', 0), 1)} de las β, como encontraron Sammis et al. (2000).")
    with c2:
        st.subheader("Fulguraciones por clase GOES")
        log_y = st.toggle("Eje y logarítmico", value=True)
        nl = fl["goes_letter"].value_counts().reindex(LETTERS).fillna(0)
        fig = px.bar(x=nl.index, y=nl.values, color=nl.index, color_discrete_map=LETTER_COLOR, text=nl.values,
                     log_y=log_y, labels={"x": "Clase GOES", "y": "Número de fulguraciones"})
        fig.update_layout(showlegend=False, margin=dict(t=10, b=10))
        st.plotly_chart(fig, width="stretch")
        ratio = nl["M"] / nl["X"] if nl["X"] and nl["M"] else np.nan
        note(f"Cada clase es una década de flujo. Para una ley de potencias con índice α, N(M)/N(X) = 10^(α−1): "
             f"aquí N(M)/N(X) = {ratio:.1f}, que corresponde a α ≈ {1 + np.log10(ratio):.2f}. "
             "Las clases A y B están subrepresentadas porque no sobresalen del fondo de rayos X de todo el disco."
             if np.isfinite(ratio) and ratio > 0 else
             "Con los filtros actuales no hay fulguraciones M y X a la vez para estimar α con el cociente M/X.")

    st.subheader("Actividad por rotación de Carrington")
    rot = fl.groupby("carrington_rot")["goes_letter"].value_counts().unstack(fill_value=0).reindex(columns=LETTERS, fill_value=0)
    nuevas = ar_all[ar_all["mag"].isin(mags)].groupby("carrington_rot").size()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    for L in LETTERS:
        fig.add_trace(go.Bar(x=rot.index, y=rot[L], name=f"clase {L}", marker_color=LETTER_COLOR[L]))
    fig.add_trace(go.Scatter(x=nuevas.index, y=nuevas.values, name="regiones nuevas", mode="lines+markers",
                             line=dict(color="black")), secondary_y=True)
    fig.update_layout(barmode="stack", legend=dict(orientation="h", y=1.1), margin=dict(t=30, b=10),
                      xaxis_title="Rotación de Carrington (2145 y 2158 incompletas)")
    fig.update_yaxes(title_text="Fulguraciones por rotación", secondary_y=False)
    fig.update_yaxes(title_text="Regiones activas nuevas", secondary_y=True, rangemode="tozero")
    st.plotly_chart(fig, width="stretch")
    mx_rot = (rot["M"] + rot["X"])
    if len(rot) and mx_rot.sum() > 0:
        r_cr = np.corrcoef(rot.sum(axis=1).reindex(nuevas.index).fillna(0), nuevas)[0, 1] if len(nuevas) > 2 else np.nan
        mx_ar = ar["M"] + ar["X"]
        frac_mx_top = mx_ar.nlargest(5).sum() / max(mx_ar.sum(), 1)
        note(f"Las regiones nuevas por rotación son casi constantes ({nuevas.min()}–{nuevas.max()}), mientras que las M+X "
             f"varían de {mx_rot.min()} a {mx_rot.max()} (máximo en la rotación {mx_rot.idxmax()}). Correlación entre "
             f"regiones nuevas y fulguraciones: r = {r_cr:.2f}. La actividad intensa la dominan pocas regiones grandes: "
             f"las 5 con más fulguraciones M y X concentran el {frac_mx_top:.0%} de las M y X de las regiones. "
             "2014 es el año del máximo del ciclo 24.")

# =============================================================================== Fulguraciones
with tabs[1]:
    st.subheader("Distribución de frecuencia del flujo pico")
    f = fl["peak_flux_wm2"].dropna().to_numpy()
    fit = fit_power_law(f)
    bins = np.logspace(np.log10(f.min()), np.log10(f.max()) + 0.01, 30) if len(f) > 1 else np.array([1e-7, 1e-3])
    h, e = np.histogram(f, bins=bins)
    xc, wd = np.sqrt(e[1:] * e[:-1]), np.diff(e)
    ok = h > 0
    # Escalones: cada bin con fulguraciones es un tramo horizontal que cubre su intervalo de flujo
    sx, sy = [], []
    for i in np.flatnonzero(ok):
        v = h[i] / wd[i]
        if sx and sx[-1] is not None and sx[-1] == e[i]:   # bin contiguo al anterior: une con un tramo vertical
            sx += [e[i], e[i + 1]]; sy += [v, v]
        else:
            sx += [None, e[i], e[i + 1]] if sx else [e[i], e[i + 1]]
            sy += [None, v, v] if sy else [v, v]
    fig = go.Figure(go.Scatter(x=sx, y=sy, mode="lines", line=dict(color="gray", width=1),
                               name="bins (escalones)", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=xc[ok], y=h[ok] / wd[ok], mode="markers", name="2014 (centro del bin, ±√N)",
                             error_y=dict(type="data", array=np.sqrt(h[ok]) / wd[ok]), marker=dict(color="black"),
                             customdata=np.c_[e[:-1][ok], e[1:][ok], h[ok]],
                             hovertemplate="bin %{customdata[0]:.2e}–%{customdata[1]:.2e} W m⁻²<br>"
                                           "N = %{customdata[2]}<br>dN/dF = %{y:.2e}<extra></extra>"))
    if fit:
        xx = np.logspace(np.log10(fit["xmin"]), np.log10(f.max()), 50)
        fig.add_trace(go.Scatter(x=xx, y=fit["n"] * (fit["alpha"] - 1) / fit["xmin"] * (xx / fit["xmin"]) ** -fit["alpha"],
                                 mode="lines", line=dict(color="crimson", width=3),
                                 name=f"α = {fit['alpha']:.2f} ± {fit['err']:.2f} (F ≥ {goes_class_of(fit['xmin'])})"))
        ymax = (h[ok] / wd[ok]).max() * 2
        fig.add_trace(go.Scatter(x=[fit["xmin"], fit["xmin"]], y=[ymax / 1e6, ymax], mode="lines", showlegend=False,
                                 line=dict(color="crimson", dash="dot", width=1), hoverinfo="skip"))
    # En ejes log de plotly el rango se da en log10
    fig.update_layout(xaxis=dict(type="log", range=[np.log10(f.min() / 1.5), np.log10(f.max() * 1.5)]),
                      yaxis_type="log", xaxis_title="Flujo pico 1–8 Å [W m⁻²]",
                      yaxis_title="dN/dF [(W m⁻²)⁻¹]", legend=dict(x=0.6, y=0.95), margin=dict(t=10))
    st.plotly_chart(fig, width="stretch")
    if fit:
        note("Cada escalón es un bin (intervalo de flujo, igual en escala log) y su altura es dN/dF = número de "
             "fulguraciones del bin / ancho del bin en W m⁻²; al pasar el cursor sobre un punto se ven sus bordes y su conteo. "
             f"Por encima de {goes_class_of(fit['xmin'])} ({fit['n']} fulguraciones) el flujo sigue una ley de potencias con "
             f"**α = {fit['alpha']:.2f} ± {fit['err']:.2f}** (máxima verosimilitud). La literatura da α ≈ 2.0–2.2 "
             "(Veronig et al. 2002: 2.11 ± 0.13; Yashiro et al. 2006: 2.16 ± 0.03): una distribución libre de escala, "
             "como la de un sistema en estado crítico autoorganizado. El aplanamiento por debajo del umbral no es físico: "
             "las fulguraciones débiles no sobresalen del fondo de rayos X de todo el disco (incompletitud).")
    else:
        note("Hay menos de 50 fulguraciones por encima de C1 con estos filtros: no se ajusta la ley de potencias.")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Duración vs flujo pico")
        fig = px.scatter(fl, x="peak_flux_wm2", y="duration_min", color="goes_letter", log_x=True, log_y=True,
                         color_discrete_map=LETTER_COLOR, opacity=0.6, hover_data=["goes_class", "peak_time", "noaa_ar"],
                         category_orders={"goes_letter": LETTERS},
                         labels={"peak_flux_wm2": "Flujo pico [W m⁻²]", "duration_min": "Duración [min]",
                                 "goes_letter": "Clase"})
        st.plotly_chart(fig, width="stretch")
        rho = fl["peak_flux_wm2"].corr(fl["duration_min"], method="spearman")
        med = fl.groupby("goes_letter")["duration_min"].median().reindex(LETTERS).dropna()
        note(f"Las fulguraciones más intensas duran más (Spearman ρ = {rho:.2f}; duración mediana "
             + ", ".join(f"{k} {v:.0f} min" for k, v in med.items())
             + "): liberan más energía y calientan más plasma, que tarda más en enfriarse. La dispersión es grande, "
               "y los eventos de varias horas suelen ser eventos de larga duración asociados a eyecciones de masa coronal.")
    with c2:
        st.subheader("Latitud de las fulguraciones en el tiempo")
        fp = fl[fl["pos_usable"] == 1]
        fig = px.scatter(fp, x="peak_time", y="hgs_lat", color="goes_letter", color_discrete_map=LETTER_COLOR,
                         category_orders={"goes_letter": LETTERS},
                         size=np.clip(fp["log10_flux"] + 7.5, 0.3, None), size_max=14, opacity=0.6,
                         hover_data=["goes_class", "noaa_ar"],
                         labels={"peak_time": "Fecha", "hgs_lat": "Latitud heliográfica [°]", "goes_letter": "Clase"})
        fig.add_hline(y=0, line_color="gray")
        st.plotly_chart(fig, width="stretch")
        nN, nS = (fp["hgs_lat"] >= 0).sum(), (fp["hgs_lat"] < 0).sum()
        note(f"Las fulguraciones se concentran en dos bandas de actividad, entre ~5° y ~30° de latitud: son las bandas "
             f"donde emerge el flujo magnético de las manchas en esta fase del ciclo. Con posición verificada: "
             f"{nS} en el sur y {nN} en el norte ({pct(nS, nS + nN)} en el sur): en 2014 el hemisferio sur dominaba la "
             f"actividad. Solo se grafican posiciones con `pos_usable = 1`.")

# =============================================================================== Regiones activas
with tabs[2]:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Área máxima por clase magnética")
        order = [MAG_LABEL[x] for x in MAG_ORDER]
        fig = px.box(ar, x="mag", y="max_area_mm2", color="mag", points="all", log_y=True,
                     category_orders={"mag": order}, color_discrete_map=MAG_COLOR, hover_data=["noaa_ar"],
                     labels={"mag": "Clase de Mount Wilson máxima", "max_area_mm2": "Área máxima de manchas [Mm²]"})
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, width="stretch")
        medianas = ar.groupby("mag")["max_area_mm2"].median().reindex(order).dropna()
        note("Medianas: " + ", ".join(f"{k} {v:.0f} Mm²" for k, v in medianas.items())
             + ". El área crece con la complejidad: las regiones grandes tienen más flujo magnético emergido y más "
               "ocasión de mezclar polaridades, así que tamaño y complejidad van juntos y sus efectos sobre la "
               "productividad no se separan fácilmente. El área es la de las manchas, un indicador indirecto del flujo.")
    with c2:
        st.subheader("Área vs número de fulguraciones")
        d = ar[ar["max_area_mm2"].notna()]
        fig = px.scatter(d, x="max_area_mm2", y="n_filtradas", color="mag", color_discrete_map=MAG_COLOR,
                         category_orders={"mag": order}, hover_data=["noaa_ar", "M", "X"],
                         labels={"max_area_mm2": "Área máxima de manchas [Mm²]",
                                 "n_filtradas": "Fulguraciones (con los filtros)", "mag": "Clase"})
        if len(d) > 2 and d["n_filtradas"].std() > 0:
            b, a0 = np.polyfit(d["max_area_mm2"], d["n_filtradas"], 1)
            r = np.corrcoef(d["max_area_mm2"], d["n_filtradas"])[0, 1]
            rho = d["max_area_mm2"].corr(d["n_filtradas"], method="spearman")
            xx = np.linspace(0, d["max_area_mm2"].max(), 50)
            fig.add_trace(go.Scatter(x=xx, y=a0 + b * xx, mode="lines", line=dict(color="black", dash="dash"),
                                     name=f"ajuste lineal (r = {r:.2f})"))
            res = d["n_filtradas"] - (a0 + b * d["max_area_mm2"])
            res_med = res.groupby(d["mag"]).median()
            st.plotly_chart(fig, width="stretch")
            note(f"El ajuste da ~{b * 1000:.1f} fulguraciones por cada 1000 Mm² (Pearson r = {r:.2f}, Spearman ρ = {rho:.2f}): "
                 "el área de las manchas mide el flujo magnético y, con él, la energía disponible. "
                 + (f"Para un área dada, las δ quedan por encima de la recta (residuo mediano {res_med.get('δ', np.nan):+.1f}, "
                    f"frente a {res_med.get('β', np.nan):+.1f} en las β): la complejidad agrega productividad más allá del tamaño. "
                    if "δ" in res_med and "β" in res_med else "")
                 + "El ajuste lineal está dominado por las pocas regiones grandes.")
        else:
            st.plotly_chart(fig, width="stretch")
            note("No hay suficientes regiones con fulguraciones para ajustar una recta con estos filtros.")

    st.subheader("Regiones más productivas")
    cols = ["noaa_ar", "mag", "mtwilson_max", "mcintosh_at_max", "max_area_mm2", "first_seen", "last_seen",
            "hemisphere", "n_filtradas", "C", "M", "X"]
    st.dataframe(ar.sort_values("n_filtradas", ascending=False)[cols].head(15), width="stretch", hide_index=True,
                 column_config={"max_area_mm2": st.column_config.NumberColumn("área máx [Mm²]", format="%.0f"),
                                "n_filtradas": "fulguraciones", "mag": "clase"})

# =============================================================================== RHESSI
with tabs[3]:
    obs = fl[fl["con_rhessi"]]
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Fracción con emisión ≥ 25 keV por clase")
        t = obs.groupby("goes_letter").agg(n=("rh_emax_kev", "size"), k=("rh_emax_kev", lambda s: (s >= 25).sum()))
        t = t.reindex(LETTERS).dropna()
        t["p"] = t["k"] / t["n"]
        t["err"] = np.sqrt(t["p"] * (1 - t["p"]) / t["n"])
        fig = go.Figure(go.Bar(x=t.index, y=t["p"], error_y=dict(type="data", array=t["err"]),
                               marker_color=[LETTER_COLOR[x] for x in t.index],
                               text=[f"{p:.0%} (n={int(n)})" for p, n in zip(t["p"], t["n"])], textposition="outside"))
        fig.update_layout(yaxis=dict(range=[0, 1.15], title="Fracción con ≥ 25 keV", tickformat=".0%"),
                          xaxis_title="Clase GOES", margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
        note("Entre las fulguraciones observadas por RHESSI, la fracción que llega a ≥ 25 keV crece con la clase: "
             + ", ".join(f"{k} {p:.0%}" for k, p in t["p"].items())
             + ". Por encima de ~25 keV domina el bremsstrahlung no térmico de electrones acelerados. "
               "La banda máxima depende de las cuentas sobre el fondo: en las fulguraciones débiles la emisión no térmica "
               "puede existir sin ser detectable. RHESSI no observaba ~40 % del tiempo (eclipses y SAA).")
    with c2:
        st.subheader("Retraso entre el pico de RHESSI y el de GOES")
        dt = obs.loc[obs["rh_emax_kev"] >= 25, "rh_dt_s"] / 60
        fig = px.histogram(x=dt, nbins=60, range_x=[-20, 10],
                           labels={"x": "Pico RHESSI − pico GOES [min] (≥ 25 keV)", "count": "Fulguraciones"})
        fig.add_vline(x=0, line_color="black")
        if len(dt):
            fig.add_vline(x=dt.median(), line_dash="dash", line_color="crimson",
                          annotation_text=f"mediana {dt.median():.1f} min")
        fig.update_layout(yaxis_title="Fulguraciones", margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
        if len(dt):
            note(f"En el {(dt < 0).mean():.0%} de {len(dt)} fulguraciones el pico de RHESSI precede al de GOES "
                 f"(mediana {dt.median() * 60:.0f} s), en el sentido del efecto Neupert (Neupert 1968): los electrones "
                 "depositan energía primero y el plasma calentado brilla en rayos X blandos después. El catálogo de RHESSI "
                 "no indica en qué banda define el pico (probablemente 6–12 keV, en parte térmica) y GOES da tiempos "
                 "con resolución de 1 min.")

    st.subheader("Tasa pico de RHESSI vs flujo GOES")
    fig = px.scatter(obs, x="peak_flux_wm2", y="rh_peak_cps", color="rh_band", log_x=True, log_y=True, opacity=0.7,
                     category_orders={"rh_band": ["3-6", "6-12", "12-25", "25-50", "50-100", "100-300", "300-800", "800-7000"]},
                     hover_data=["goes_class", "peak_time"],
                     labels={"peak_flux_wm2": "Flujo pico GOES [W m⁻²]", "rh_peak_cps": "Tasa pico RHESSI 6–12 keV [cuentas/s]",
                             "rh_band": "Banda máx. [keV]"})
    st.plotly_chart(fig, width="stretch")
    if len(obs) > 2:
        rho = obs["peak_flux_wm2"].corr(obs["rh_peak_cps"], method="spearman")
        note(f"Las dos medidas de intensidad crecen juntas (Spearman ρ = {rho:.2f}), porque 6–12 keV se solapa con la banda "
             "de GOES. La dispersión viene de que la tasa de RHESSI incluye el fondo, depende de los atenuadores y no está "
             "calibrada; las fulguraciones que llegan a bandas más altas son, en general, las más intensas.")

# =============================================================================== Correlaciones
with tabs[4]:
    st.subheader("Correlaciones entre propiedades de las regiones")
    d = ar[ar["n_filtradas"] > 0].copy()
    if len(d) > 5:
        d["log área"] = np.log10(d["max_area_mm2"])
        d["log manchas"] = np.log10(d["max_numspots"])
        d["días en disco"] = d["n_days_obs"]
        d["|latitud|"] = d["mean_hgs_lat"].abs()
        d["log(1+N fulg.)"] = np.log10(1 + d["n_filtradas"])
        d["log flujo máx."] = np.log10(d["max_flux_wm2"])
        cols = ["log área", "log manchas", "días en disco", "|latitud|", "log(1+N fulg.)", "log flujo máx."]
        cm = d[cols].corr(method="pearson")
        fig = px.imshow(cm, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
        fig.update_layout(coloraxis_colorbar_title="Pearson r", margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
        note(f"Regiones con al menos una fulguración (N = {len(d)}). El tamaño (área, manchas) es lo que más se relaciona "
             f"con la productividad (log área vs log N: r = {cm.loc['log área', 'log(1+N fulg.)']:.2f}). El flujo máximo "
             f"correlaciona más con el número de fulguraciones (r = {cm.loc['log(1+N fulg.)', 'log flujo máx.']:.2f}) que con el área, "
             "en parte por estadística: con una ley de potencias, más fulguraciones dan más probabilidad de una grande. "
             "La latitud no se relaciona con nada. El flujo máximo usa todas las fulguraciones de la región, sin filtros.")
    else:
        note("Hay muy pocas regiones con fulguraciones para calcular correlaciones con estos filtros.")

# =============================================================================== Datos y SQL
with tabs[5]:
    st.subheader("Fulguraciones filtradas")
    show = ["flare_id", "peak_time", "goes_class", "peak_flux_wm2", "duration_min", "noaa_ar", "mag", "hgs_lon",
            "hgs_lat", "pos_ar_check", "rh_band", "rh_dt_s"]
    st.dataframe(fl[show], width="stretch", hide_index=True)
    st.download_button("Descargar CSV", fl[show].to_csv(index=False).encode("utf-8"),
                       file_name="fulguraciones_filtradas.csv", mime="text/csv")

    st.subheader("Consola SQL (solo lectura)")
    ejemplos = {
        "Fulguraciones X con su región": """SELECT f.peak_time, f.goes_class, f.noaa_ar, a.mag_class, a.max_area_mm2
FROM flares f JOIN active_regions a ON a.noaa_ar = f.noaa_ar
WHERE f.goes_letter = 'X' ORDER BY f.peak_flux_wm2 DESC""",
        "Productividad por clase magnética": """SELECT mag_class, COUNT(*) AS n_regiones, AVG(n_flares) AS fulg_por_region,
       SUM(n_m) + SUM(n_x) AS n_mx
FROM ar_summary GROUP BY mag_class ORDER BY AVG(max_area_mm2)""",
        "Fulguraciones por mes": """SELECT strftime('%Y-%m', peak_time) AS mes, COUNT(*) AS n,
       SUM(goes_letter IN ('M','X')) AS n_mx
FROM flares GROUP BY mes ORDER BY mes""",
        "Metadatos": "SELECT * FROM metadata",
    }
    ej = st.selectbox("Ejemplo", list(ejemplos))
    sql = st.text_area("Consulta", ejemplos[ej], height=140)
    if st.button("Ejecutar"):
        if not sql.strip().lower().startswith(("select", "with")):
            st.error("Solo se permiten consultas SELECT o WITH.")
        else:
            try:
                with closing(connect_ro()) as conn:
                    st.dataframe(pd.read_sql(sql, conn), width="stretch", hide_index=True)
            except Exception as err:
                st.error(f"Error de SQL: {err}")
    with st.expander("Esquema de la base de datos"):
        with closing(connect_ro()) as conn:
            for name, sql_def in conn.execute("SELECT name, sql FROM sqlite_master WHERE type IN ('table','view') ORDER BY name"):
                st.code(sql_def, language="sql")
