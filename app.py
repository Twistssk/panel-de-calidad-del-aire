"""Panel de calidad del aire y recomendación de actividad física.

Fuente de datos: Open-Meteo Air Quality API (modelo CAMS de Copernicus).
Ejecutar con: streamlit run app.py
"""

import json

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
import streamlit as st

API_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

CIUDADES = {
    "Santiago": (-33.45, -70.67),
    "Antofagasta": (-23.65, -70.40),
    "La Serena": (-29.90, -71.25),
    "Valparaíso": (-33.05, -71.62),
    "Rancagua": (-34.17, -70.74),
    "Talca": (-35.43, -71.67),
    "Chillán": (-36.61, -72.10),
    "Concepción": (-36.83, -73.05),
    "Temuco": (-38.74, -72.59),
    "Osorno": (-40.57, -73.13),
    "Coyhaique": (-45.57, -72.07),
    "Punta Arenas": (-53.16, -70.91),
}

NIVELES = ["Buena", "Moderada", "Mala", "Muy mala", "Peligrosa"]
COLORES = ["#2e9e5b", "#f2c94c", "#f2994a", "#d9453d", "#7b3294"]

# Límites superiores de cada nivel (µg/m³). Son los valores de 24 horas de la
# guía OMS 2021 (guía, objetivo intermedio 3, 2 y 1), usados aquí como
# referencia orientativa para datos por hora.
LIMITES = {
    "pm2_5": [15.0, 37.5, 50.0, 75.0],
    "pm10": [45.0, 75.0, 100.0, 150.0],
}
NOMBRES = {"pm2_5": "PM2.5", "pm10": "PM10"}

# "ajuste" = cuántos niveles más estricta es la recomendación para el perfil.
PERFILES = {
    "Deportistas urbanos": {
        "ajuste": 0,
        "consejo": "Al hacer ejercicio intenso respiras más aire: prefiere parques "
                   "y evita avenidas con mucho tráfico.",
    },
    "Ciclistas": {
        "ajuste": 0,
        "consejo": "Elige ciclovías alejadas de buses y camiones, y evita la hora punta.",
    },
    "Adultos mayores": {
        "ajuste": 1,
        "consejo": "Prefiere actividad suave, hidrátate y detente si sientes "
                   "fatiga, mareo o falta de aire.",
    },
    "Personas con enfermedades respiratorias": {
        "ajuste": 1,
        "consejo": "Lleva tu inhalador o medicación indicada y sigue el plan que "
                   "acordaste con tu médico.",
    },
}

RECOMENDACIONES = [
    "Puedes realizar tu actividad al aire libre con normalidad.",
    "Puedes salir, pero reduce la intensidad si notas molestias.",
    "Acorta la salida y baja la intensidad. Busca un horario mejor.",
    "Evita el ejercicio al aire libre. Entrena en un lugar interior.",
    "No hagas actividad al aire libre. Permanece en interiores.",
]


@st.cache_data(ttl=1800, show_spinner="Consultando Open-Meteo...")
def obtener_datos(lat, lon, dias_pasados, dias_pronostico):
    """Consulta la API y devuelve (DataFrame por hora, desfase UTC en segundos)."""
    parametros = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "pm2_5,pm10",
        "past_days": dias_pasados,
        "forecast_days": dias_pronostico,
        "timezone": "auto",
    }
    respuesta = requests.get(API_URL, params=parametros, timeout=20)
    respuesta.raise_for_status()
    datos = json.loads(respuesta.text)
    df = pd.DataFrame(datos["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    df[["pm2_5", "pm10"]] = df[["pm2_5", "pm10"]].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["pm2_5", "pm10"]).reset_index(drop=True)
    return df, datos["utc_offset_seconds"]


def indice_nivel(valores, contaminante):
    """Convierte concentraciones en un índice de nivel: 0 (Buena) a 4 (Peligrosa)."""
    return np.searchsorted(LIMITES[contaminante], valores, side="left")


def clasificar(df):
    """Agrega el nivel de cada contaminante y el nivel general (el peor de los dos)."""
    df = df.copy()
    for c in LIMITES:
        df[f"nivel_{c}"] = indice_nivel(df[c].to_numpy(), c)
    df["nivel"] = df[["nivel_pm2_5", "nivel_pm10"]].max(axis=1)
    # Puntaje continuo para ordenar horarios (menor es mejor).
    df["puntaje"] = np.maximum(df["pm2_5"] / LIMITES["pm2_5"][0],
                               df["pm10"] / LIMITES["pm10"][0])
    return df


def mejor_horario(df, duracion):
    """Busca el bloque de horas consecutivas con menor contaminación."""
    mejor = None
    for i in range(len(df) - duracion + 1):
        bloque = df.iloc[i:i + duracion]
        horas = bloque["time"].iloc[-1] - bloque["time"].iloc[0]
        if horas != pd.Timedelta(hours=duracion - 1):
            continue  # hay un salto (otro día u horas sin datos)
        # Primero el peor nivel del bloque y luego el promedio.
        clave = (bloque["nivel"].max(), bloque["puntaje"].mean())
        if mejor is None or clave < mejor[0]:
            mejor = (clave, bloque)
    return None if mejor is None else mejor[1]


def grafico_tendencia(df, contaminante, ahora):
    fig, ax = plt.subplots(figsize=(11, 4))
    limites = [0] + LIMITES[contaminante]
    techo = max(df[contaminante].max() * 1.15, limites[1] * 1.3)
    for i, color in enumerate(COLORES):
        base = limites[i]
        tope = limites[i + 1] if i + 1 < len(limites) else max(techo, base)
        if base < techo:
            ax.axhspan(base, min(tope, techo), color=color, alpha=0.15, label=NIVELES[i])
    ax.plot(df["time"], df[contaminante], color="#1f2937", linewidth=1.8)
    if df["time"].min() <= ahora <= df["time"].max():
        ax.axvline(ahora, color="#2563eb", linestyle="--", label="Ahora")
    ax.set_ylim(0, techo)
    ax.set_ylabel(f"{NOMBRES[contaminante]} (µg/m³)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m\n%H:%M"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=6, frameon=False)
    fig.tight_layout()
    return fig


def grafico_mapa_calor(df, contaminante):
    tabla = df.assign(dia=df["time"].dt.strftime("%m-%d"), hora=df["time"].dt.hour)
    tabla = tabla.pivot_table(index="dia", columns="hora", values=contaminante)
    fig, ax = plt.subplots(figsize=(11, 0.45 * len(tabla) + 1.5))
    sns.heatmap(tabla, cmap="YlOrRd", ax=ax,
                cbar_kws={"label": f"{NOMBRES[contaminante]} (µg/m³)"})
    ax.set_xlabel("Hora del día")
    ax.set_ylabel("Día (mes-día)")
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    return fig


def grafico_perfil_horario(df, contaminante):
    promedio = df.groupby(df["time"].dt.hour)[contaminante].mean()
    colores = [COLORES[i] for i in indice_nivel(promedio.to_numpy(), contaminante)]
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.bar(promedio.index, promedio.to_numpy(), color=colores)
    ax.set_xticks(range(24))
    ax.set_xlabel("Hora del día")
    ax.set_ylabel(f"Promedio {NOMBRES[contaminante]} (µg/m³)")
    fig.tight_layout()
    return fig


def mostrar(fig):
    st.pyplot(fig)
    plt.close(fig)


def main():
    st.set_page_config(page_title="Aire y actividad física", page_icon="🚴", layout="wide")
    st.title("🚴 Panel de calidad del aire y actividad física")
    st.caption("Traduce el material particulado en alertas simples para planificar salidas seguras.")
    st.caption("En el celular, abre el menú de arriba a la izquierda para cambiar ciudad, perfil y horario.")

    # ---------- Controles ----------
    with st.sidebar:
        st.header("Configura tu consulta")
        ciudad = st.selectbox("Ciudad", list(CIUDADES) + ["Otra ubicación"])
        if ciudad == "Otra ubicación":
            lat = st.number_input("Latitud", -90.0, 90.0, -33.45, format="%.4f")
            lon = st.number_input("Longitud", -180.0, 180.0, -70.67, format="%.4f")
        else:
            lat, lon = CIUDADES[ciudad]
        perfil = st.selectbox("¿Quién va a salir?", list(PERFILES))
        dias_pasados = st.slider("Días anteriores", 0, 7, 2)
        dias_pronostico = st.slider("Días de pronóstico", 1, 4, 3)
        rango = st.slider("Horario en que puedes salir", 0, 24, (7, 21), format="%d h")
        duracion = st.slider("Duración de la salida (horas)", 1, 4, 1)

    # ---------- Datos ----------
    try:
        df, desfase = obtener_datos(lat, lon, dias_pasados, dias_pronostico)
    except (requests.RequestException, ValueError, KeyError) as error:
        st.error(f"No se pudieron obtener los datos de Open-Meteo: {error}")
        st.stop()
    if df.empty:
        st.warning("La API no entregó datos para esta ubicación.")
        st.stop()

    df = clasificar(df)
    ahora = (pd.Timestamp.now(tz="UTC").tz_localize(None)
             + pd.Timedelta(seconds=desfase)).floor("h")
    ajuste = PERFILES[perfil]["ajuste"]

    # ---------- Situación actual ----------
    st.subheader(f"Ahora en {ciudad}")
    fila_ahora = df[df["time"] == ahora]
    if fila_ahora.empty:
        st.info("No hay dato para la hora actual.")
    else:
        fila = fila_ahora.iloc[0]
        nivel = int(fila["nivel"])
        col1, col2, col3 = st.columns(3)
        col1.metric("PM2.5 (partículas finas)", f"{fila['pm2_5']:.1f} µg/m³")
        col2.metric("PM10 (partículas gruesas y finas)", f"{fila['pm10']:.1f} µg/m³")
        col3.metric("Calidad del aire", NIVELES[nivel])
        nivel_perfil = min(nivel + ajuste, 4)
        mensaje = (f"**{perfil}:** {RECOMENDACIONES[nivel_perfil]}\n\n"
                   f"{PERFILES[perfil]['consejo']}")
        aviso = [st.success, st.warning, st.warning, st.error, st.error][nivel_perfil]
        aviso(mensaje)

    # ---------- Pestañas ----------
    contaminante = st.radio("Contaminante para los gráficos de Tendencia y Patrones",
                            list(NOMBRES), format_func=NOMBRES.get, horizontal=True)
    tab_plan, tab_tend, tab_patron, tab_datos, tab_info = st.tabs(
        ["🗓️ Planifica tu salida", "📈 Tendencia", "🔥 Patrones horarios",
         "📋 Datos", "ℹ️ Acerca de"])

    with tab_plan:
        inicio, fin = rango
        futuro = df[(df["time"] >= ahora)
                    & (df["time"].dt.hour >= inicio) & (df["time"].dt.hour < fin)]
        if futuro.empty:
            st.info("No hay horas futuras en ese horario. Amplía el rango o los días de pronóstico.")
        for dia, grupo in futuro.groupby(futuro["time"].dt.date):
            bloque = mejor_horario(grupo.reset_index(drop=True), duracion)
            diferencia = (dia - ahora.date()).days
            prefijo = {0: "Hoy ", 1: "Mañana "}.get(diferencia, "")
            etiqueta = f"{prefijo}{dia:%d/%m}"
            if bloque is None:
                st.write(f"**{etiqueta}**: no queda un bloque de {duracion} h en tu horario.")
                continue
            peor = int(bloque["nivel"].max())
            desde = bloque["time"].iloc[0]
            hasta = bloque["time"].iloc[-1] + pd.Timedelta(hours=1)
            st.markdown(
                f"**{etiqueta}** · mejor horario: **{desde:%H:%M} a {hasta:%H:%M}** · "
                f"aire {NIVELES[peor].lower()}  \n"
                f"{RECOMENDACIONES[min(peor + ajuste, 4)]}")

    with tab_tend:
        mostrar(grafico_tendencia(df, contaminante, ahora))
        col1, col2, col3 = st.columns(3)
        valores = df[contaminante].to_numpy()
        col1.metric("Promedio del periodo", f"{np.mean(valores):.1f} µg/m³")
        col2.metric("Máximo", f"{np.max(valores):.1f} µg/m³")
        sobre = np.mean(valores > LIMITES[contaminante][0]) * 100
        col3.metric("Horas sobre el nivel Buena", f"{sobre:.0f} %")

    with tab_patron:
        st.markdown("**Mapa de calor por día y hora**")
        mostrar(grafico_mapa_calor(df, contaminante))
        st.markdown("**Promedio según la hora del día**")
        mostrar(grafico_perfil_horario(df, contaminante))

    with tab_datos:
        elegidos = st.multiselect("Filtrar por nivel de calidad", NIVELES, default=NIVELES)
        tabla = pd.DataFrame({
            "Fecha y hora": df["time"].dt.strftime("%Y-%m-%d %H:%M"),
            "PM2.5 (µg/m³)": df["pm2_5"],
            "PM10 (µg/m³)": df["pm10"],
            "Calidad": [NIVELES[i] for i in df["nivel"]],
        })
        tabla = tabla[tabla["Calidad"].isin(elegidos)]
        st.dataframe(tabla, hide_index=True)
        st.download_button("Descargar CSV", tabla.to_csv(index=False).encode("utf-8-sig"),
                           "calidad_aire.csv", "text/csv")

    with tab_info:
        st.markdown("**Cómo se clasifican los niveles (µg/m³)**")
        st.table(pd.DataFrame({
            "Nivel": NIVELES,
            "PM2.5": ["0 a 15", "más de 15 a 37,5", "más de 37,5 a 50",
                      "más de 50 a 75", "más de 75"],
            "PM10": ["0 a 45", "más de 45 a 75", "más de 75 a 100",
                     "más de 100 a 150", "más de 150"],
        }))
        st.markdown(
            "- Los cortes son los valores de **24 horas** de la guía OMS 2021, aplicados "
            "a datos por hora como orientación. Los nombres de los niveles son propios de esta app.\n"
            "- El nivel general es el peor entre PM2.5 y PM10.\n"
            "- Para adultos mayores y personas con enfermedades respiratorias la "
            "recomendación es un nivel más estricta.\n"
            "- Los datos son **estimaciones de un modelo** (CAMS), no mediciones de "
            "estaciones. Fuera de Europa su resolución es de unos 45 km, así que no "
            "distingue entre comunas o calles cercanas.\n"
            "- No es el índice oficial de Chile ni reemplaza la indicación médica. "
            "Respeta siempre las alertas de la autoridad."
        )

    st.divider()
    st.caption("Datos: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0) · "
               "Copernicus Atmosphere Monitoring Service (CAMS).")


if __name__ == "__main__":
    main()
