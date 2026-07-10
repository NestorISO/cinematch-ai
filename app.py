from pathlib import Path

import pandas as pd
import streamlit as st

from src.recommender import CineMatchRecommender

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

st.set_page_config(page_title="CineMatch AI", page_icon="🎬", layout="wide")


@st.cache_resource
def load_model() -> CineMatchRecommender:
    return CineMatchRecommender(
        DATA_DIR / "movies_ficticias.csv",
        DATA_DIR / "ratings_ficticias.csv",
    ).fit()


@st.cache_data
def load_metrics() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "resultados_modelos.csv")


st.title("🎬 CineMatch AI")
st.caption("Demostración académica con datos completamente sintéticos")

try:
    model = load_model()
except Exception as exc:
    st.error(f"No se pudo cargar el recomendador: {exc}")
    st.stop()

with st.sidebar:
    st.header("Información del proyecto")
    st.write("180 películas ficticias")
    st.write("360 usuarios ficticios")
    st.write("18.907 calificaciones sintéticas")
    st.info("Los resultados no representan comportamiento real de usuarios.")

user_tab, new_user_tab, metrics_tab = st.tabs(
    ["Usuario ficticio", "Nuevo usuario", "Resultados de modelos"]
)

with user_tab:
    st.subheader("Recomendaciones según historial ficticio")
    user_id = st.selectbox("Selecciona un usuario", model.available_users(), index=24)
    top_n = st.slider("Cantidad de recomendaciones", 5, 20, 10, key="existing_top_n")

    if st.button("Generar recomendaciones", type="primary"):
        recommendations = model.recommend_for_user(user_id, top_n)
        display = recommendations.rename(
            columns={
                "title": "Película",
                "genres": "Géneros",
                "year": "Año",
                "hybrid_score": "Puntaje híbrido",
                "pred_popularity": "Popularidad",
                "pred_content": "Contenido",
                "pred_svd": "SVD",
            }
        )
        st.dataframe(
            display[["Película", "Géneros", "Año", "Puntaje híbrido", "Popularidad", "Contenido", "SVD"]],
            use_container_width=True,
            hide_index=True,
        )

with new_user_tab:
    st.subheader("Recomendaciones para una persona sin historial")
    selected_genres = st.multiselect(
        "Selecciona tus géneros favoritos",
        model.available_genres(),
        default=["Aventura", "Fantasía"],
    )
    top_n_new = st.slider("Cantidad de recomendaciones", 5, 20, 10, key="new_top_n")

    if st.button("Recomendar por géneros"):
        try:
            recommendations = model.recommend_by_genres(selected_genres, top_n_new)
        except ValueError as exc:
            st.warning(str(exc))
        else:
            display = recommendations.rename(
                columns={
                    "title": "Película",
                    "genres": "Géneros",
                    "year": "Año",
                    "genre_match": "Coincidencia de género",
                    "popularity_score": "Popularidad",
                    "hybrid_score": "Puntaje final",
                }
            )
            st.dataframe(
                display[["Película", "Géneros", "Año", "Coincidencia de género", "Popularidad", "Puntaje final"]],
                use_container_width=True,
                hide_index=True,
            )

with metrics_tab:
    st.subheader("Comparación documentada de los modelos")
    metrics = load_metrics()
    st.dataframe(metrics, use_container_width=True, hide_index=True)
    best = metrics.sort_values("RMSE").iloc[0]
    st.success(
        f"Mejor resultado: {best['Modelo']} — MAE {best['MAE']:.4f}, RMSE {best['RMSE']:.4f}."
    )
    st.write(
        "Modelo híbrido: 35 % popularidad ajustada, 60 % contenido y "
        "5 % filtrado colaborativo SVD."
    )
