from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import MultiLabelBinarizer


@dataclass(frozen=True)
class HybridWeights:
    """Ponderaciones del modelo híbrido documentado en el informe."""

    popularity: float = 0.35
    content: float = 0.60
    collaborative: float = 0.05

    def validate(self) -> None:
        total = self.popularity + self.content + self.collaborative
        if not np.isclose(total, 1.0):
            raise ValueError(f"Las ponderaciones deben sumar 1.0; suman {total:.4f}.")
        if min(self.popularity, self.content, self.collaborative) < 0:
            raise ValueError("Las ponderaciones no pueden ser negativas.")


class CineMatchRecommender:
    """Recomendador híbrido para el conjunto sintético de CineMatch AI.

    Combina popularidad bayesiana, perfiles de género por usuario y
    filtrado colaborativo mediante descomposición SVD.
    """

    def __init__(
        self,
        movies_path: str | Path,
        ratings_path: str | Path,
        weights: HybridWeights | None = None,
        random_state: int = 77,
    ) -> None:
        self.movies_path = Path(movies_path)
        self.ratings_path = Path(ratings_path)
        self.weights = weights or HybridWeights()
        self.weights.validate()
        self.random_state = random_state
        self._fitted = False

    def fit(self) -> "CineMatchRecommender":
        self.movies = pd.read_csv(self.movies_path)
        self.ratings = pd.read_csv(self.ratings_path)
        self._validate_input()

        self.movies["genres_list"] = self.movies["genres"].fillna("").str.split("|")
        self.mlb = MultiLabelBinarizer()
        genre_matrix = self.mlb.fit_transform(self.movies["genres_list"])
        self.genre_names = list(self.mlb.classes_)
        self.movie_genres = pd.DataFrame(
            genre_matrix,
            index=self.movies["movieId"].astype(int),
            columns=self.genre_names,
            dtype=float,
        )

        self.global_mean = float(self.ratings["rating"].mean())
        self.user_means = self.ratings.groupby("userId")["rating"].mean().to_dict()

        movie_stats = self.ratings.groupby("movieId")["rating"].agg(["mean", "count"])
        threshold = float(movie_stats["count"].quantile(0.60))
        self.popularity_scores = (
            (movie_stats["count"] / (movie_stats["count"] + threshold)) * movie_stats["mean"]
            + (threshold / (movie_stats["count"] + threshold)) * self.global_mean
        ).to_dict()
        self.movie_means = movie_stats["mean"].to_dict()

        self.user_profiles: dict[int, np.ndarray] = {}
        for user_id, group in self.ratings.groupby("userId"):
            user_id = int(user_id)
            vectors = self.movie_genres.loc[group["movieId"].astype(int)].to_numpy()
            centered = group["rating"].to_numpy() - self.user_means[user_id]
            denominator = np.maximum(vectors.sum(axis=0), 1.0)
            self.user_profiles[user_id] = (vectors * centered[:, None]).sum(axis=0) / denominator

        matrix = self.ratings.pivot_table(index="userId", columns="movieId", values="rating")
        row_means = matrix.mean(axis=1)
        centered_matrix = matrix.sub(row_means, axis=0).fillna(0.0)
        max_components = min(36, centered_matrix.shape[0] - 1, centered_matrix.shape[1] - 1)
        if max_components < 2:
            raise ValueError("No hay datos suficientes para entrenar el componente SVD.")
        svd = TruncatedSVD(n_components=max_components, random_state=self.random_state)
        reconstructed = svd.inverse_transform(svd.fit_transform(centered_matrix))
        reconstructed += row_means.to_numpy()[:, None]
        self.collaborative_matrix = pd.DataFrame(
            reconstructed,
            index=matrix.index.astype(int),
            columns=matrix.columns.astype(int),
        )

        self.seen_by_user = {
            int(user_id): set(group["movieId"].astype(int))
            for user_id, group in self.ratings.groupby("userId")
        }
        self._fitted = True
        return self

    def recommend_for_user(self, user_id: int, top_n: int = 10) -> pd.DataFrame:
        self._require_fitted()
        user_id = int(user_id)
        if user_id not in self.user_means:
            raise ValueError(f"El usuario {user_id} no existe en los datos ficticios.")
        if top_n < 1:
            raise ValueError("top_n debe ser mayor que cero.")

        seen = self.seen_by_user.get(user_id, set())
        rows: list[dict[str, object]] = []
        for movie in self.movies.itertuples(index=False):
            movie_id = int(movie.movieId)
            if movie_id in seen:
                continue
            scores = self._scores_for_user_movie(user_id, movie_id)
            rows.append(
                {
                    "movieId": movie_id,
                    "title": movie.title,
                    "year": int(movie.year),
                    "genres": movie.genres,
                    **scores,
                }
            )

        result = pd.DataFrame(rows)
        return result.sort_values("hybrid_score", ascending=False).head(top_n).reset_index(drop=True)

    def recommend_by_genres(self, selected_genres: Iterable[str], top_n: int = 10) -> pd.DataFrame:
        """Recomienda para una persona nueva sin historial de calificaciones."""
        self._require_fitted()
        selected = [genre for genre in selected_genres if genre in self.genre_names]
        if not selected:
            raise ValueError("Selecciona al menos un género válido.")

        preference = np.zeros(len(self.genre_names), dtype=float)
        for genre in selected:
            preference[self.genre_names.index(genre)] = 1.0

        rows: list[dict[str, object]] = []
        for movie in self.movies.itertuples(index=False):
            movie_id = int(movie.movieId)
            vector = self.movie_genres.loc[movie_id].to_numpy()
            overlap = float(np.dot(preference, vector) / max(preference.sum(), 1.0))
            popularity = float(self.popularity_scores.get(movie_id, self.global_mean))
            popularity_norm = float(np.clip((popularity - 1.0) / 4.0, 0.0, 1.0))
            score_01 = 0.75 * overlap + 0.25 * popularity_norm
            rows.append(
                {
                    "movieId": movie_id,
                    "title": movie.title,
                    "year": int(movie.year),
                    "genres": movie.genres,
                    "genre_match": round(overlap, 4),
                    "popularity_score": round(popularity, 4),
                    "hybrid_score": round(1.0 + 4.0 * score_01, 4),
                }
            )

        result = pd.DataFrame(rows)
        return result.sort_values("hybrid_score", ascending=False).head(top_n).reset_index(drop=True)

    def available_users(self) -> list[int]:
        self._require_fitted()
        return sorted(int(value) for value in self.user_means)

    def available_genres(self) -> list[str]:
        self._require_fitted()
        return sorted(self.genre_names)

    def _scores_for_user_movie(self, user_id: int, movie_id: int) -> dict[str, float]:
        popularity = float(self.popularity_scores.get(movie_id, self.global_mean))

        profile = self.user_profiles.get(user_id, np.zeros(len(self.genre_names)))
        vector = self.movie_genres.loc[movie_id].to_numpy()
        content_effect = float(np.dot(profile, vector) / max(vector.sum(), 1.0))
        content = float(np.clip(self.user_means[user_id] + content_effect, 1.0, 5.0))

        if user_id in self.collaborative_matrix.index and movie_id in self.collaborative_matrix.columns:
            collaborative = float(self.collaborative_matrix.loc[user_id, movie_id])
        else:
            collaborative = float(self.movie_means.get(movie_id, self.global_mean))
        collaborative = float(np.clip(collaborative, 1.0, 5.0))

        hybrid = (
            self.weights.popularity * popularity
            + self.weights.content * content
            + self.weights.collaborative * collaborative
        )
        return {
            "pred_popularity": round(popularity, 4),
            "pred_content": round(content, 4),
            "pred_svd": round(collaborative, 4),
            "hybrid_score": round(float(np.clip(hybrid, 1.0, 5.0)), 4),
        }

    def _validate_input(self) -> None:
        movie_columns = {"movieId", "title", "year", "genres"}
        rating_columns = {"userId", "movieId", "rating", "timestamp"}
        missing_movies = movie_columns.difference(self.movies.columns)
        missing_ratings = rating_columns.difference(self.ratings.columns)
        if missing_movies:
            raise ValueError(f"Faltan columnas en películas: {sorted(missing_movies)}")
        if missing_ratings:
            raise ValueError(f"Faltan columnas en calificaciones: {sorted(missing_ratings)}")
        if self.movies["movieId"].duplicated().any():
            raise ValueError("movieId debe ser único en el archivo de películas.")
        invalid = self.ratings.loc[~self.ratings["rating"].between(1.0, 5.0)]
        if not invalid.empty:
            raise ValueError("Las calificaciones deben estar entre 1.0 y 5.0.")

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Primero debes ejecutar fit().")
