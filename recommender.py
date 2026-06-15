"""Demographic user-based recommender: similar users -> popular products."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = ROOT / "models" / "recommender.joblib"


def _age_years(birthdate: date, reference: date | None = None) -> float:
    ref = reference or date.today()
    return (ref - birthdate).days / 365.25


class DemographicRecommender:
    """Find similar users by demographics and recommend their purchased products."""

    def __init__(
        self,
        n_neighbors: int = 25,
        top_products: int = 10,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.top_products = top_products
        self.users: pd.DataFrame | None = None
        self.transactions: pd.DataFrame | None = None
        self.product_ids: list[int] | None = None
        self._preprocessor: ColumnTransformer | None = None
        self._user_features: np.ndarray | None = None
        self._nn: NearestNeighbors | None = None
        self._user_purchases: dict[int, set[int]] | None = None

    def _build_feature_matrix(self, df: pd.DataFrame) -> np.ndarray:
        df = df.copy()
        df["birthdate"] = pd.to_datetime(df["birthdate"]).dt.date
        df["age"] = df["birthdate"].apply(_age_years)

        if self._preprocessor is None:
            self._preprocessor = ColumnTransformer(
                transformers=[
                    ("cat", OneHotEncoder(handle_unknown="ignore"), ["gender", "city", "country"]),
                    ("num", StandardScaler(), ["age"]),
                ]
            )
            return self._preprocessor.fit_transform(df)

        return self._preprocessor.transform(df)

    def fit(
        self,
        users: pd.DataFrame,
        transactions: pd.DataFrame,
        all_product_ids: list[int] | None = None,
    ) -> "DemographicRecommender":
        self.users = users.reset_index(drop=True)
        self.transactions = transactions
        self.product_ids = all_product_ids or sorted(
            transactions["product_id"].unique().tolist()
        )

        self._user_features = self._build_feature_matrix(self.users)
        n_neighbors = min(self.n_neighbors + 1, len(self.users))
        self._nn = NearestNeighbors(
            metric="cosine",
            algorithm="brute",
            n_neighbors=n_neighbors,
        )
        self._nn.fit(self._user_features)

        self._user_purchases = (
            transactions.groupby("user_id")["product_id"]
            .apply(lambda s: set(s.astype(int).tolist()))
            .to_dict()
        )
        return self

    def recommend(
        self,
        birthdate: date,
        gender: str,
        city: str,
        country: str,
        top_k: int | None = None,
        exclude_product_ids: set[int] | None = None,
    ) -> list[int]:
        if self._nn is None or self.users is None or self._user_purchases is None:
            raise RuntimeError("Model is not trained. Call fit() or load() first.")

        top_k = top_k or self.top_products
        exclude = exclude_product_ids or set()

        query = pd.DataFrame(
            [
                {
                    "birthdate": birthdate,
                    "gender": gender.lower().strip(),
                    "city": city.strip(),
                    "country": country.strip(),
                }
            ]
        )
        query_features = self._build_feature_matrix(query)

        distances, indices = self._nn.kneighbors(query_features)
        neighbor_idx = indices[0]
        neighbor_dist = distances[0]

        # cosine distance -> similarity
        similarities = 1.0 - neighbor_dist

        product_scores: dict[int, float] = {}
        for idx, sim in zip(neighbor_idx, similarities):
            if sim <= 0:
                continue
            user_id = int(self.users.iloc[idx]["user_id"])
            for pid in self._user_purchases.get(user_id, set()):
                if pid in exclude:
                    continue
                product_scores[pid] = product_scores.get(pid, 0.0) + float(sim)

        if not product_scores:
            # fallback: globally popular products
            counts = self.transactions["product_id"].value_counts()
            return [int(p) for p in counts.head(top_k).index if int(p) not in exclude]

        ranked = sorted(product_scores.items(), key=lambda x: (-x[1], x[0]))
        return [pid for pid, _ in ranked[:top_k]]

    def save(self, path: Path | str = DEFAULT_MODEL_PATH) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path | str = DEFAULT_MODEL_PATH) -> "DemographicRecommender":
        return joblib.load(path)


def demographic_similarity_matrix(users: pd.DataFrame) -> np.ndarray:
    """Utility: pairwise similarity for inspection."""
    rec = DemographicRecommender()
    features = rec._build_feature_matrix(users)
    return cosine_similarity(features)
