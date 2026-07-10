from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.recommender import CineMatchRecommender


def main() -> None:
    model = CineMatchRecommender(
        ROOT / "data" / "movies_ficticias.csv",
        ROOT / "data" / "ratings_ficticias.csv",
    ).fit()
    result = model.recommend_for_user(25, top_n=5)
    assert len(result) == 5
    assert result["hybrid_score"].is_monotonic_decreasing
    assert result["hybrid_score"].between(1.0, 5.0).all()
    print("Validación correcta.")
    print(result[["title", "genres", "hybrid_score"]].to_string(index=False))


if __name__ == "__main__":
    main()
