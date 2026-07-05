import json
import os
import numpy as np
import pandas as pd


class VectorDatabaseEngine:

    def __init__(self, json_path):
        self.json_path = json_path
        self.df = None

    def load_and_validate_db(self):
        if not os.path.exists(self.json_path):
            raise FileNotFoundError(
                f"Database file not found at: {self.json_path}"
            )

        with open(self.json_path, "r") as file:
            data = json.load(file)

        self.df = pd.DataFrame(data)

        # Structural Guardrail
        vector_lengths = [len(v) for v in self.df["embedding"]]
        if len(set(vector_lengths)) > 1:
            raise ValueError(
                "Critical Error: Vector dimension inconsistency detected!"
            )

        print(
            f"--> Vector Engine: Successfully indexed {len(self.df)} secure profiles.\n"
        )
        return self.df

    @staticmethod
    def cosine_similarity(vec_a, vec_b):
        a = np.array(vec_a)
        b = np.array(vec_b)
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    def semantic_query(self, query_vector, top_k=2):
        if self.df is None:
            raise ValueError("Database must be initialized before searching.")

        scores = []
        for emb in self.df["embedding"]:
            score = self.cosine_similarity(query_vector, emb)
            scores.append(score)

        results_df = self.df.copy()
        results_df["match_score"] = scores

        ranked_results = results_df.sort_values(
            by="match_score", ascending=False
        ).head(top_k)
        return ranked_results


if __name__ == "__main__":
    DB_PATH = "products_db.json"
    engine = VectorDatabaseEngine(DB_PATH)
    db_frame = engine.load_and_validate_db()

    # Query: High-end premium status symbol [Winter, Tech, Summer, Footwear, Luxury]
    premium_user_query = np.array([0.0, 0.1, 0.0, 0.0, 0.98])

    print("--- COMPUTING SEMANTIC ALIGNMENT ---")
    matches = engine.semantic_query(premium_user_query, top_k=2)

    for idx, row in matches.iterrows():
        print(
            f"ID: {row['id']} | Semantic Score: {row['match_score']:.4f} | Product: {row['name']}"
        )