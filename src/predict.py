import joblib
import pandas as pd
import numpy as np

class DropoutPredictor:
    def __init__(self, model_path="models/best_model.pkl",
                 preprocessor_path="models/preprocessor.pkl"):
        self.model = joblib.load(model_path)
        self.preprocessor = joblib.load(preprocessor_path)

    def predict(self, student_data: dict) -> dict:
        df = pd.DataFrame([student_data])
        X = self.preprocessor.transform(df)

        pred = self.model.predict(X)[0]
        prob = self.model.predict_proba(X)[0]

        risk_score = float(prob[1])
        risk_band = self._get_risk_band(risk_score)

        return {
            "dropout_risk": bool(pred),
            "risk_probability": round(risk_score * 100, 2),
            "risk_band": risk_band,
            "recommended_action": self._get_recommendation(risk_band)
        }

    def predict_batch(self, students: list) -> list:
        df = pd.DataFrame(students)
        X = self.preprocessor.transform(df)
        preds = self.model.predict(X)
        probs = self.model.predict_proba(X)[:, 1]

        return [
            {
                "dropout_risk": bool(p),
                "risk_probability": round(float(pr) * 100, 2),
                "risk_band": self._get_risk_band(pr)
            }
            for p, pr in zip(preds, probs)
        ]

    @staticmethod
    def _get_risk_band(score: float) -> str:
        if score >= 0.7:
            return "HIGH"
        elif score >= 0.4:
            return "MEDIUM"
        return "LOW"

    @staticmethod
    def _get_recommendation(risk_band: str) -> str:
        recommendations = {
            "HIGH": "Immediate advisor intervention recommended within 48 hours.",
            "MEDIUM": "Schedule check-in with academic advisor within 2 weeks.",
            "LOW": "Continue standard monitoring."
        }
        return recommendations.get(risk_band, "Continue standard monitoring.")
