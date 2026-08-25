import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
import joblib
import yaml

class StudentDataPreprocessor:
    def __init__(self, config_path="config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        self.numeric_features = self.config["features"]["numeric"].copy()
        self.categorical_features = self.config["features"]["categorical"].copy()
        self.pipeline = None

    def build_pipeline(self):
        numeric_transformer = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        categorical_transformer = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ])
        self.pipeline = ColumnTransformer([
            ("num", numeric_transformer, self.numeric_features),
            ("cat", categorical_transformer, self.categorical_features)
        ])
        return self.pipeline

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["engagement_score"] = (
            df["attendance_rate"] * 0.5 + df["assignments_submitted_pct"] * 0.5
        )
        df["academic_risk_flag"] = (
            (df["gpa"] < 2.0) | (df["prior_failures"] >= 2)
        ).astype(int)
        df["study_efficiency"] = df["gpa"] / df["study_hours_per_week"].replace(0, np.nan)
        df["study_efficiency"] = df["study_efficiency"].fillna(df["study_efficiency"].median())
        return df

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df = df.drop_duplicates()
        target_col = self.config["data"]["target_column"]
        df = df.dropna(subset=[target_col])
        for col in self.numeric_features:
            if col in df.columns:
                q1, q3 = df[col].quantile([0.25, 0.75])
                iqr = q3 - q1
                df[col] = df[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        return df

    def fit_transform(self, df: pd.DataFrame):
        df = self.clean(df)
        df = self.engineer_features(df)
        self.numeric_features.extend(
            ["engagement_score", "academic_risk_flag", "study_efficiency"]
        )
        self.build_pipeline()
        X = self.pipeline.fit_transform(df[self.numeric_features + self.categorical_features])
        y = df[self.config["data"]["target_column"]]
        return X, y

    def transform(self, df: pd.DataFrame):
        df = self.engineer_features(df)
        return self.pipeline.transform(df[self.numeric_features + self.categorical_features])

    def save(self, path="models/preprocessor.pkl"):
        joblib.dump(self, path)

    @staticmethod
    def load(path="models/preprocessor.pkl"):
        return joblib.load(path)
