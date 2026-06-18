import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
import joblib

def train_model():
    df = pd.read_csv("data/healthcare-dataset-stroke-data.csv")
    df.drop("id", axis=1, inplace=True)

    df = pd.get_dummies(df, drop_first=True)

    X = df.drop("stroke", axis=1)
    y = df["stroke"]

    imputer = SimpleImputer(strategy="mean")
    X_imputed = imputer.fit_transform(X)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X_scaled, y)

    joblib.dump(model, "saved_model/stroke_risk_model.pkl")
    joblib.dump(scaler, "saved_model/scaler.pkl")
    joblib.dump(imputer, "saved_model/imputer.pkl")
    joblib.dump(X.columns.tolist(), "saved_model/feature_names.pkl")

if __name__ == "__main__":
    train_model()
