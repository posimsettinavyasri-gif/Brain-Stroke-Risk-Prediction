import joblib
import pandas as pd

def preprocess_input(data_dict):
    scaler = joblib.load("saved_model/scaler.pkl")
    imputer = joblib.load("saved_model/imputer.pkl")
    feature_names = joblib.load("saved_model/feature_names.pkl")

    df = pd.DataFrame([data_dict])
    df = pd.get_dummies(df)

    for col in feature_names:
        if col not in df.columns:
            df[col] = 0

    df = df[feature_names]
    df_imputed = imputer.transform(df)
    df_scaled = scaler.transform(df_imputed)
    return df_scaled
