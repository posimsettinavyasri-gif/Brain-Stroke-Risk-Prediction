import pandas as pd
import joblib
from utils import preprocess_input

model = joblib.load("saved_model/stroke_risk_model.pkl")

def predict_stroke(data_dict):
    processed = preprocess_input(data_dict)
    prediction = model.predict(processed)[0]
    probability = model.predict_proba(processed)[0][1]
    return prediction, probability

if __name__ == "__main__":
    df = pd.read_csv("saved_model/patients.csv").head(50)

    results = []
    for idx, row in df.iterrows():
        patient_data = row.to_dict()
        risk, prob = predict_stroke(patient_data)
        results.append({
            "Patient": idx+1,
            "Risk": risk,
            "Probability": round(prob*100, 2)
        })
        print(f"Patient {idx+1}: Stroke Risk={risk}, Probability={round(prob*100,2)}%")

    pd.DataFrame(results).to_csv("saved_model/predictions.csv", index=False)
