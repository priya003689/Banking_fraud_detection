import pandas as pd

def predict_dataframe(bundle, df, threshold=0.5):
    pipeline = bundle["pipeline"]
    probabilities = pipeline.predict_proba(df)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    result = df.copy()
    result["Fraud Probability"] = probabilities
    result["Prediction"] = predictions
    result["Prediction Label"] = result["Prediction"].map({0: "LEGITIMATE", 1: "FRAUD"})
    return result

def predict_single(bundle, values, threshold=0.5):
    df = pd.DataFrame([values])
    result = predict_dataframe(bundle, df, threshold=threshold)
    return float(result.loc[0, "Fraud Probability"]), int(result.loc[0, "Prediction"])
