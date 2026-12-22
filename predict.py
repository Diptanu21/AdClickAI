from pathlib import Path
import joblib

def load_model():
    # Only load a model you trained locally.
    return joblib.load(Path(__file__).resolve().parent / "models/ctr.joblib")

def probability(bundle, index):
    row = bundle["examples"].iloc[[index]].drop(columns="n")
    if bundle["model"] is None:
        return float(bundle["base"])
    x = bundle["encoder"].transform(row)
    return float(bundle["model"].predict_proba(x)[0, 1])

if __name__ == "__main__":
    bundle = load_model()
    print("Most common training profile:", bundle["examples"].iloc[0].to_dict())
    print(f"Estimated click probability: {probability(bundle, 0):.2%}")
