"""Run from the project folder with python train.py or python train.py --inspect."""
from pathlib import Path
import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
FEATURES = ["banner_pos", "site_category", "app_category", "device_type",
            "device_conn_type", "C1", "C15", "C16"]


def load():
    path = ROOT / "data/ad_clicks.csv"
    if not path.exists():
        raise SystemExit(f"Place your downloaded CSV here: {path}")
    df = pd.read_csv(path, dtype=str)
    print("Shape:", df.shape, "\nColumns:", list(df))
    missing = set(FEATURES + ["click", "hour", "id"]) - set(df)
    if missing:
        raise SystemExit(f"Missing Avazu columns: {sorted(missing)}")
    print("Missing values by column:", df.isna().sum().loc[lambda s: s > 0].to_dict())
    if df.id.isna().any() or not df.click.isin(["0", "1"]).all():
        raise SystemExit("Check missing IDs and labels. Click must be 0 or 1.")
    df = df.drop_duplicates().copy()
    if df.id.duplicated().any():
        raise SystemExit("Conflicting rows share an impression ID. Check your CSV.")
    df["click"] = df.click.astype(int)
    df["time"] = pd.to_datetime(df.hour, format="%y%m%d%H", errors="coerce")
    if df.time.isna().any():
        raise SystemExit("Expected Avazu hours in YYMMDDHH format.")
    print("Distinct hours:", df.time.nunique(), "|", df.time.min(), "to", df.time.max())
    print("Click counts:", df.click.value_counts().to_dict(), f"| CTR: {df.click.mean():.2%}")
    print(df.groupby("banner_pos").click.agg(["size", "mean"]).head(12))
    return df.sort_values("time").reset_index(drop=True)


def split(df):
    hours = df.time.unique()
    if len(hours) >= 3:
        # Keep each timestamp entirely within a single partition.
        i = min(len(hours)-2, int(.7*len(hours)))
        j = min(len(hours)-1, max(i+1, int(.85*len(hours))))
        parts = [df[df.time < hours[i]], df[(df.time >= hours[i]) & (df.time < hours[j])],
                 df[df.time >= hours[j]]]
        note = "Chronological split by whole hours. Coverage is limited to this sample."
    else:
        a, b = train_test_split(df, test_size=.30, stratify=df.click, random_state=42)
        b, c = train_test_split(b, test_size=.5, stratify=b.click, random_state=42)
        parts = [a, b, c]
        note = "Stratified random split. Too few hours to evaluate future traffic."
    print(note, "Train / validation / test sizes:", [len(p) for p in parts])
    if any(p.click.nunique() < 2 for p in parts):
        raise SystemExit("Need both labels in each split. Sample more hours.")
    return (*parts, note)


def scores(y, p):
    return {"Log loss": log_loss(y, p), "ROC AUC": roc_auc_score(y, p),
            "Average precision": average_precision_score(y, p)}


def train(df):
    from xgboost import XGBClassifier
    a, b, c, note = split(df)
    cols = [k for k in FEATURES if a[k].nunique(dropna=False) > 1]
    if not cols:
        raise SystemExit("No varying features. Check your sample.")
    # Learn category mappings from training rows only. Never use impression IDs.
    enc = OneHotEncoder(handle_unknown="ignore", min_frequency=10, dtype=np.float32)
    x = enc.fit_transform(a[cols].fillna("unknown"))
    val = enc.transform(b[cols].fillna("unknown"))
    test = enc.transform(c[cols].fillna("unknown"))
    models = {
        "Logistic regression": LogisticRegression(max_iter=500, solver="liblinear"),
        "Random forest": RandomForestClassifier(n_estimators=60, max_depth=10,
            min_samples_leaf=20, n_jobs=2, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=80, max_depth=4, learning_rate=.1,
            tree_method="hist", eval_metric="logloss", n_jobs=2, random_state=42)
    }
    base = a.click.mean()
    results = {"Constant CTR": scores(b.click, np.full(len(b), base))}
    for name, model in models.items():
        print("Training", name, flush=True)
        model.fit(x, a.click)
        results[name] = scores(b.click, model.predict_proba(val)[:, 1])
    table = pd.DataFrame(results).T.sort_values("Log loss")
    print("Validation scores (lower log loss wins)\n", table)
    best = table.index[0]
    fitted = models.get(best)
    probs = np.full(len(c), base) if fitted is None else fitted.predict_proba(test)[:, 1]
    held = scores(c.click, probs)
    print("Selected:", best, "\nTest:", held)
    combos = a[cols].fillna("unknown").value_counts().head(100).reset_index(name="n")
    path = ROOT / "models/ctr.joblib"
    path.parent.mkdir(exist_ok=True)
    joblib.dump(dict(model=fitted, encoder=enc, base=base, name=best, table=table,
                     held=held, note=note, examples=combos, hours=df.time.nunique()), path)
    print("Saved", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inspect", action="store_true", help="Only inspect the CSV")
    args = parser.parse_args()
    data = load()
    if not args.inspect:
        with threadpool_limits(limits=2):
            train(data)
