import streamlit as st
from predict import load_model, probability

st.set_page_config(page_title="AdClickAI", layout="wide")
st.title("AdClickAI")
try:
    b = load_model()
except FileNotFoundError:
    st.info("Run python train.py in the project folder first.")
    st.stop()
st.caption(f"Selected model • {b['name']}   |   {b['hours']} distinct hours")
st.info(b["note"])
st.subheader("Explore an ad impression")
st.caption("Choose a common combination of anonymized feature codes observed in training.")
examples = b["examples"]
i = st.selectbox("Training profile", range(len(examples)),
    format_func=lambda k: f"Profile {k+1} · {examples.iloc[k]['n']:,} impressions")
st.dataframe(examples.iloc[[i]].drop(columns="n"), hide_index=True)
left, right = st.columns(2)
count = left.number_input("Impressions", 1, 10000000, 1000)
cpc = right.number_input("Assumed revenue per click (₹)", 0.0, 100000.0, 2.0)
p = probability(b, i)
a, c, d = st.columns(3)
a.metric("Click probability", f"{p:.2%}")
c.metric("Expected clicks", f"{count*p:,.1f}")
d.metric("Estimated gross revenue", f"₹{count*p*cpc:,.2f}")
st.caption("Scenario only. Assumes identical impressions and a fixed payout for each click. Revenue is not observed in this dataset.")
st.divider()
st.subheader("Validation results")
st.dataframe(b["table"].style.format("{:.4f}"))
st.caption("Lowest log loss wins. Constant CTR uses the average click rate of the training rows.")
st.subheader("Selected model on held-out test rows")
for col, (key, val) in zip(st.columns(3), b["held"].items()):
    col.metric(key, f"{val:.4f}")
