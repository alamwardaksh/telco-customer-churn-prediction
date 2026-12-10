"""
app.py  -  Streamlit dashboard for the Telco churn model.

Run:  streamlit run app.py   (after running train_model.py once)
"""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

MODEL_PATH = Path(__file__).parent / "churn_model.pkl"

GREEN, AMBER, RED = "#2ea043", "#f0ad4e", "#dc3545"

LABELS = {
    "tenure": "Tenure", "MonthlyCharges": "Monthly charges", "TotalCharges": "Total charges",
    "gender": "Gender", "SeniorCitizen": "Senior citizen", "Partner": "Has partner",
    "Dependents": "Has dependents", "PhoneService": "Phone service",
    "MultipleLines": "Multiple lines", "InternetService": "Internet service",
    "OnlineSecurity": "Online security", "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection", "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies",
    "Contract": "Contract", "PaperlessBilling": "Paperless billing",
    "PaymentMethod": "Payment method",
}

st.set_page_config(page_title="Churn Risk Predictor", page_icon="📉", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1200px;}
      .verdict {border-radius: 14px; padding: 1.1rem 1.4rem; border: 1px solid;}
      .verdict h2 {margin: 0; font-size: 1.6rem;}
      .verdict p  {margin: .3rem 0 0 0; opacity: .85;}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #
@st.cache_resource
def load_bundle(path: str, mtime: float) -> dict:
    """`mtime` is part of the cache key so retraining refreshes the app."""
    return joblib.load(path)


if not MODEL_PATH.exists():
    st.error("`churn_model.pkl` not found. Run `python train_model.py` first, then reload this page.")
    st.stop()

bundle = load_bundle(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
pipe = bundle["pipeline"]
cats = bundle["categories"]
ranges = bundle["numeric_ranges"]
baseline = bundle["baseline"]
threshold = bundle["threshold"]
FEATURES = bundle["feature_columns"]


# --------------------------------------------------------------------------- #
# Sidebar inputs
# --------------------------------------------------------------------------- #
def pick(label: str, col: str, default: str | None = None, options: list | None = None) -> str:
    opts = options or cats[col]
    idx = opts.index(default) if default in opts else 0
    return st.selectbox(label, opts, index=idx)


def collect_inputs() -> dict:
    inputs: dict = {}
    st.sidebar.title("Customer profile")
    st.sidebar.caption("Adjust the inputs - the prediction updates instantly.")

    with st.sidebar.expander("Account & billing", expanded=True):
        inputs["Contract"] = pick("Contract type", "Contract", "Month-to-month")
        inputs["tenure"] = st.slider(
            "Tenure (months)", int(ranges["tenure"][0]), int(ranges["tenure"][1]), 12
        )
        inputs["MonthlyCharges"] = st.slider(
            "Monthly charges ($)",
            float(ranges["MonthlyCharges"][0]), float(ranges["MonthlyCharges"][1]),
            float(round(baseline["MonthlyCharges"], 1)), step=0.5,
        )
        inputs["PaymentMethod"] = pick("Payment method", "PaymentMethod", "Electronic check")
        inputs["PaperlessBilling"] = pick("Paperless billing", "PaperlessBilling", "Yes")
        # TotalCharges isn't something an agent types in; estimate it from the two sliders.
        inputs["TotalCharges"] = round(inputs["tenure"] * inputs["MonthlyCharges"], 2)
        st.caption(f"Estimated total charges: ${inputs['TotalCharges']:,.2f}")

    with st.sidebar.expander("Services", expanded=True):
        inputs["InternetService"] = pick("Internet service", "InternetService", "Fiber optic")
        inputs["PhoneService"] = pick("Phone service", "PhoneService", "Yes")

        yes_no = ["Yes", "No"]
        if inputs["PhoneService"] == "No":
            inputs["MultipleLines"] = "No phone service"
        else:
            inputs["MultipleLines"] = pick("Multiple lines", "MultipleLines", "No", yes_no)

        addons = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                  "TechSupport", "StreamingTV", "StreamingMovies"]
        if inputs["InternetService"] == "No":
            for col in addons:
                inputs[col] = "No internet service"
            st.caption("Internet add-ons unavailable without internet service.")
        else:
            for col in addons:
                inputs[col] = pick(LABELS[col], col, "No", yes_no)

    with st.sidebar.expander("Demographics", expanded=False):
        inputs["gender"] = pick("Gender", "gender")
        inputs["SeniorCitizen"] = pick("Senior citizen", "SeniorCitizen", "No")
        inputs["Partner"] = pick("Has partner", "Partner", "No")
        inputs["Dependents"] = pick("Has dependents", "Dependents", "No")
    return inputs


# --------------------------------------------------------------------------- #
# Prediction + explanation
# --------------------------------------------------------------------------- #
def predict(row: dict) -> float:
    return float(pipe.predict_proba(pd.DataFrame([row])[FEATURES])[0, 1])


def explain(row: dict, prob: float) -> pd.DataFrame:
    """Swap each feature for the 'typical customer' value and see how risk moves.
    Positive impact = this input raises churn risk vs. a typical customer."""
    variants = []
    for col in FEATURES:
        variant = dict(row)
        variant[col] = baseline[col]
        variants.append(variant)
    probs = pipe.predict_proba(pd.DataFrame(variants)[FEATURES])[:, 1]

    out = pd.DataFrame({
        "feature": FEATURES,
        "value": [row[c] for c in FEATURES],
        "impact": prob - probs,
    })
    return out[out["impact"].abs() >= 0.002].sort_values("impact", key=abs, ascending=False)


def fmt_value(col: str, v) -> str:
    if col == "tenure":
        return f"{int(v)} mo"
    if col in ("MonthlyCharges", "TotalCharges"):
        return f"${v:,.0f}" if col == "TotalCharges" else f"${v:,.2f}"
    return str(v)


def gauge(prob: float) -> go.Figure:
    color = RED if prob >= threshold else GREEN
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        number={"suffix": "%", "valueformat": ".1f", "font": {"size": 46}},
        title={"text": "Churn probability", "font": {"size": 16}},
        gauge={
            "axis": {"range": [0, 100], "ticksuffix": "%"},
            "bar": {"color": color, "thickness": 0.28},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, threshold * 100], "color": "rgba(46,160,67,0.18)"},
                {"range": [threshold * 100, 100], "color": "rgba(220,53,69,0.18)"},
            ],
            "threshold": {"line": {"color": AMBER, "width": 4}, "thickness": 0.8,
                          "value": threshold * 100},
        },
    ))
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=60, b=10),
                      paper_bgcolor="rgba(0,0,0,0)")
    return fig


def factor_chart(factors: pd.DataFrame) -> go.Figure:
    top = factors.head(8).iloc[::-1]
    labels = [f"{LABELS[f]}: {fmt_value(f, v)}" for f, v in zip(top["feature"], top["value"])]
    fig = go.Figure(go.Bar(
        x=top["impact"] * 100,
        y=labels,
        orientation="h",
        marker_color=[RED if i > 0 else GREEN for i in top["impact"]],
        text=[f"{i * 100:+.1f} pts" for i in top["impact"]],
        textposition="outside",
        cliponaxis=False,
        hovertemplate="%{y}<br>%{x:+.1f} percentage points<extra></extra>",
    ))
    fig.update_layout(
        height=max(260, 46 * len(top) + 60),
        margin=dict(l=10, r=60, t=10, b=30),
        xaxis=dict(title="Effect on churn probability (percentage points)",
                   zeroline=True, zerolinewidth=2),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
inputs = collect_inputs()
prob = predict(inputs)
high_risk = prob >= threshold

st.title("📉 Customer Churn Risk Predictor")
st.caption("Telco customer retention model - tweak the profile in the sidebar to see how risk changes.")

left, right = st.columns([1.1, 1])

with left:
    st.plotly_chart(gauge(prob))

with right:
    color = RED if high_risk else GREEN
    verdict = "High Risk of Churn" if high_risk else "Likely to Stay"
    blurb = (
        "This profile looks like customers who tend to leave. Consider a proactive retention offer."
        if high_risk else
        "This profile looks like customers who tend to stay."
    )
    st.markdown(
        f"""
        <div class="verdict" style="border-color:{color}; background:{color}1f;">
          <h2 style="color:{color};">{'⚠️' if high_risk else '✅'} {verdict}</h2>
          <p>{blurb}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    c1, c2 = st.columns(2)
    c1.metric("Churn probability", f"{prob:.1%}")
    c2.metric("Retention probability", f"{1 - prob:.1%}")

st.subheader("Key risk factors")
factors = explain(inputs, prob)
if factors.empty:
    st.info("This customer is very close to the typical profile - no single input stands out.")
else:
    st.plotly_chart(factor_chart(factors))
    st.caption(
        "Each bar shows how much churn probability changes compared with a *typical customer* "
        "(most common / median value in the training data). "
        "Red raises risk, green lowers it."
    )

with st.expander("Model details"):
    m = bundle["metrics"]
    st.write(f"**Model:** {bundle['model_name']} - decision threshold {threshold:.0%}")
    a, b, c, d = st.columns(4)
    a.metric("Accuracy", f"{m['accuracy']:.1%}")
    b.metric("Recall", f"{m['recall']:.1%}")
    c.metric("Precision", f"{m['precision']:.1%}")
    d.metric("ROC-AUC", f"{m['roc_auc']:.3f}")
    st.caption("Metrics are from the 20% hold-out test set at training time.")

with st.expander("Input summary"):
    st.dataframe(pd.DataFrame([inputs])[FEATURES].T.rename(columns={0: "Value"}).astype(str))
