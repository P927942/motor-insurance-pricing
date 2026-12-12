"""Streamlit app: price one motor insurance policy.

Run it from the project folder with:   streamlit run app.py
(first run notebooks 03, 04, 05 and 06 so the models and result files exist)
"""
import json

import pandas as pd
import streamlit as st

from src import prediction
from src.preprocessing import ROOT

st.set_page_config(page_title="Motor insurance pricing", layout="centered")
st.title("Motor insurance: expected yearly claim cost")
st.write("Fill in the policy details on the left. The app predicts how many claims to expect per year, "
         "what a claim costs, and the expected yearly cost (the *pure premium*).")

values = json.load(open(ROOT / "results" / "category_values.json"))
ranges = values["ranges"]


def choose(label, options, default):
    return st.sidebar.selectbox(label, options, index=options.index(default) if default in options else 0)


st.sidebar.header("Policy details")
inputs = {
    "DrivAge": st.sidebar.slider("Driver age", *ranges["DrivAge"], 45),
    "BonusMalus": st.sidebar.slider("Bonus-malus (50 = best, 100 = neutral)", *ranges["BonusMalus"], 50),
    "VehAge": st.sidebar.slider("Vehicle age (years)", *ranges["VehAge"], 5),
    "VehPower": st.sidebar.slider("Vehicle power", *ranges["VehPower"], 6),
    "VehGas": choose("Fuel", values["VehGas"], "Regular"),
    "VehBrand": choose("Vehicle brand", values["VehBrand"], "B2"),
    "Area": choose("Area (A = countryside, F = city centre)", values["Area"], "C"),
    "Density": st.sidebar.number_input("Population density (people per km2)", 1, ranges["Density"][1], 400),
    "Region": choose("Region", values["Region"], "Centre"),
}
kind = st.sidebar.radio(
    "Model", ["gbm", "glm"],
    format_func=lambda k: {"gbm": "Gradient boosting (best accuracy)", "glm": "GLM (easiest to explain)"}[k])

result = prediction.price_one_policy(inputs, kind)
average = pd.read_csv(ROOT / "results" / "portfolio_average.csv").iloc[0, 0]

col1, col2, col3 = st.columns(3)
col1.metric("Claims per year", f"{result['frequency']:.3f}")
col2.metric("Cost per claim", f"{result['severity']:,.0f}")
col3.metric("Expected yearly cost", f"{result['premium']:,.0f}")
st.write(f"The portfolio average is about **{average:,.0f}** per year, so this policy is expected to cost "
         f"**{result['premium'] / average:.1f}x** the average.")

st.subheader("Same policy, different driver age")
st.line_chart(prediction.premium_by_driver_age(inputs, kind).rename("expected yearly cost"))
st.caption("Careful: young drivers rarely have a bonus-malus of 50, so move the bonus-malus slider to a realistic "
           "value (for example 90) when you look at ages under 25.")

st.info("Claim costs are capped at 100,000 per claim, so this is the cost of normal claims. "
        "Very large losses are not included. This is a learning project, not a real price list.")
