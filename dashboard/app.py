"""HR Analytics Dashboard. Run: streamlit run dashboard/app.py"""
import json
import os
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config                      # noqa: E402
from src.risk import risk_category          # noqa: E402

st.set_page_config(page_title="HR Attrition Analytics", layout="wide")
ORDER = ["Low", "Medium", "High"]
COLORS = {"Low": "#2e9e5b", "Medium": "#f0a30a", "High": "#d64545"}


@st.cache_data
def load_pred():
    return pd.read_csv(config.PROCESSED / "predictions.csv")


@st.cache_data
def load_reports():
    m = json.loads((config.REPORTS / "metrics.json").read_text())
    return m, pd.read_csv(config.REPORTS / "model_comparison.csv"), \
        pd.read_csv(config.REPORTS / "feature_importance.csv") if (config.REPORTS / "feature_importance.csv").exists() else None


df = load_pred()
metrics, comp, imp = load_reports()

st.sidebar.title("HR Attrition Analytics")
page = st.sidebar.radio("Page", ["Overview & KPIs", "Attrition by Department", "Employee Risk",
                                 "Workforce Demographics", "Model Performance", "Predict Attrition"])
depts = st.sidebar.multiselect("Department", sorted(df.Department.unique()), default=sorted(df.Department.unique()))
f = df[df.Department.isin(depts)]

# ------------------------------------------------------------------ KPIs
if page == "Overview & KPIs":
    st.title("HR KPIs")
    att = f.Attrition.mean() * 100
    active = f[f.Attrition == 0]
    c = st.columns(5)
    c[0].metric("Headcount", len(f))
    c[1].metric("Attrition rate", f"{att:.1f}%")
    c[2].metric("Retention rate", f"{100 - att:.1f}%")
    c[3].metric("Avg tenure of leavers (yrs)", f"{f[f.Attrition == 1].YearsAtCompany.mean():.1f}")
    c[4].metric("Active employees at HIGH risk", int((active.risk == "High").sum()))
    st.caption("Attrition rate = leavers ÷ headcount (snapshot; the IBM dataset has no dates). "
               "Trends below use tenure cohorts, not calendar time.")

    d = f.groupby("Department").Attrition.agg(["mean", "sum", "count"]).reset_index()
    d["attrition_%"] = d["mean"] * 100
    col1, col2 = st.columns(2)
    col1.plotly_chart(px.bar(d, x="Department", y="attrition_%", text_auto=".1f", title="Attrition rate by department"),
                      width="stretch")
    ot = f.groupby("OverTime").Attrition.mean().mul(100).reset_index()
    col2.plotly_chart(px.bar(ot, x="OverTime", y="Attrition", text_auto=".1f", title="Overtime vs attrition (%)"),
                      width="stretch")

elif page == "Attrition by Department":
    st.title("Attrition by Department & Role")
    role = f.groupby(["Department", "JobRole"]).Attrition.mean().mul(100).reset_index()
    st.plotly_chart(px.bar(role, x="JobRole", y="Attrition", color="Department", title="Attrition % by job role"),
                    width="stretch")
    f2 = f.assign(Tenure=pd.cut(f.YearsAtCompany, [-1, 1, 3, 5, 10, 50], labels=["0-1", "2-3", "4-5", "6-10", "10+"]))
    tr = f2.groupby(["Tenure", "Department"], observed=True).Attrition.mean().mul(100).reset_index()
    st.plotly_chart(px.line(tr, x="Tenure", y="Attrition", color="Department", markers=True,
                            title="Department attrition trend by tenure cohort (proxy for time trend)"),
                    width="stretch")

elif page == "Employee Risk":
    st.title("Employee Risk Categories")
    active = f[f.Attrition == 0]
    cnt = active.risk.value_counts().reindex(ORDER).fillna(0).reset_index()
    cnt.columns = ["risk", "employees"]
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.bar(cnt, x="risk", y="employees", color="risk", color_discrete_map=COLORS,
                           title="Current employees by risk category"), width="stretch")
    rd = active.groupby(["Department", "risk"]).size().reset_index(name="n")
    c2.plotly_chart(px.bar(rd, x="Department", y="n", color="risk", color_discrete_map=COLORS, barmode="stack",
                           title="Risk mix by department"), width="stretch")
    st.subheader("High-risk employees (act first)")
    cols = ["EmployeeNumber", "Department", "JobRole", "OverTime", "MonthlyIncome", "JobSatisfaction",
            "YearsAtCompany", "attrition_prob"]
    st.dataframe(active[active.risk == "High"].sort_values("attrition_prob", ascending=False)[cols]
                 .style.format({"attrition_prob": "{:.0%}"}), width="stretch")
    if imp is not None:
        st.subheader("Top global drivers")
        st.dataframe(imp.head(8), width="stretch")
    st.caption("Use scores to prioritise supportive retention conversations, never for punitive action.")

elif page == "Workforce Demographics":
    st.title("Workforce Demographics")
    c1, c2, c3 = st.columns(3)
    c1.plotly_chart(px.histogram(f, x="Age", color=f.Attrition.map({0: "Stayed", 1: "Left"}), nbins=25, barmode="overlay",
                                 title="Age"), width="stretch")
    c2.plotly_chart(px.pie(f, names="Gender", title="Gender"), width="stretch")
    c3.plotly_chart(px.pie(f, names="MaritalStatus", title="Marital status"), width="stretch")
    c1, c2, c3 = st.columns(3)
    c1.plotly_chart(px.histogram(f, x="YearsAtCompany", title="Tenure (years)"), width="stretch")
    c2.plotly_chart(px.box(f, x="Department", y="MonthlyIncome", title="Income by department"), width="stretch")
    c3.plotly_chart(px.histogram(f, x="EducationField", title="Education field"), width="stretch")

elif page == "Model Performance":
    st.title("Model Performance")
    st.write(f"**Selected model:** {metrics['best_model']}  |  decision threshold = {metrics['threshold']:.2f}")
    t = metrics["test"]
    c = st.columns(5)
    for col, k in zip(c, ["recall", "precision", "f1", "roc_auc", "pr_auc"]):
        col.metric(k.upper().replace("_", "-"), f"{t[k]:.3f}")
    show = comp[["model", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]]
    st.subheader("5-fold CV comparison (Neural net vs classical vs Bayesian vs discriminant)")
    st.dataframe(show.style.format({c: "{:.3f}" for c in show.columns[1:]}), width="stretch")
    for img in ["model_performance.png", "feature_importance.png", "lda_projection.png"]:
        p = config.FIGS / img
        if p.exists():
            st.image(str(p), width="stretch")

else:
    st.title("Predict Attrition for an Employee")
    X = df.drop(columns=["Attrition", "EmployeeNumber", "attrition_prob", "risk"])
    base = {c: (X[c].median() if pd.api.types.is_numeric_dtype(X[c]) else X[c].mode()[0]) for c in X.columns}
    c1, c2, c3 = st.columns(3)
    base["OverTime"] = c1.selectbox("OverTime", ["No", "Yes"])
    base["Department"] = c1.selectbox("Department", sorted(X.Department.unique()))
    base["JobRole"] = c1.selectbox("JobRole", sorted(X.JobRole.unique()))
    base["BusinessTravel"] = c1.selectbox("BusinessTravel", sorted(X.BusinessTravel.unique()))
    base["MaritalStatus"] = c2.selectbox("MaritalStatus", sorted(X.MaritalStatus.unique()))
    base["Age"] = c2.slider("Age", 18, 60, int(base["Age"]))
    base["MonthlyIncome"] = c2.number_input("MonthlyIncome", 1000, 20000, int(base["MonthlyIncome"]))
    base["YearsAtCompany"] = c2.slider("YearsAtCompany", 0, 40, int(base["YearsAtCompany"]))
    base["JobSatisfaction"] = c3.slider("JobSatisfaction", 1, 4, int(base["JobSatisfaction"]))
    base["EnvironmentSatisfaction"] = c3.slider("EnvironmentSatisfaction", 1, 4, int(base["EnvironmentSatisfaction"]))
    base["WorkLifeBalance"] = c3.slider("WorkLifeBalance", 1, 4, int(base["WorkLifeBalance"]))
    base["DistanceFromHome"] = c3.slider("DistanceFromHome", 1, 30, int(base["DistanceFromHome"]))
    row = pd.DataFrame([base])[X.columns]

    if st.button("Predict"):
        if os.getenv("WML_SCORING_URL"):
            from deployment.score_client import score
            prob, src = score(row)[0], "IBM Watson ML endpoint"
        else:
            art = joblib.load(config.MODEL_PATH)
            prob, src = art["pipeline"].predict_proba(row)[0, 1], "local model (set WML_SCORING_URL to use Watson)"
        cat = risk_category(prob)
        fig = go.Figure(go.Indicator(mode="gauge+number", value=prob * 100, number={"suffix": "%"},
                                     gauge={"axis": {"range": [0, 100]}, "bar": {"color": COLORS[cat]},
                                            "steps": [{"range": [0, 30], "color": "#e6f4ea"},
                                                      {"range": [30, 60], "color": "#fff4d6"},
                                                      {"range": [60, 100], "color": "#fde3e3"}]}))
        st.plotly_chart(fig, width="stretch")
        st.subheader(f"Risk category: {cat}")
        st.caption(f"Scored via {src}")
