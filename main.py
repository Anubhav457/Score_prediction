import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "exam_score_model.pkl"

FEATURES = [
    "age",
    "gender",
    "course",
    "study_hours",
    "class_attendance",
    "internet_access",
    "sleep_hours",
    "sleep_quality",
    "study_method",
    "facility_rating",
    "exam_difficulty",
]


@st.cache_resource
def load_artifacts():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with MODEL_PATH.open("rb") as file:
            bundle = pickle.load(file)
    if "pipeline" not in bundle:
        raise ValueError("The saved artifact is not a compatible trained model bundle.")
    return bundle


def feature_importance(_bundle):
    pipeline = _bundle["pipeline"]
    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]
    names = preprocessor.get_feature_names_out().tolist()
    if hasattr(estimator, "coef_"):
        values = np.abs(estimator.coef_)
    elif hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
    else:
        return pd.DataFrame({"Feature": [], "Importance": []})
    return pd.DataFrame({"Feature": names, "Importance": values}).sort_values(
        "Importance", ascending=False
    )


def predict(bundle, inputs):
    frame = pd.DataFrame([[inputs[name] for name in FEATURES]], columns=FEATURES)
    prediction = float(bundle["pipeline"].predict(frame)[0])
    return float(np.clip(prediction, 0, 100))


def gauge(value):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number={"suffix": "/100", "font": {"size": 34}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#6366f1"},
                "steps": [
                    {"range": [0, 40], "color": "#fee2e2"},
                    {"range": [40, 60], "color": "#fef3c7"},
                    {"range": [60, 75], "color": "#dcfce7"},
                    {"range": [75, 100], "color": "#bbf7d0"},
                ],
            },
        )
    )
    fig.update_layout(height=280, margin=dict(l=30, r=30, t=35, b=20))
    return fig


st.set_page_config(page_title="Student Score Predictor", page_icon="🎓", layout="wide")
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem;}
    [data-testid="stMetric"] {background: #ffffff; border: 1px solid #e5e7eb; border-radius: 12px; padding: 12px;}
    </style>
    """,
    unsafe_allow_html=True,
)

try:
    bundle = load_artifacts()
except Exception as exc:
    st.error(f"Could not load the model artifacts: {exc}")
    st.stop()

st.title("Student Exam Score Predictor")
st.caption("Estimate an exam score from study habits, academic context, and resources.")

with st.expander("About this model and encoded categories", expanded=False):
    st.write(
        "The app uses a newly trained preprocessing and prediction pipeline "
        "that accepts the displayed category names directly."
    )
    st.write(
        f"Selected held-out model: **{bundle.get('model_name', 'unknown')}**."
    )

gender_map = {"Female": "female", "Male": "male", "Other": "other"}
course_map = {
    "B.Com": "b.com",
    "B.Sc": "b.sc",
    "B.Tech": "b.tech",
    "BA": "ba",
    "BBA": "bba",
    "BCA": "bca",
    "Diploma": "diploma",
}
internet_map = {"No": "no", "Yes": "yes"}
sleep_quality_map = {"Poor": "poor", "Average": "average", "Good": "good"}
study_method_map = {
    "Coaching": "coaching",
    "Group study": "group study",
    "Mixed": "mixed",
    "Online videos": "online videos",
    "Self study": "self-study",
}
facility_map = {"Low": "low", "Medium": "medium", "High": "high"}
difficulty_map = {"Easy": "easy", "Moderate": "moderate", "Hard": "hard"}

with st.sidebar:
    st.header("Student profile")
    age = st.slider("Age", 15, 30, 20)
    gender_label = st.selectbox("Gender", list(gender_map))
    course_label = st.selectbox("Course", list(course_map))
    study_hours = st.slider("Study hours/day", 0.0, 12.0, 4.0, 0.1)
    attendance = st.slider("Class attendance (%)", 0.0, 100.0, 80.0, 0.5)
    internet_label = st.selectbox("Internet access", list(internet_map))
    sleep_hours = st.slider("Sleep hours/night", 3.0, 12.0, 7.0, 0.1)
    sleep_quality_label = st.selectbox("Sleep quality", list(sleep_quality_map))
    study_method_label = st.selectbox("Study method", list(study_method_map))
    facility_label = st.selectbox("Facility rating", list(facility_map))
    difficulty_label = st.selectbox("Exam difficulty", list(difficulty_map))
    predict_clicked = st.button("Predict score", type="primary", use_container_width=True)

inputs = {
    "age": age,
    "gender": gender_map[gender_label],
    "course": course_map[course_label],
    "study_hours": study_hours,
    "class_attendance": attendance,
    "internet_access": internet_map[internet_label],
    "sleep_hours": sleep_hours,
    "sleep_quality": sleep_quality_map[sleep_quality_label],
    "study_method": study_method_map[study_method_label],
    "facility_rating": facility_map[facility_label],
    "exam_difficulty": difficulty_map[difficulty_label],
}

if "prediction" not in st.session_state:
    st.session_state.prediction = predict(bundle, inputs)
if predict_clicked:
    st.session_state.prediction = predict(bundle, inputs)

score = st.session_state.prediction

top_left, top_right = st.columns([1, 1.25])
with top_left:
    st.plotly_chart(gauge(score), use_container_width=True)
    if score >= 75:
        st.success("Strong predicted performance")
    elif score >= 60:
        st.info("Moderate predicted performance")
    else:
        st.warning("Improvement opportunity")

with top_right:
    st.subheader("Top model factors")
    importance = feature_importance(bundle).head(8)
    fig = go.Figure(
        go.Bar(
            x=importance["Importance"],
            y=importance["Feature"],
            orientation="h",
            marker_color="#6366f1",
            hovertemplate="%{y}: %{x:.1%}<extra></extra>",
        )
    )
    fig.update_layout(
        yaxis={"categoryorder": "array", "categoryarray": importance["Feature"][::-1].tolist()},
        xaxis_tickformat=".0%",
        height=280,
        margin=dict(l=40, r=20, t=20, b=30),
    )
    st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("Explore impact")

col1, col2 = st.columns(2)
with col1:
    st.markdown("**Study hours vs predicted score**")
    study_values = np.arange(0, 12.1, 0.5)
    predictions = []
    for hours in study_values:
        scenario = dict(inputs)
        scenario["study_hours"] = float(hours)
        predictions.append(predict(bundle, scenario))
    study_fig = go.Figure(
        go.Scatter(
            x=study_values,
            y=predictions,
            mode="lines",
            line={"width": 3, "color": "#6366f1"},
            fill="tozeroy",
        )
    )
    study_fig.update_layout(
        xaxis_title="Study hours/day",
        yaxis_title="Predicted score",
        yaxis_range=[0, 100],
        height=330,
        margin=dict(l=40, r=20, t=20, b=45),
    )
    st.plotly_chart(study_fig, use_container_width=True)

with col2:
    st.markdown("**Current profile snapshot**")
    snapshot = {
        "Study hours": study_hours / 12 * 100,
        "Attendance": attendance,
        "Sleep": sleep_hours / 12 * 100,
        "Sleep quality": {"poor": 1, "average": 2, "good": 3}[sleep_quality_map[sleep_quality_label]] / 3 * 100,
        "Facility": {"low": 1, "medium": 2, "high": 3}[facility_map[facility_label]] / 3 * 100,
    }
    snapshot_fig = go.Figure(
        go.Bar(
            x=list(snapshot.values()),
            y=list(snapshot.keys()),
            orientation="h",
            marker_color=["#6366f1", "#8b5cf6", "#0ea5e9", "#14b8a6", "#22c55e"],
        )
    )
    snapshot_fig.update_layout(
        xaxis={"range": [0, 100], "ticksuffix": "%"},
        height=330,
        margin=dict(l=70, r=20, t=20, b=45),
    )
    st.plotly_chart(snapshot_fig, use_container_width=True)

with st.expander("Current model input"):
    st.dataframe(pd.DataFrame([inputs]), use_container_width=True)