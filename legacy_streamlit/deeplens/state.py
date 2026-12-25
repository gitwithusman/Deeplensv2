"""Session counters + cached detector. Analyses are also persisted via deeplens.history."""
import streamlit as st
import config
from . import history


def init():
    st.session_state.setdefault("stats", {"images": 0, "videos": 0, "real": 0, "fake": 0, "log": []})


def record(kind: str, label: str, name: str, fake_prob: float, **extra):
    s = st.session_state["stats"]; s[kind + "s"] += 1; s[label.lower()] += 1
    s["log"].append({"file": name, "type": kind, "prediction": label, "fake_prob": round(fake_prob, 4)})
    history.record(kind, name, label, fake_prob, **extra)


@st.cache_resource(show_spinner="Loading trained model…")
def get_detector():
    from deeplens.inference import Detector
    return Detector()
