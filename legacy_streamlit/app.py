import streamlit as st
import config
from deeplens import ui

st.set_page_config(page_title=config.APP_TITLE, page_icon=str(config.ASSETS_DIR / "logo.svg"), layout="wide", initial_sidebar_state="collapsed")
from deeplens import state
state.init(); ui.page_setup()

pages = [
    st.Page("views/home.py", title="Home", icon="🏠", default=True),
    st.Page("views/about.py", title="About Project", icon="ℹ️", url_path="about"),
    st.Page("views/features.py", title="Features", icon="✨", url_path="features"),
    st.Page("views/how_it_works.py", title="How It Works", icon="⚙️", url_path="how-it-works"),
    st.Page("views/image_scanner.py", title="Image Scanner", icon="🖼️", url_path="image-scanner"),
    st.Page("views/video_scanner.py", title="Video Scanner", icon="🎞️", url_path="video-scanner"),
    st.Page("views/dashboard.py", title="Dashboard", icon="📊", url_path="dashboard"),
    st.Page("views/performance.py", title="Model Performance", icon="📈", url_path="model-performance"),
    st.Page("views/mlflow_page.py", title="MLflow Experiments", icon="🧪", url_path="mlflow"),
    st.Page("views/documentation.py", title="Documentation", icon="📚", url_path="documentation"),
    st.Page("views/contact.py", title="Contact", icon="✉️", url_path="contact"),
    st.Page("views/privacy.py", title="Privacy Policy", icon="🔒", url_path="privacy"),
    st.Page("views/terms.py", title="Terms and Conditions", icon="📜", url_path="terms"),
    st.Page("views/faq.py", title="FAQs", icon="❓", url_path="faq"),
]
nav = st.navigation(pages, position="hidden")
ui.header()
nav.run()
ui.footer()
