import streamlit as st
import config
from deeplens import ui, content, history
from deeplens.info import model_status

# ---------------- hero ----------------
L, R = st.columns([1.15, 1], vertical_alignment="center")
with L:
    st.markdown(f"""<div class="dl-hero"><span class="dl-kicker"><i></i>AI · CYBERSECURITY · DIGITAL FORENSICS</span>
<h1>See Beyond Reality.</h1><h2>AI-Powered Deepfake Detection.</h2>
<p>Discover the power of artificial intelligence in digital authenticity analysis. DeepLens uses deep learning and computer vision to analyze facial images and video frames, helping identify potentially manipulated digital content.</p></div>""", unsafe_allow_html=True)
    a, b, c = st.columns([1, 1, 1])
    with a, st.container(key="btn-img"): st.page_link("views/image_scanner.py", label="Analyze an Image")
    with b, st.container(key="btn-vid"): st.page_link("views/video_scanner.py", label="Analyze a Video")
    with c, st.container(key="ghost-explore"): st.page_link("views/features.py", label="Explore DeepLens")
with R:
    ui.hero_3d(440)

ms = model_status(); hs = history.summary()
ui.stats([(hs["images"], "Images analysed (this install)"), (hs["videos"], "Videos analysed (this install)"),
          ("Ready" if ms["ready"] else "Not trained", "Model status"), (config.MODEL_VERSION, "Model version")])
if not ms["ready"]:
    ui.warn("No trained checkpoint was found, so the scanners are disabled until you train the model (see Documentation → Execution).")
else:
    ui.regime_banner(ms["regime"])

# ---------------- intro ----------------
ui.section("What is a deepfake — and why detect it?")
c1, c2 = st.columns([1.5, 1], vertical_alignment="center")
with c1:
    st.markdown("""**Deepfakes** are faces, voices or videos created or altered with deep neural networks — face swaps, GAN or diffusion-generated portraits, lip-sync edits.
Realistic synthetic faces can be misused for **fraud, impersonation, harassment, disinformation and non-consensual content**, and they erode trust in genuine media.

Automated detection systems help **screen and triage** suspicious content at a scale people cannot review manually. DeepLens demonstrates the full machine-learning lifecycle behind such a system:
data preparation, face preprocessing, a fine-tuned **EfficientNet-B0**, experiment tracking with **MLflow**, evaluation, **Grad-CAM** explanations and a web interface.""")
with c2:
    ui.scan_visual()

ui.section("Key features", "Everything below is implemented and connected to the real model — nothing is a static mock-up.")
ui.cards(content.FEATURES, 250)

ui.section("How DeepLens works")
ui.cards(content.STEPS, 210, flow=True)

ui.section("Technology stack", "The technologies actually used in this repository.")
ui.tech_cards(content.TECH)

ui.section("Learn the concepts")
ui.cards(content.EDU, 300)

ui.section("Limitations & responsible AI")
ui.warn(content.LIMITS)

st.markdown("""<div class="dl-cta-band dl-reveal"><h3>Ready to put DeepLens to the test?</h3>
<p>Upload a face image or a short video and see the REAL / FAKE estimate, the confidence breakdown and the Grad-CAM explanation.</p></div>""", unsafe_allow_html=True)
a, b, c = st.columns([1, 1, 1])
with a, st.container(key="btn-img2"): st.page_link("views/image_scanner.py", label="Start Image Detection")
with b, st.container(key="btn-vid2"): st.page_link("views/video_scanner.py", label="Start Video Detection")
with c, st.container(key="ghost-docs"): st.page_link("views/documentation.py", label="Read the Documentation")
