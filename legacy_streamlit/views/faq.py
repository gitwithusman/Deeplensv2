import streamlit as st
import config
from deeplens import ui, content

ui.page_hero("HELP", "Frequently Asked Questions", "Short answers about accuracy, privacy and how to run DeepLens.")
Q = [
 ("Can DeepLens prove that an image or video is fake?", "No. It outputs a probability from a trained model. That is an estimate, not proof, and it can be wrong in both directions."),
 ("What does “FAKE 92 %” mean?", "The model assigns 0.92 probability to the FAKE class for this input based on what it learned. It is a confidence score, not a 92 % chance that a human expert would agree."),
 ("Why did it say “No face detected”?", "The OpenCV Haar detector looks for fairly frontal, well-lit faces of at least 48 px. Try a clearer, front-facing, larger photo. DeepLens refuses to guess when no face is found."),
 ("What happens with several faces?", "The largest detected face is analysed; the result panel reports how many faces were found."),
 ("How are videos scored?", "Frames are sampled every N seconds, faces are scored, and the mean FAKE probability of the scored frames is the video estimate (threshold 0.5). Frames without faces are skipped and counted."),
 ("Why is the scanner disabled / “Model not ready”?", "No trained checkpoint exists at <code>models/best_model.pt</code>. Prepare a dataset and run <code>python scripts/run_experiments.py</code>."),
 ("Why does a warning say the model was trained on 'dev_sample'?", "The checkpoint came from the tiny synthetic development sample, which only tests the pipeline. Train on FaceForensics++/DFDC for meaningful results."),
 ("Is my upload stored?", "Not intentionally. Images stay in memory; video is written to a temp file that is deleted after analysis. Only analysis metadata is kept (see Privacy Policy)."),
 ("What does Grad-CAM show?", content.GRADCAM_NOTE),
 ("Does it work on a GPU?", "Yes. If PyTorch can see CUDA it is used automatically; otherwise the CPU is used."),
 ("Can I add more experiments?", "Yes — edit <code>scripts/run_experiments.py</code> and rerun; new runs appear on the MLflow page automatically."),
 ("Is DeepLens affiliated with a university or company?", "No. It is an academic Programming for AI project and claims no affiliation or certification."),
]
for q, a in Q:
    with st.expander(q): st.markdown(a, unsafe_allow_html=True)
ui.note("Still stuck? See the Documentation page → Troubleshooting, or the Contact page.")
