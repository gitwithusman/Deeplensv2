import streamlit as st
import config
from deeplens import ui, content

ui.page_hero("METHODOLOGY & RESEARCH", "How DeepLens Works", "The workflow, the model and the research ideas behind the platform — based on the implementation in this repository.")
ui.section("Detection workflow")
ui.cards(content.STEPS, 210, flow=True)

ui.section("System architecture", "From raw data to an explained prediction.")
pipe = "<i>→</i>".join(f'<span class="{"hl" if i in (5, 6) else ""}">{p}</span>' for i, p in enumerate(content.PIPELINE))
st.markdown(f'<div class="dl-pipe dl-reveal">{pipe}</div>', unsafe_allow_html=True)
ui.note("Training (<code>deeplens/train.py</code>) and inference (<code>deeplens/inference.py</code>) are separate: the web app only loads <code>models/best_model.pt</code> and never trains.")

ui.section("Technical research notes")
topics = {
    "Deepfake detection methodology": "Frame-level binary classification on face crops. A CNN is trained on labelled REAL/FAKE faces; at test time it outputs class probabilities. Video estimates aggregate frame scores.",
    "CNN architecture": "Convolutional networks stack learnable filters that detect edges, textures and then higher-level patterns. Forensic cues such as blending seams or frequency artefacts show up as texture statistics.",
    "EfficientNet-B0": "A compact CNN (~5.3 M parameters, 224 × 224 input) built from MBConv blocks with squeeze-and-excitation and compound-scaled depth/width/resolution. It gives strong accuracy per parameter, which suits CPU demos.",
    "Transfer learning": "The backbone starts from ImageNet weights; only a new dropout + 2-unit linear head is initialised from scratch. All layers are then fine-tuned with a small learning rate (1e-4 / 3e-5) so general visual features are reused.",
    "Image preprocessing": "Face crop with a 25 % margin → resize 224 × 224 (area interpolation) → divide by 255 → subtract ImageNet mean and divide by std. Exactly the same function is used for training and inference.",
    "Face detection": "OpenCV Haar cascade (frontal faces). Fast and dependency-free but weaker on profile views, occlusion and low light — a documented limitation. The largest face is analysed.",
    "Video frame extraction": "Frames are fetched by seeking every N seconds (default 1 s) up to a frame cap, so a video is never loaded into memory. Frames without a face are skipped and reported.",
    "Binary classification": "Two logits → softmax → P(REAL), P(FAKE). The label is FAKE when P(FAKE) ≥ 0.5. Loss: cross-entropy with optional label smoothing; optimiser: Adam.",
    "Model optimisation": "Three MLflow experiments vary learning rate, batch size, dropout, label smoothing and augmentation strength. The best run (validation F1, ties broken by lower validation loss) becomes the deployed checkpoint.",
    "MLflow experiment tracking": "Each run records parameters, per-epoch metrics, plots, classification report, Grad-CAM samples, checkpoint and logged model under the experiment 'DeepLens-Deepfake-Detection'.",
    "Explainable AI": "Grad-CAM weights the last convolutional feature maps by the gradient of the predicted class score, producing a coarse heatmap over the face. It is an interpretation aid, not proof.",
    "Evaluation metrics": "Accuracy, precision, recall, F1, ROC-AUC and log loss are computed with scikit-learn on a held-out, video-grouped test split; confusion matrix and ROC curve are plotted.",
}
for t, b in topics.items():
    with st.expander(t): st.write(b)

ui.section("How the pieces relate")
ui.cards([("code", "PyTorch", "Defines, trains and runs EfficientNet-B0; provides the autograd needed by Grad-CAM."),
          ("scan", "Computer Vision (OpenCV)", "Finds faces and extracts frames so the network receives consistent 224 × 224 inputs."),
          ("flame", "Grad-CAM", "Reuses the trained network's gradients to explain individual predictions."),
          ("flask", "MLflow", "Records every experiment so the deployed model can be traced to a specific run.")], 250)

ui.section("Grad-CAM")
ui.note(content.GRADCAM_NOTE)
