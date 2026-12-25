import streamlit as st
import config
from deeplens import ui, content

ui.page_hero("ABOUT PROJECT", "About DeepLens", "An academic Programming for AI project demonstrating the complete machine-learning lifecycle for deepfake face detection.")
ui.note("DeepLens is a student/academic <b>Programming for AI</b> project. It is not affiliated with, certified by or endorsed by any university, company or standards body, and no team, partner or certification is claimed.")
topics = [
 ("Project introduction", "DeepLens analyses facial images and video frames and estimates whether they look authentic or AI-manipulated. It combines face preprocessing, a fine-tuned EfficientNet-B0, Grad-CAM explanations, MLflow experiment tracking and a web interface."),
 ("Problem statement", "Synthetic and manipulated faces are increasingly realistic and easy to produce, while manual review does not scale. Journalists, platforms and individuals need automated aids that triage suspicious media — and that are honest about their uncertainty."),
 ("Motivation", "To learn and demonstrate an end-to-end, reproducible ML pipeline (data → model → tracking → evaluation → explanation → deployment) on a socially relevant problem."),
 ("Main objectives", "1) Build a leakage-free dataset pipeline. 2) Fine-tune EfficientNet-B0 in PyTorch. 3) Track at least three experiments in MLflow. 4) Evaluate with standard metrics. 5) Explain predictions with Grad-CAM. 6) Deliver image and video detection in a polished web app."),
 ("Why deepfake detection matters", "Deepfakes enable fraud, impersonation, harassment and disinformation. Detection tools help prioritise review and protect people — but only if their limits are understood."),
 ("Project workflow", "Prepare data → extract & crop faces → group-aware split → train 3 experiments → pick best by validation F1 → evaluate on test split → deploy checkpoint → inference with Grad-CAM."),
 ("Dataset information", "Designed for <b>FaceForensics++</b> and the <b>DeepFake Detection Challenge (DFDC)</b>, organised into REAL and FAKE classes. Both require accepting their licences; DeepLens does not redistribute data. A small <i>synthetic</i> development sample is provided only to test the pipeline and is never presented as research performance."),
 ("Model architecture", "ImageNet-pretrained EfficientNet-B0 with the classifier replaced by Dropout + Linear(1280→2). Classes: REAL = 0, FAKE = 1. Input 224 × 224, ImageNet normalisation."),
 ("PyTorch implementation", "Cross-entropy loss (optional label smoothing), Adam optimiser, configurable learning rate / batch size / epochs / dropout, best-checkpoint selection on validation F1, CPU or CUDA."),
 ("MLflow integration", "Experiment 'DeepLens-Deepfake-Detection' records parameters, per-epoch metrics, plots, classification report, Grad-CAM samples, checkpoints and the logged model."),
 ("Grad-CAM explainability", "Gradient-weighted class activation maps on the last convolutional block show influential regions for each prediction."),
 ("Image detection", "Validate → detect face → crop → 224×224 → normalise → EfficientNet-B0 → softmax → Grad-CAM → report."),
 ("Video detection", "Seek-based frame sampling → per-frame face detection and scoring → mean FAKE probability as the video estimate, with missing/multiple faces reported."),
]
for t, b in topics:
    with st.expander(t, expanded=t in ("Project introduction", "Problem statement")): st.markdown(b, unsafe_allow_html=True)
ui.section("System architecture")
pipe = "<i>→</i>".join(f'<span class="{"hl" if i in (5, 6) else ""}">{p}</span>' for i, p in enumerate(content.PIPELINE))
st.markdown(f'<div class="dl-pipe">{pipe}</div>', unsafe_allow_html=True)
ui.section("Project limitations")
ui.warn(content.LIMITS)
st.markdown("- Haar-cascade face detection can miss non-frontal, small or occluded faces.\n- Generalisation to unseen manipulation methods and heavy compression is limited.\n"
            "- Frame-level scores do not establish whole-video authenticity.\n- Grad-CAM shows influence, not proof.\n- Model quality depends entirely on the training data and the number of epochs.\n"
            "- Audio and lip-sync manipulation are not analysed.")
ui.section("Future improvements")
ui.cards([("eye", "Stronger face detectors", "Replace Haar cascades with a CNN/transformer face detector and face tracking."),
          ("layers", "Temporal models", "Add sequence models over frame embeddings to catch temporal inconsistencies."),
          ("chart", "Cross-dataset evaluation", "Test on datasets and manipulation methods unseen in training."),
          ("gauge", "Probability calibration", "Calibrate scores (temperature scaling) so probabilities better match reality."),
          ("shield", "Robustness", "Evaluate against compression, resizing and adversarial perturbations.")], 220)
