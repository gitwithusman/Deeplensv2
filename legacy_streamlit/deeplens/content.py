"""Shared copy used across several pages (kept in one place so pages never drift apart)."""

FEATURES = [
    ("scan", "AI Image Detection", "Upload a JPG/PNG face photo. DeepLens detects and crops the face, classifies it with EfficientNet-B0 and returns REAL / FAKE probabilities."),
    ("video", "Video Deepfake Analysis", "Frames are sampled with configurable spacing, faces are analysed frame by frame and combined into a documented video-level estimate."),
    ("cpu", "EfficientNet-B0 Deep Learning", "An ImageNet-pretrained EfficientNet-B0 fine-tuned in PyTorch for two classes (REAL, FAKE) using transfer learning."),
    ("flame", "Grad-CAM Explainability", "Heatmaps over the last convolutional block show which face regions influenced the prediction."),
    ("flask", "MLflow Experiment Tracking", "Every training run logs hyper-parameters, metrics, plots, Grad-CAM samples and the model so runs can be compared."),
    ("chart", "Model Performance Evaluation", "Accuracy, precision, recall, F1, ROC-AUC, log loss, confusion matrix and ROC curve — computed on a held-out, video-grouped test split."),
    ("gauge", "Confidence Score Visualization", "Softmax probabilities are shown as an animated REAL-vs-FAKE bar. They are model scores, never certainty."),
    ("file", "Downloadable Analysis Reports", "Download JSON (machine-readable) or TXT (human-readable) reports with the prediction, model version and timestamp."),
]

STEPS = [
    ("upload", "Upload Image or Video", "Drag and drop a JPG/PNG image or an MP4/AVI/MOV video."),
    ("shield", "Validate Uploaded Media", "File type, size, readability and (for video) duration/frame-rate are checked first."),
    ("scan", "Detect & Extract Faces", "OpenCV locates the largest face and crops it with a safety margin."),
    ("layers", "Preprocess Facial Images", "Resize to 224 × 224, scale to 0-1 and normalise with the training statistics."),
    ("cpu", "Analyze with EfficientNet-B0", "The saved PyTorch checkpoint runs inference on CPU or CUDA."),
    ("gauge", "Calculate REAL / FAKE Probabilities", "Softmax converts the two logits into class probabilities."),
    ("flame", "Generate Grad-CAM Explanation", "Gradients of the predicted class highlight influential regions."),
    ("file", "Display Results & Export Report", "Results are shown with context and can be downloaded as JSON or TXT."),
]

TECH = [
    ("Py", "Python", "Glue language for the pipeline, training and web app.", "#3b82f6", "#facc15"),
    ("Pt", "PyTorch", "Deep-learning framework for training and inference.", "#ef4444", "#f97316"),
    ("EN", "EfficientNet-B0", "Compact CNN backbone used with transfer learning.", "#22d3ee", "#3b82f6"),
    ("ML", "MLflow", "Experiment tracking, artifacts and model logging.", "#0ea5e9", "#6366f1"),
    ("CV", "OpenCV", "Face detection, image/video I/O and frame sampling.", "#22c55e", "#14b8a6"),
    ("Np", "NumPy", "Array maths for preprocessing and metrics.", "#38bdf8", "#6366f1"),
    ("Pd", "Pandas", "Tabular handling of splits, runs and history.", "#8b5cf6", "#ec4899"),
    ("Sk", "Scikit-learn", "Evaluation metrics, ROC curve, confusion matrix.", "#f59e0b", "#ef4444"),
    ("Mp", "Matplotlib", "Training/evaluation plots saved as MLflow artifacts.", "#06b6d4", "#3b82f6"),
    ("GC", "Grad-CAM", "Gradient-weighted class activation maps.", "#fb7185", "#f59e0b"),
    ("St", "Streamlit", "Interactive web application with a custom design system.", "#ef4444", "#fb7185"),
]

EDU = [
    ("eye", "Understanding Deepfakes", "Deepfakes are images, audio or video synthesised or altered by deep generative models (for example face swaps, GAN or diffusion-generated faces) so that a person appears to say or do something they did not."),
    ("image", "Real vs AI-Manipulated Media", "Authentic media carry sensor noise, lighting and compression patterns of a real capture. Manipulated faces can leave blending seams, texture/frequency inconsistencies or odd geometry — but good fakes may leave very few of these traces."),
    ("net", "How Deepfake Detection Works", "A classifier learns statistical differences between labelled REAL and FAKE faces. At inference it outputs a probability; it does not 'know' the origin of a file, it estimates how similar it is to what it learned."),
    ("scan", "The Role of Computer Vision", "Computer vision finds the face, normalises scale and pose, and extracts frames from video so the neural network sees consistent inputs."),
    ("flame", "Explainable Artificial Intelligence", "Grad-CAM shows where the network looked. This helps humans sanity-check behaviour (for example, a model reacting to a background rather than the face), but it is an interpretation, not proof."),
    ("shield", "Importance of Digital Forensics", "Automated screening can help triage suspicious media, but trustworthy conclusions need provenance checks, metadata review, source verification and human expertise alongside model output."),
]

LIMITS = ("DeepLens provides <b>model-based estimates, not guaranteed proof</b> of authenticity or manipulation. It cannot detect every deepfake, "
          "its accuracy depends on the training data, face visibility, compression and the manipulation method, and a high probability is not certainty. "
          "Do not use a DeepLens result as the sole basis for accusing, punishing or legally implicating anyone.")

GRADCAM_NOTE = ("Grad-CAM highlights image regions that influenced the model's prediction. These highlighted regions provide an interpretation of model "
                "behavior and do not independently establish whether an image is authentic or manipulated.")

PIPELINE = ["Dataset (FF++ / DFDC)", "Frame extraction", "Face detection + crop", "Resize 224×224 + normalise", "Group-aware split",
            "EfficientNet-B0 (PyTorch)", "MLflow tracking", "Best checkpoint", "Inference + Grad-CAM", "Streamlit app"]
