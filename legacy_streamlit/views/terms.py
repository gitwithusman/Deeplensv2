import streamlit as st
import config
from deeplens import ui

ui.page_hero("LEGAL", "Terms and Conditions", "Please read before using DeepLens. Last updated: December 2026.")
ui.warn("DeepLens is an <b>AI-assisted analysis tool</b>. Its results are model estimates and must <b>not</b> be treated as definitive forensic or legal proof.")
contact = f"<a href='mailto:{config.CONTACT_EMAIL}'>{config.CONTACT_EMAIL}</a>" if config.CONTACT_EMAIL else "the person running this installation"
S = [
 ("1. Acceptance of terms", "By using DeepLens you agree to these terms. If you do not agree, do not use the application."),
 ("2. Platform purpose", "DeepLens is an educational demonstration of deepfake-detection techniques (face detection, EfficientNet-B0 classification, Grad-CAM, MLflow tracking). It is provided for learning, research and demonstration."),
 ("3. Appropriate use", "Use DeepLens lawfully and respectfully, for example to study detection methods or to screen your own or properly authorised media. Do not use results to harass, defame, discriminate against or accuse any person."),
 ("4. User responsibilities", "You are responsible for the media you upload and for having the right to process it, including the consent and privacy of people who appear in it. You are responsible for how you interpret and use any output."),
 ("5. Uploaded media requirements", f"Images: JPG/JPEG/PNG up to {config.MAX_IMAGE_MB} MB. Videos: MP4/AVI/MOV up to {config.MAX_VIDEO_MB} MB and {config.MAX_VIDEO_SECONDS} seconds. Media should show a clear face. Do not upload unlawful content, including any sexual content involving minors."),
 ("6. AI prediction limitations", "Outputs are probabilistic estimates. DeepLens does not detect every deepfake, can mislabel authentic media as FAKE and manipulated media as REAL, and cannot determine who created a file or why."),
 ("7. Model accuracy limitations", "Accuracy depends on the training data, face visibility, compression, lighting and manipulation method. A model trained on the synthetic development sample has no research value. Displayed metrics describe a specific held-out test split and may not apply to your media."),
 ("8. Intellectual property", "The DeepLens source code and design belong to its author(s) as an academic project. Uploaded media remains yours. Third-party components keep their own licences (PyTorch, torchvision, OpenCV, MLflow, Streamlit, Plotly, Three.js and others)."),
 ("9. Third-party datasets and services", "FaceForensics++ and DFDC are owned by their respective creators and are used subject to their licences; DeepLens does not redistribute them. External services (Google Fonts, cdnjs) are used to render the interface under their own terms."),
 ("10. Prohibited activities", "Do not attempt to break or overload the service, upload malware, reverse the privacy of individuals, use outputs to deceive, or present a DeepLens result as certain proof."),
 ("11. Limitation of liability", "The software is provided “as is” without warranties of any kind. To the maximum extent permitted by law, the authors are not liable for any loss or decision arising from use of, or reliance on, DeepLens."),
 ("12. Changes to terms", "These terms may be updated as the project evolves; continued use means you accept the updated terms."),
 ("13. Contact", f"Questions about these terms: {contact}."),
]
for t, b in S:
    st.markdown(f"<div class='dl-card dl-reveal' style='margin-bottom:.8rem'><h4>{t}</h4><p>{b}</p></div>", unsafe_allow_html=True)
