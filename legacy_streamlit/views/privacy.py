import streamlit as st
import config
from deeplens import ui

ui.page_hero("LEGAL", "Privacy Policy", "How this DeepLens installation actually handles your data. Last updated: December 2026.")
contact = f"<a href='mailto:{config.CONTACT_EMAIL}'>{config.CONTACT_EMAIL}</a>" if config.CONTACT_EMAIL else "the person running this installation"
S = [
 ("1. Introduction", "DeepLens is an academic Programming for AI project. This policy describes what the software in this repository does with data. Whoever hosts an instance is responsible for that instance; if you use someone else's deployment, ask them about their hosting practices."),
 ("2. Information collected", "DeepLens collects only what you give it: the image or video you upload and the options you choose (such as frame spacing). It does not ask for names, accounts or contact details and does not use analytics or advertising trackers."),
 ("3. Uploaded image and video processing", "<b>Images</b> are held in the server's memory by Streamlit while your session is active and are decoded in memory; DeepLens does not write them to disk. <b>Videos</b> are written to a temporary file on the server so OpenCV can read frames, and that file is deleted when the analysis ends (including when it fails). Faces are cropped and analysed in memory."),
 ("4. File storage and deletion", "Uploaded media is <b>not intentionally stored</b>. Reports (JSON/TXT) are generated in memory and sent to your browser for download; DeepLens keeps no server copy. Because uploads pass through server memory and temporary files, you should not upload content you do not have the right to process, and operators of a hosted instance may have infrastructure-level logs outside DeepLens's control."),
 ("5. Data that is kept", "After each analysis DeepLens appends one line of <b>metadata</b> to <code>data/history.jsonl</code> on the server: time, file name, type, prediction, FAKE probability, number of faces/frames, processing time and model version. This powers the Dashboard. No pixels or face crops are stored. The Dashboard's “Clear analysis history” button deletes this file; the operator can also delete it manually. Session counters live in your browser session only."),
 ("6. Data processing", "All inference runs on the machine hosting the app using the local PyTorch model. Uploaded media is not sent to any AI API or external model service."),
 ("7. Third-party services", "To render the interface your browser loads fonts from <b>Google Fonts</b> and the 3D lens library (Three.js) from <b>cdnjs.cloudflare.com</b>; those providers receive your IP address and standard request headers under their own policies. Training (not normal use) may download ImageNet weights from PyTorch's servers. Datasets such as FaceForensics++ and DFDC are governed by their own licences."),
 ("8. MLflow tracking information", "MLflow stores <i>training</i> experiment data (hyper-parameters, metrics, plots, Grad-CAM samples taken from the <i>training dataset</i>, model files) in a local SQLite file and an artifacts folder. Uploads you make in the scanners are <b>not</b> logged to MLflow."),
 ("9. Cookies", "DeepLens does not set its own cookies. Streamlit keeps your session via its connection to the server and may use browser storage needed for the framework to work."),
 ("10. Data security", "DeepLens validates file type and size and removes temporary video files, but it provides no encryption of its own. Use HTTPS and access controls when deploying beyond your own computer. No system is perfectly secure, and no absolute security guarantee is made."),
 ("11. Data sharing", "DeepLens does not sell or share your uploads or history with third parties. Anything you download is yours to handle responsibly."),
 ("12. Your rights", "You can stop using the app at any time, close the page to end your session, clear the analysis history from the Dashboard, and ask the operator to delete <code>data/history.jsonl</code>. Rights under laws such as GDPR depend on your jurisdiction and on who operates the instance."),
 ("13. Policy updates", "This policy may change when the software changes; the date above shows the latest revision."),
 ("14. Contact", f"Questions about privacy: {contact}."),
]
for t, b in S:
    st.markdown(f"<div class='dl-card dl-reveal' style='margin-bottom:.8rem'><h4>{t}</h4><p>{b}</p></div>", unsafe_allow_html=True)
