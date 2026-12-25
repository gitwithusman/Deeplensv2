import streamlit as st
from deeplens import ui, content

ui.page_hero("FEATURES", "Features", "A complete deepfake-detection workflow: from validated upload to explained prediction and downloadable report.")
ui.cards(content.FEATURES, 270)
ui.section("Under the hood", "What each capability is built from.")
ui.cards([
    ("shield", "Safe uploads", "Type, size, readability and video duration are validated before any model runs. Corrupt or oversized files get a clear message."),
    ("target", "Honest face handling", "If no face is found, DeepLens says so instead of producing an unreliable prediction. In video, frames without faces are skipped and counted."),
    ("layers", "Leak-free evaluation", "Datasets are split by source video, never by random frame, and the code asserts no video appears in more than one split."),
    ("bolt", "Fast & memory-safe", "The model is cached once per server; videos are streamed with seeking and capped by duration, size and frame count."),
    ("lock", "Privacy-aware", "Uploads are processed in memory or a temporary file that is deleted afterwards. Only analysis metadata is kept locally."),
    ("db", "Real data only", "Dashboard counters, metrics and experiment tables come from real analyses and real MLflow runs — never from placeholders."),
], 270)
ui.section("Technology stack")
ui.tech_cards(content.TECH)
ui.section("Educational background")
ui.cards(content.EDU, 300)
