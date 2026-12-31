import streamlit as st
import config
from deeplens import ui

ui.page_hero("CONTACT", "Contact", "DeepLens is an academic project. Questions, feedback and bug reports are welcome.")
c1, c2 = st.columns([1.2, 1])
with c1:
    if config.CONTACT_EMAIL:
        st.markdown(f"<div class='dl-card'>{ui.icon('mail')}<h4>Email</h4><p><a href='mailto:{config.CONTACT_EMAIL}'>{config.CONTACT_EMAIL}</a></p></div>", unsafe_allow_html=True)
    else:
        ui.note("No public contact address is configured. Set <code>CONTACT_EMAIL</code> in <code>config.py</code>.")
    st.write("")
    ui.cards([("book", "Documentation", "Installation, execution and troubleshooting are in the Documentation page."),
              ("info", "FAQs", "Answers to common questions about accuracy, privacy and limits.")], 240)
with c2:
    st.markdown("<div class='dl-card'><h4>Project information</h4><p>" + config.APP_TITLE + "<br>" + config.ACADEMIC_LINE + "<br>No social-media accounts or institutional affiliations are claimed.</p></div>", unsafe_allow_html=True)
    st.write("")
    with st.container(key="btn-c1"): st.page_link("views/privacy.py", label="Privacy Policy")
    with st.container(key="ghost-c2"): st.page_link("views/terms.py", label="Terms and Conditions")
    with st.container(key="ghost-c3"): st.page_link("views/faq.py", label="FAQs")
