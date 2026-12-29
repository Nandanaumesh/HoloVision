import streamlit as st

# Register CIDBlock for checkpoint loading (must precede model use)
import __main__
from models.detection_model import CIDBlock
__main__.CIDBlock = CIDBlock

from utils.theme import html, inject_css

st.set_page_config(page_title="HoloVision AI", page_icon="🔬", layout="wide", initial_sidebar_state="collapsed")
inject_css()

html('<div class="brand"><div class="dot"></div><span>HoloVision</span></div>')

PAGES = ["Home", "Reconstruction", "Detection", "Dataset", "Journey", "Models"]
page = st.radio("Navigation", PAGES, horizontal=True, label_visibility="collapsed")

if page == "Home":
    from views.pages import home_page; home_page()
elif page == "Reconstruction":
    from views.reconstruction import reconstruction_page; reconstruction_page()
elif page == "Detection":
    from views.detection import detection_page; detection_page()
elif page == "Journey":
    from views.pages import journey_page; journey_page()
elif page == "Dataset":
    from views.pages import dataset_page; dataset_page()
else:
    from views.pages import model_info_page; model_info_page()

html('<div class="foot">Deep learning–based reconstruction &amp; identification of underwater plankton</div>')
