import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.theme import GOLD, TEAL, html, section, stat, style_fig

# Single source of truth — edit these once.
N_IMAGES, N_CLASSES = "10,500", "36"


def home_page():
    html("""<div class="hero"><div class="rings"><i></i><i></i><i></i></div>
        <div class="eyebrow">Holographic microscopy · Deep learning</div>
        <h1>See the ocean's<br><em>smallest life.</em></h1>
        <p>HoloVision AI reconstructs holograms into sharp images and identifies underwater plankton — from raw light to labelled specimen.</p></div>""")

    c = st.columns(4, gap="medium")
    for i, (v, l) in enumerate([(N_IMAGES, "Dataset images"), (N_CLASSES, "Plankton classes"), ("2", "Deep-learning tasks"), ("3+4", "Models compared")]):
        with c[i]:
            stat(v, l, i * .1)

    section("Pipeline", "Two modules, one vision.")
    a, b = st.columns(2, gap="large")
    with a:
        html("""<div class="card"><div class="idx">01 — RECONSTRUCTION</div><h3>Hologram to image</h3>
            <p>Deep reconstruction networks recover clean, focused microscopy images from holographic recordings, benchmarked on PSNR, SSIM, MAE and MSE.</p>
            <div class="flow"><b>Hologram</b><s>→</s><b>Reconstruction net</b><s>→</s><b>Image</b></div></div>""")
    with b:
        html("""<div class="card" style="animation-delay:.12s"><div class="idx">02 — DETECTION</div><h3>Image to identity</h3>
            <p>Four detectors — YOLO11n, RT-DETR-L and two CID-enhanced models — find and classify plankton in XPaste images. Run one, or compare all.</p>
            <div class="flow"><b>XPaste image</b><s>→</s><b>YOLO11s / RT-DETR</b><s>→</s><b>Bounding boxes</b></div></div>""")


def dataset_page():
    section("Data", "The dataset", "Holographic microscopy and plankton imagery powering both tasks.")
    c = st.columns(3, gap="medium")
    with c[0]: stat("10,500", "Total images")
    with c[1]: stat(N_CLASSES, "Classes", .1)
    with c[2]: stat("1,050", "Detection training images", .2)

    left, right = st.columns([1, 1.2], gap="large")
    df = pd.DataFrame({"Split": ["Training", "Validation", "Testing"], "Samples": [1050, 225, 225]})
    with left:
        st.dataframe(df, hide_index=True, use_container_width=True)
    with right:
        fig = go.Figure(go.Pie(labels=df["Split"], values=df["Samples"], hole=.7, textinfo="percent",
                               marker=dict(colors=[GOLD, TEAL, "#4a505c"], line=dict(color="#07090d", width=3))))
        fig.update_layout(title="Detection split (X-Paste)")
        st.plotly_chart(style_fig(fig, 320), use_container_width=True)


MODEL_GROUPS = [
    ("Reconstruction", "Hologram to image", [
        ("FISTA", "The classical baseline. It improves the image step by step and uses momentum to converge faster. It has no neural network."),
        ("FISTA-Net", "FISTA unrolled into 9 network stages. Small convolution layers learn the clean-up step instead of using a hand-set threshold."),
        ("ResUNet", "A U-shaped encoder-decoder with residual shortcuts, which make training easier and help keep detail. Our best reconstruction scores."),
        ("U²-Net", "A U-Net built from smaller U-shaped blocks, so it sees both fine detail and wider context."),
    ]),
    ("Detection baselines", "Standard detectors we compared", [
        ("YOLOv8s", "A one-stage detector that predicts boxes and classes in a single pass, without anchor boxes. It is small and fast."),
        ("YOLO11s", "A newer YOLO with more efficient feature blocks and spatial attention. It has fewer parameters than YOLOv8s."),
        ("Faster R-CNN", "A two-stage detector. It first proposes likely regions, then classifies and refines each one. It was the slowest here."),
        ("RT-DETR-L", "A real-time transformer detector with a CNN backbone. It predicts objects directly, so it needs no non-maximum suppression."),
    ]),
    ("Our improved detectors", "CID: Context-Interference Decoupling", [
        ("YOLO11s + CID", "YOLO11s with a CID block. A learned mask separates likely organisms from background, processes each path, then combines them."),
        ("RT-DETR-L + CID", "The same CID idea added to RT-DETR-L, to reduce the effect of noisy background. Our best detection scores."),
    ]),
]


def model_info_page():
    section("Architecture", "Under the hood", "Every model we used, in plain words.")
    for title, subtitle, models in MODEL_GROUPS:
        section(title, subtitle)
        for i in range(0, len(models), 2):
            for col, (name, text) in zip(st.columns(2, gap="large"), models[i:i + 2]):
                with col:
                    html(f'<div class="card" style="margin-bottom:1rem"><h3>{name}</h3><p>{text}</p></div>')


def journey_page():
    section("Project", "Our journey", "What we did, from reading papers to a working app.")
    for i, (title, text) in enumerate([
        ("Study", "Holographic microscopy and 12 research papers."),
        ("Data", "MP-36 for reconstruction, X-Paste for detection."),
        ("Reconstruction", "Compared FISTA-Net, ResUNet and U²-Net."),
        ("Baselines", "YOLOv8s, YOLO11s, Faster R-CNN and RT-DETR-L."),
        ("Our change", "Added a CID block to YOLO11s and RT-DETR-L."),
        ("Application", "Built HoloVision AI to run the models live."),
    ]):
        html(f'<div class="card" style="margin-bottom:1rem"><div class="idx">{i + 1:02d}</div><h3>{title}</h3><p>{text}</p></div>')
