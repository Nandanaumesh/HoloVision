import io
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from models.detection_model import MODELS, detect_objects
from utils.theme import GOLD, TEAL, html, section, style_fig
from utils.visualization import class_color, draw_detections

YOLO_BASE, DETR_BASE = "YOLO11n", "RT-DETR-L"
YOLO, DETR = "YOLO11s + CID", "RT-DETR-L + CID"
ALL_MODELS = [YOLO_BASE, DETR_BASE, YOLO, DETR]
COMPARE = "Compare all"
MODEL_COLOR = {YOLO_BASE: "#8ab4ff", DETR_BASE: "#ff7a90", YOLO: GOLD, DETR: TEAL}
BLURB = {
    YOLO_BASE: "Baseline YOLO11 nano, without the CID block. The smallest and lightest of the four.",
    DETR_BASE: "Baseline RT-DETR-L transformer detector, without the CID block.",
    YOLO: "Compact and fast — a CNN detector with a Context-Interference Decoupling block.",
    DETR: "Transformer detector with end-to-end set prediction (no NMS), plus a CID block in the backbone.",
    COMPARE: "Run all four detectors on the same image and compare them side by side.",
}

BENCH = pd.DataFrame({
    "Model": ["YOLOv8s", "YOLO11s", "Faster R-CNN", "RT-DETR-L"],
    "Precision": [0.655, 0.593, 0.522, 0.715],
    "Recall": [0.538, 0.595, 0.619, 0.670],
    "mAP@50": [0.597, 0.623, 0.522, 0.714],
    "mAP@50-95": [0.484, 0.497, 0.355, 0.608],
    "Params (M)": [11.15, 9.43, 43.43, 32.88],
    "GFLOPs": [28.7, 21.5, 22.5, 21.7],
    "FPS": [41.5, 31.15, 7.20, 39.86],
    "Size (MB)": [21.46, 36.0, 66.04, 63.23],
})
HILITE = {"YOLO11s": GOLD, "RT-DETR-L": TEAL}


def _slug(name):
    return name.lower().replace(" + ", "_").replace("-", "").replace(" ", "_")


def _avg(results):
    return sum(r["confidence"] for r in results) / len(results) if results else None


def _mini_stats(run):
    avg = _avg(run["results"])
    html(f"""<div style="display:flex;gap:.7rem;margin:.8rem 0">
      <div class="stat" style="flex:1;padding:1rem"><div class="v" style="font-size:1.8rem">{len(run['results'])}</div><div class="l">Objects</div></div>
      <div class="stat" style="flex:1;padding:1rem"><div class="v" style="font-size:1.8rem">{f'{avg:.0%}' if avg else '—'}</div><div class="l">Avg conf</div></div>
      <div class="stat" style="flex:1;padding:1rem"><div class="v" style="font-size:1.8rem">{run['ms']:.0f}<span style="font-size:.9rem"> ms</span></div><div class="l">Inference</div></div></div>""")


def _png(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _results_table(results):
    df = pd.DataFrame(results)
    df["bbox"] = df["bbox"].astype(str)
    st.dataframe(df, use_container_width=True, hide_index=True,
                 column_config={"confidence": st.column_config.ProgressColumn("confidence", min_value=0, max_value=1, format="%.2f")})


def _render_single(img, name, run):
    results = run["results"]
    out = draw_detections(img, results)
    a, b = st.columns([1.6, 1], gap="large")
    with a:
        st.image(out, use_container_width=True)
        st.download_button("Download annotated image", _png(out), f"detections_{_slug(name)}.png", "image/png")
    with b:
        _mini_stats(run)
        if results:
            counts = pd.DataFrame(results)["class"].value_counts().reset_index()
            counts.columns = ["class", "count"]
            fig = go.Figure(go.Pie(labels=counts["class"], values=counts["count"], hole=.68, textinfo="none",
                                   marker=dict(colors=[class_color(c) for c in counts["class"]], line=dict(color="#07090d", width=3))))
            fig.update_layout(title="Composition")
            st.plotly_chart(style_fig(fig, 300), use_container_width=True)
    if results:
        with st.expander("All detections"):
            _results_table(results)


def _render_compare(img, runs):
    # 2 x 2 grid: baselines on top, CID models underneath
    cols = [*st.columns(2, gap="large"), *st.columns(2, gap="large")]
    for col, name in zip(cols, ALL_MODELS):
        run = runs[name]
        with col:
            html(f'<div class="eyebrow" style="color:{MODEL_COLOR[name]}">● {name}</div>')
            out = draw_detections(img, run["results"])
            st.image(out, use_container_width=True)
            _mini_stats(run)
            st.download_button("Download", _png(out), f"detections_{_slug(name)}.png", "image/png", key=f"dl_{name}")

    section("Head to head", "Where they agree",
            "Per-class counts for each model on this image.")
    frames = []
    for name in ALL_MODELS:
        r = runs[name]["results"]
        if r:
            c = pd.DataFrame(r)["class"].value_counts().reset_index()
            c.columns = ["class", "count"]
            c["Model"] = name
            frames.append(c)
    if frames:
        fig = px.bar(pd.concat(frames), x="class", y="count", color="Model", barmode="group", color_discrete_map=MODEL_COLOR)
        fig.update_layout(xaxis_title=None, yaxis_title="detections")
        st.plotly_chart(style_fig(fig, 380), use_container_width=True)
    else:
        st.info("No model found anything at this threshold — try lowering it.")
    for tab, name in zip(st.tabs(list(runs)), runs):
        with tab:
            if runs[name]["results"]:
                _results_table(runs[name]["results"])
            else:
                st.caption("No detections.")


def detection_page():
    section("Module 02 · Detection", "Plankton, <em>identified.</em>",
            "Upload an XPaste plankton image and choose a detector — or run all four and compare.")

    choice = st.radio("Model", [*ALL_MODELS, COMPARE], horizontal=True, label_visibility="collapsed", key="det_model")
    html(f'<div class="sub" style="text-align:center;margin:.7rem 0 1.6rem">{BLURB[choice]}</div>')

    left, right = st.columns([1, 1.15], gap="large")
    with left:
        up = st.file_uploader("XPaste image", type=["png", "jpg", "jpeg"], label_visibility="collapsed")
        sample = st.toggle("Use sample image")
        conf = st.slider("Confidence threshold", 0.05, 0.95, 0.50, 0.05)
        go_btn = st.button("Run detection", use_container_width=True)

    src = up or (Path(__file__).parent.parent / "samples" / "plankton.png" if sample else None)
    image = Image.open(src).convert("RGB") if src else None
    with right:
        if image is not None:
            st.image(image, caption=f"Input · {image.width}×{image.height}px", use_container_width=True)
        else:
            html('<div class="placeholder"><div class="ring"></div><div>Your image will appear here</div></div>')

    if go_btn:
        if image is None:
            st.warning("Please upload an image first.")
        else:
            names = ALL_MODELS if choice == COMPARE else [choice]
            runs = {}
            try:
                for n in names:
                    with st.spinner(f"Running {n}…"):
                        res, m = detect_objects(image, confidence_threshold=conf, model_name=n)
                        runs[n] = {"results": res, "ms": m["Inference (ms)"]}
                st.session_state["det"] = {"img": image, "runs": runs, "conf": conf}
            except Exception as e:
                st.error(f"Detection failed: {e}")

    det = st.session_state.get("det")
    if det:
        runs, img = det["runs"], det["img"]
        if len(runs) > 1:
            section("Result", "Side by side", f"Threshold {det['conf']:.0%} · same image, all four detectors.")
            _render_compare(img, runs)
        else:
            name, run = next(iter(runs.items()))
            section("Result", f"{name}", f"Threshold {det['conf']:.0%} · {len(run['results'])} organisms found.")
            _render_single(img, name, run)

    # ---------------- benchmarks ----------------
    section("Benchmarks", "The detector line-up",
            "Baseline detectors on the held-out set. Both deployed architectures — YOLO11s and RT-DETR-L — are highlighted. "
            "(Figures are for the base architectures, before the CID block.)")

    st.markdown("**Our CID models (validation set, saved in each checkpoint)**")
    st.dataframe(pd.DataFrame({"Model": [YOLO, DETR], "Precision": [0.683, 0.774], "Recall": [0.692, 0.753],
                               "mAP@50": [0.720, 0.789], "mAP@50-95": [0.628, 0.700]}),
                 hide_index=True, use_container_width=True)

    t1, t2, t3 = st.tabs(["Accuracy", "Efficiency", "Trade-off"])
    colour = lambda n: HILITE.get(n, "#3a404c")
    with t1:
        m = BENCH.melt(id_vars="Model", value_vars=["Precision", "Recall", "mAP@50", "mAP@50-95"])
        fig = px.bar(m, x="variable", y="value", color="Model", barmode="group",
                     color_discrete_map={"YOLOv8s": "#4a505c", "YOLO11s": GOLD, "Faster R-CNN": "#2e333c", "RT-DETR-L": TEAL})
        fig.update_layout(xaxis_title=None, yaxis_title=None)
        st.plotly_chart(style_fig(fig, 380), use_container_width=True)
        st.dataframe(BENCH[["Model", "Precision", "Recall", "mAP@50", "mAP@50-95"]], hide_index=True, use_container_width=True)
    with t2:
        c1, c2 = st.columns(2)
        for col, metric, title in [(c1, "FPS", "Inference speed (FPS)"), (c2, "GFLOPs", "Compute (GFLOPs)")]:
            with col:
                fig = go.Figure(go.Bar(x=BENCH["Model"], y=BENCH[metric], marker_color=[colour(n) for n in BENCH["Model"]]))
                fig.update_layout(title=title)
                st.plotly_chart(style_fig(fig, 320), use_container_width=True)
        st.dataframe(BENCH[["Model", "Params (M)", "GFLOPs", "FPS", "Size (MB)"]], hide_index=True, use_container_width=True)
    with t3:
        fig = go.Figure(go.Scatter(
            x=BENCH["FPS"], y=BENCH["mAP@50-95"], mode="markers+text", text=BENCH["Model"], textposition="top center",
            marker=dict(size=BENCH["Params (M)"] * 1.6, color=[colour(n) if n in HILITE else "#5a6170" for n in BENCH["Model"]],
                        opacity=.85, line=dict(color="#fff", width=1))))
        fig.update_layout(title="Accuracy vs speed · bubble = parameters", xaxis_title="FPS →", yaxis_title="mAP@50-95 →")
        st.plotly_chart(style_fig(fig, 420), use_container_width=True)
