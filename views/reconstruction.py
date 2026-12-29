import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.theme import GOLD, TEAL, html, section, style_fig

DF = pd.DataFrame({
    "Model": ["FISTA-Net", "ResUNet", "U²-Net"],
    "PSNR": [15.70, 17.72, 17.49],
    "SSIM": [0.311, 0.390, 0.340],
    "MAE": [0.132, 0.101, 0.105],
    "MSE": [0.0294, 0.0184, 0.0195],
})
METRICS = {  # name: (higher_is_better, fmt, unit, blurb)
    "PSNR": (True, "{:.2f}", " dB", "Peak signal-to-noise ratio — overall fidelity."),
    "SSIM": (True, "{:.3f}", "", "Structural similarity — preservation of structure."),
    "MAE": (False, "{:.3f}", "", "Mean absolute error — average pixel deviation."),
    "MSE": (False, "{:.4f}", "", "Mean squared error — penalises large deviations."),
}


def _best(metric):
    hi = METRICS[metric][0]
    return DF.loc[DF[metric].idxmax() if hi else DF[metric].idxmin()]


def reconstruction_page():
    section("Module 01 · Reconstruction", "Light, <em>recovered.</em>",
            "Three networks reconstruct sharp specimen images from raw holograms. Here is how they compare.")

    cols = st.columns(4, gap="medium")
    for i, (m, (hi, fmt, unit, blurb)) in enumerate(METRICS.items()):
        b = _best(m)
        with cols[i]:
            html(f"""<div class="card winner" style="animation-delay:{i*.08}s">
                <div class="crown">BEST {m} {'↑' if hi else '↓'}</div>
                <div class="big">{b['Model']}</div>
                <div class="sub">{fmt.format(b[m])}{unit}</div></div>""")

    section("Comparison", "Metric by metric")
    tabs = st.tabs(list(METRICS))
    for tab, (m, (hi, fmt, unit, blurb)) in zip(tabs, METRICS.items()):
        with tab:
            st.caption(f"{blurb} {'Higher' if hi else 'Lower'} is better.")
            best = _best(m)["Model"]
            fig = go.Figure(go.Bar(
                x=DF["Model"], y=DF[m], text=[fmt.format(v) for v in DF[m]], textposition="outside",
                marker=dict(color=[GOLD if n == best else "#3a404c" for n in DF["Model"]],
                            line=dict(color="rgba(255,255,255,.12)", width=1))))
            fig.update_layout(yaxis_title=m + (f" ({unit.strip()})" if unit else ""), bargap=.45)
            fig.update_yaxes(range=[0, DF[m].max() * 1.2])
            st.plotly_chart(style_fig(fig, 360), use_container_width=True)

    section("Profile", "Overall shape",
            "Each metric normalised to 0–1 (error metrics inverted) so a larger area means a stronger reconstruction.")
    norm = DF.copy()
    for m, (hi, *_ ) in METRICS.items():
        lo, up = DF[m].min(), DF[m].max()
        norm[m] = (DF[m] - lo) / (up - lo) if hi else (up - DF[m]) / (up - lo)
    colors = ["#5a6170", GOLD, TEAL]
    fig = go.Figure()
    for i, row in norm.iterrows():
        vals = [row[m] for m in METRICS]
        fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=list(METRICS) + [list(METRICS)[0]], name=row["Model"],
                                      fill="toself", opacity=.55, line=dict(color=colors[i], width=2)))
    fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)",
                                 radialaxis=dict(visible=True, range=[0, 1], gridcolor="rgba(255,255,255,.08)", tickfont=dict(size=9)),
                                 angularaxis=dict(gridcolor="rgba(255,255,255,.08)")))
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        st.plotly_chart(style_fig(fig, 440), use_container_width=True)
    with right:
        st.dataframe(
            DF.style.format({"PSNR": "{:.2f}", "SSIM": "{:.3f}", "MAE": "{:.3f}", "MSE": "{:.4f}"})
              .highlight_max(subset=["PSNR", "SSIM"], color="rgba(212,180,131,.25)")
              .highlight_min(subset=["MAE", "MSE"], color="rgba(212,180,131,.25)"),
            hide_index=True, use_container_width=True)
        html("""<div class="card" style="margin-top:1rem"><div class="idx">TAKEAWAY</div>
            <p style="margin-top:.6rem">ResUNet leads on all four metrics, with U²-Net a close second. FISTA-Net trails on this benchmark.</p></div>""")
