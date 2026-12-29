"""HoloVision AI - design system (CSS + small HTML helpers + plotly style)."""
import streamlit as st

GOLD = "#d4b483"
TEAL = "#5fd1c4"
MUTED = "#8b8f98"
INK = "#e8e6e1"


def html(s: str):
    """Render raw HTML safely (strips indentation so markdown never treats it as code)."""
    cleaned = "\n".join(line.strip() for line in s.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def inject_css():
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,300;9..144,400;9..144,500&family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root{
  --bg:#07090d; --surface:rgba(255,255,255,.028); --line:rgba(255,255,255,.08);
  --gold:#d4b483; --teal:#5fd1c4; --ink:#e8e6e1; --muted:#8b8f98;
}
html, body, [class*="css"], .stApp { font-family:'Inter',sans-serif; color:var(--ink); }
.stApp{
  background:
    radial-gradient(1100px 600px at 85% -10%, rgba(95,209,196,.10), transparent 60%),
    radial-gradient(900px 600px at -10% 10%, rgba(212,180,131,.08), transparent 60%),
    var(--bg);
}
.stApp::before{content:"";position:fixed;inset:0;pointer-events:none;z-index:0;opacity:.035;
 background-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='160' height='160'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='.9' numOctaves='2'/></filter><rect width='100%' height='100%' filter='url(%23n)'/></svg>");}

header[data-testid="stHeader"], footer, [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], #MainMenu{display:none !important;}
.block-container{max-width:1240px;padding-top:1.4rem;padding-bottom:5rem;}

h1,h2,h3{font-family:'Fraunces',serif !important;font-weight:400 !important;letter-spacing:-.01em;color:var(--ink);}

/* ---------- NAV (radio as pills) ---------- */
div[data-testid="stRadio"] > label{display:none;}
div[role="radiogroup"]{gap:.35rem;justify-content:center;flex-wrap:wrap;
  background:rgba(255,255,255,.03);border:1px solid var(--line);border-radius:999px;padding:.35rem;
  backdrop-filter:blur(14px);width:fit-content;margin:0 auto;}
div[role="radiogroup"] label{padding:.5rem 1.15rem;border-radius:999px;cursor:pointer;transition:.25s;margin:0 !important;}
div[role="radiogroup"] label > div:first-child{display:none;}
div[role="radiogroup"] label p{font-size:.84rem;letter-spacing:.04em;color:var(--muted);}
div[role="radiogroup"] label:hover p{color:var(--ink);}
div[role="radiogroup"] label:has(input:checked){background:linear-gradient(135deg,rgba(212,180,131,.22),rgba(212,180,131,.06));box-shadow:inset 0 0 0 1px rgba(212,180,131,.45);}
div[role="radiogroup"] label:has(input:checked) p{color:var(--gold);font-weight:500;}

.brand{display:flex;align-items:center;justify-content:center;gap:.7rem;margin:.2rem 0 1rem;}
.brand .dot{width:9px;height:9px;border-radius:50%;background:var(--gold);box-shadow:0 0 18px var(--gold);animation:pulse 3s infinite;}
.brand span{font-family:'Fraunces',serif;font-size:1.25rem;letter-spacing:.32em;text-transform:uppercase;}

/* ---------- hero ---------- */
.hero{position:relative;padding:5.5rem 0 4rem;text-align:center;overflow:hidden;animation:rise 1s both;}
.eyebrow{font-family:'JetBrains Mono',monospace;font-size:.72rem;letter-spacing:.28em;text-transform:uppercase;color:var(--gold);}
.hero h1{font-size:clamp(2.8rem,7vw,5.6rem);line-height:1.02;margin:1rem 0 1.2rem;
  background:linear-gradient(180deg,#fff 20%,#b9b4a8 100%);-webkit-background-clip:text;color:transparent;}
.hero h1 em{font-style:italic;background:linear-gradient(120deg,var(--gold),var(--teal));-webkit-background-clip:text;color:transparent;}
.hero p{max-width:640px;margin:0 auto;color:var(--muted);font-size:1.05rem;line-height:1.75;font-weight:300;}
.rings{position:absolute;left:50%;top:48%;width:0;height:0;z-index:-1;}
.rings i{position:absolute;left:0;top:0;border:1px solid rgba(212,180,131,.14);border-radius:50%;transform:translate(-50%,-50%);animation:spin 40s linear infinite;}
.rings i:nth-child(1){width:380px;height:380px;}
.rings i:nth-child(2){width:620px;height:620px;border-color:rgba(95,209,196,.10);animation-duration:70s;animation-direction:reverse;}
.rings i:nth-child(3){width:880px;height:880px;border-style:dashed;border-color:rgba(255,255,255,.05);animation-duration:110s;}
.rings i::after{content:"";position:absolute;top:-4px;left:50%;width:7px;height:7px;border-radius:50%;background:var(--teal);box-shadow:0 0 14px var(--teal);}
.rings i:nth-child(1)::after{background:var(--gold);box-shadow:0 0 14px var(--gold);}

.sec{margin:4rem 0 1.6rem;animation:rise .8s both;}
.sec h2{font-size:clamp(1.8rem,3.2vw,2.6rem);margin:.5rem 0 .4rem;}
.sec p{color:var(--muted);max-width:620px;font-weight:300;line-height:1.7;margin:0;}

.card{position:relative;background:var(--surface);border:1px solid var(--line);border-radius:20px;padding:1.7rem;height:100%;
  backdrop-filter:blur(10px);transition:transform .4s cubic-bezier(.2,.8,.2,1),border-color .4s,box-shadow .4s;overflow:hidden;animation:rise .9s both;}
.card::before{content:"";position:absolute;inset:0;background:radial-gradient(400px 200px at 50% -20%,rgba(212,180,131,.12),transparent 70%);opacity:0;transition:.4s;pointer-events:none;}
.card:hover{transform:translateY(-6px);border-color:rgba(212,180,131,.35);box-shadow:0 30px 60px -30px rgba(0,0,0,.8),0 0 40px -20px rgba(212,180,131,.4);}
.card:hover::before{opacity:1;}
.card .idx{font-family:'JetBrains Mono',monospace;font-size:.7rem;color:var(--gold);letter-spacing:.2em;}
.card h3{font-size:1.45rem;margin:.7rem 0 .5rem;}
.card p{color:var(--muted);font-size:.93rem;line-height:1.7;font-weight:300;margin:0;}
.flow{display:flex;gap:.5rem;align-items:center;flex-wrap:wrap;margin-top:1.1rem;font-family:'JetBrains Mono',monospace;font-size:.7rem;color:var(--ink);}
.flow b{font-weight:400;padding:.3rem .65rem;border:1px solid var(--line);border-radius:999px;background:rgba(255,255,255,.03);}
.flow s{text-decoration:none;color:var(--gold);}

.stat{background:var(--surface);border:1px solid var(--line);border-radius:18px;padding:1.5rem 1.4rem;animation:rise .9s both;}
.stat .v{font-family:'Fraunces',serif;font-size:2.7rem;line-height:1;background:linear-gradient(120deg,#fff,var(--gold));-webkit-background-clip:text;color:transparent;}
.stat .l{margin-top:.6rem;font-size:.72rem;letter-spacing:.18em;text-transform:uppercase;color:var(--muted);}

.chip{display:inline-flex;align-items:center;gap:.45rem;padding:.3rem .75rem;border-radius:999px;border:1px solid var(--line);
  background:rgba(255,255,255,.03);font-size:.78rem;margin:.2rem .3rem .2rem 0;}
.chip i{width:8px;height:8px;border-radius:50%;display:inline-block;}
.winner{border-color:rgba(212,180,131,.5) !important;background:linear-gradient(160deg,rgba(212,180,131,.10),transparent) !important;}
.crown{font-family:'JetBrains Mono',monospace;font-size:.65rem;letter-spacing:.2em;color:var(--gold);}
.big{font-family:'Fraunces',serif;font-size:2.1rem;margin:.4rem 0 .1rem;}
.sub{color:var(--muted);font-size:.85rem;}
.placeholder{border:1px dashed rgba(255,255,255,.14);border-radius:20px;min-height:300px;display:flex;flex-direction:column;
  align-items:center;justify-content:center;color:var(--muted);text-align:center;gap:.8rem;background:rgba(255,255,255,.015);}
.placeholder .ring{width:54px;height:54px;border-radius:50%;border:1px solid var(--gold);animation:pulse 3s infinite;}

[data-testid="stFileUploaderDropzone"]{background:rgba(255,255,255,.025);border:1px dashed rgba(212,180,131,.35);border-radius:18px;transition:.3s;}
[data-testid="stFileUploaderDropzone"]:hover{border-color:var(--gold);background:rgba(212,180,131,.05);}
.stButton>button, .stDownloadButton>button{border-radius:999px;padding:.7rem 1.6rem;font-weight:500;letter-spacing:.06em;
  background:linear-gradient(135deg,#e6cfa3,#b8955a);color:#14100a;border:none;transition:.3s;box-shadow:0 10px 30px -12px rgba(212,180,131,.6);}
.stButton>button:hover, .stDownloadButton>button:hover{transform:translateY(-2px);box-shadow:0 18px 40px -12px rgba(212,180,131,.8);color:#000;}
.stDownloadButton>button{background:transparent;color:var(--gold);box-shadow:inset 0 0 0 1px rgba(212,180,131,.5);}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:16px;overflow:hidden;}
[data-testid="stImage"] img{border-radius:18px;border:1px solid var(--line);}
hr{border-color:var(--line) !important;}

.foot{margin-top:5rem;padding-top:1.5rem;border-top:1px solid var(--line);text-align:center;color:var(--muted);
  font-size:.72rem;letter-spacing:.2em;text-transform:uppercase;}

@keyframes rise{from{opacity:0;transform:translateY(22px)}to{opacity:1;transform:none}}
@keyframes spin{to{transform:translate(-50%,-50%) rotate(360deg)}}
@keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.45;transform:scale(1.25)}}
</style>
""",
        unsafe_allow_html=True,
    )


def section(eyebrow: str, title: str, sub: str = ""):
    p = f"<p>{sub}</p>" if sub else ""
    html(f'<div class="sec"><div class="eyebrow">{eyebrow}</div><h2>{title}</h2>{p}</div>')


def stat(value: str, label: str, delay: float = 0):
    html(f'<div class="stat" style="animation-delay:{delay}s"><div class="v">{value}</div><div class="l">{label}</div></div>')


def style_fig(fig, height=360):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color=INK, size=12),
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#11151c", bordercolor=GOLD, font_family="Inter"),
        title_font=dict(family="Fraunces", size=18),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,.05)", zeroline=False, linecolor="rgba(255,255,255,.1)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,.05)", zeroline=False, linecolor="rgba(255,255,255,.1)")
    return fig
