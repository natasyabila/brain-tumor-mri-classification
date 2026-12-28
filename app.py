"""Brain Tumor MRI Classifier - aplikasi Streamlit versi 5 (tema otak, maskot Brainy, mode Terang / Gelap).

Jalankan dari folder root proyek:  pdm run streamlit run app.py
Aplikasi hanya melakukan inferensi (tidak ada training).
Seluruh warna teks diatur oleh aplikasi sendiri, sehingga tidak bergantung pada tema bawaan Streamlit.
"""
import base64
import io
import threading
from pathlib import Path

import altair as alt
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.gradcam_utils import explain, overlay_cam
from src.model_utils import CustomCNN, build_mobilenetv2, load_checkpoint
from src.preprocessing import CLASSES

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
ASSET_DIR = ROOT / "assets"
SAMPLE_DIR = ASSET_DIR / "samples"

# Isi sesuai identitasmu sebelum dikumpulkan
AUTHOR = "Natasya Salsabila / 202310370311019"
GITHUB_URL = ""          # contoh: "https://github.com/username/brain-tumor-mri-classification"

# nama tampilan -> (file checkpoint, arsitektur, kunci file CSV)
MODELS = {
    "MobileNetV2": ("best_mobilenetv2.pth", "mobilenetv2", "mobilenetv2"),
    "Custom CNN": ("best_cnn.pth", "custom_cnn", "cnn"),
}
CNAME = {"CNN": "Custom CNN", "MobileNetV2": "MobileNetV2"}
DISPLAY = {"glioma": "Glioma", "meningioma": "Meningioma", "notumor": "Tanpa tumor", "pituitary": "Pituitary"}
MAX_UPLOAD_MB = 10
LOW_CONF = 0.70
METRIC_LABEL = {"accuracy": "Accuracy", "precision_macro": "Precision", "recall_macro": "Recall", "f1_macro": "F1 (macro)"}

DISCLAIMER = ("Proyek akademik (UAP Machine Learning), <b>bukan alat diagnosis medis</b>. "
              "Hasilnya tidak boleh dipakai untuk keputusan klinis. Konsultasikan citra MRI dengan dokter atau radiolog.")

PALETTES = {
    "Terang": {
        "bg_base": "#F7F3FF",
        "glow": "radial-gradient(900px 520px at 6% -6%, rgba(255,122,182,.22), transparent 60%), radial-gradient(800px 480px at 100% 4%, rgba(14,165,183,.18), transparent 55%)",
        "veil": "linear-gradient(rgba(247,243,255,.84), rgba(247,243,255,.84))",
        "header": "rgba(247,243,255,.88)",
        "panel": "#FFFFFF",
        "panel_solid": "#FFFFFF",
        "ink": "#1B2140",
        "muted": "#4A5478",
        "border": "rgba(109,91,208,.22)",
        "c1": "#0B8FA3",
        "c2": "#6D5BD0",
        "pink": "#D6458A",
        "rose": "#D6456C",
        "amber": "#C26A04",
        "green": "#0F9D6B",
        "grid": "rgba(27,33,64,.10)",
        "field": "#F4F2FA",
        "hover": "rgba(109,91,208,.10)",
        "shadow": "0 10px 30px rgba(40,50,110,.10)",
        "on_hi": "#FFFFFF",
        "on_lo": "#1B2140",
        "cm0": "#EEF1FA",
        "hero": "radial-gradient(600px 300px at 85% 50%, rgba(14,165,183,.16), transparent 65%), radial-gradient(500px 260px at 10% 10%, rgba(109,91,208,.18), transparent 65%), #1B2140",
        "notice_bg": "#FFFDF7",
        "notice_bd": "rgba(217,119,6,.42)",
        "notice_ink": "#6B3F05",
        "pair_bg": "rgba(214,69,108,.10)",
        "pair_bd": "rgba(214,69,108,.32)",
    },
    "Gelap": {
        "bg_base": "#070B18",
        "glow": "radial-gradient(900px 520px at 6% -6%, rgba(167,139,250,.18), transparent 60%), radial-gradient(800px 480px at 100% 4%, rgba(103,232,249,.12), transparent 55%)",
        "veil": "linear-gradient(rgba(7,11,24,.76), rgba(7,11,24,.76))",
        "header": "rgba(7,11,24,.88)",
        "panel": "#111834",          # warna dasar card SERAGAM (Midnight Indigo solid)
        "panel_solid": "#111834",
        "ink": "#F1F5FF",
        "muted": "#B8C4E0",
        "border": "rgba(167,139,250,.28)",
        "c1": "#67E8F9",
        "c2": "#A78BFA",
        "pink": "#FF8FBF",
        "rose": "#FB7185",
        "amber": "#FBBF24",
        "green": "#34D399",
        "grid": "rgba(255,255,255,.10)",
        "field": "#161F42",          # warna kotak input / upload seragam
        "hover": "rgba(167,139,250,.20)",
        "shadow": "0 12px 32px rgba(0,0,0,.45)",
        "on_hi": "#0B1020",
        "on_lo": "#F1F5FF",
        "cm0": "#141C3A",
        "hero": "radial-gradient(600px 300px at 85% 50%, rgba(103,232,249,.16), transparent 65%), radial-gradient(500px 260px at 10% 10%, rgba(167,139,250,.18), transparent 65%), #111834",
        "notice_bg": "#111834",
        "notice_bd": "rgba(251,191,36,.40)",
        "notice_ink": "#FDE68A",
        "pair_bg": "rgba(251,113,133,.12)",
        "pair_bd": "rgba(251,113,133,.34)",
    },
}
PAL = dict(PALETTES["Terang"])      # diperbarui di main() sesuai pilihan mode

PAGE = {}   # diisi di main(), dipakai untuk tautan antar-halaman

st.set_page_config(page_title="Brain Tumor MRI Classifier", page_icon="🧠", layout="wide")


def mcolor(m):
    return "var(--c1)" if m == "MobileNetV2" else "var(--c2)"


def mhex(m):
    return PAL["c1"] if m == "MobileNetV2" else PAL["c2"]


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@500;600;700&family=Nunito:wght@400;500;600;700&display=swap');
@property --p { syntax: '<number>'; inherits: false; initial-value: 0; }
.stApp { background-color: var(--bg_base); background-image: var(--veil), var(--brain), var(--glow); background-size: cover, auto 118vh, auto; background-position: center, center -6vh, center; background-repeat: no-repeat; background-attachment: fixed, fixed, fixed; color: var(--ink); }
[data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stMainBlockContainer"] { background: transparent !important; }
header[data-testid="stHeader"] { background: var(--header) !important; backdrop-filter: blur(12px); }
header[data-testid="stHeader"] * { color: var(--ink) !important; }
footer { visibility: hidden; }
.block-container { padding-top: 1.4rem; max-width: 1200px; }
.stApp :is(p, li, label, h1, h2, h3, h4, h5, h6, summary, td, th, strong, em, code, a,
  [data-testid="stWidgetLabel"] *, [data-testid="stMetricLabel"] *, [data-testid="stMetricValue"] *) { color: var(--ink) !important; font-family: 'Nunito', system-ui, 'Segoe UI', sans-serif; }
.stApp :is(h1, h2, h3) { font-family: 'Fredoka', 'Nunito', system-ui, sans-serif; letter-spacing: -.01em; }
.stApp .stMarkdown a { color: var(--c2) !important; text-decoration: underline; }
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] * { color: var(--muted) !important; }
@keyframes fadeUp { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@keyframes grow { to { width: var(--w); } }
@keyframes ringfill { from { --p: 0; } }
.fade { animation: fadeUp .6s ease both; }
.d1 { animation-delay: .08s; } .d2 { animation-delay: .16s; } .d3 { animation-delay: .24s; } .d4 { animation-delay: .32s; }
.brand { font-family: 'Fredoka', sans-serif; font-weight: 700; font-size: 1.05rem; color: var(--ink); padding-top: .35rem; }
.brand span { color: var(--c2); }
.hero {
  position: relative;
  overflow: hidden;
  border-radius: 22px;
  padding: 2rem 2.2rem;
  margin-bottom: 1.3rem;
  background: var(--hero);
  border: 1px solid var(--border);
  box-shadow: var(--shadow);
}
.hero::before, .hero::after, .hero .sp { display: none !important; }
.hero > * { position: relative; z-index: 1; }
.hero .kicker { font-size: .78rem; letter-spacing: .14em; text-transform: uppercase; color: #CFFAFE; margin-bottom: .65rem; font-weight: 600; }
.stApp .hero h1 { font-size: 2.15rem; line-height: 1.15; margin: 0 0 .55rem 0; padding: 0; color: #FFFFFF !important; font-weight: 700; }
.stApp .hero p { color: rgba(255,255,255,.88) !important; max-width: 44rem; line-height: 1.6; margin: 0 0 .9rem 0; font-size: 1rem; }
.hero .grad { background: linear-gradient(90deg, #FDE68A, #FFFFFF 55%, #A5F3FC); -webkit-background-clip: text; background-clip: text; color: transparent !important; }
.chips { display: flex; flex-wrap: wrap; gap: .45rem; }
.chip { display: inline-block; padding: .28rem .75rem; border-radius: 999px; font-size: .8rem; background: var(--panel); border: 1px solid var(--border); color: var(--ink); }
.hero .chip { background: rgba(255,255,255,.10); border-color: rgba(255,255,255,.22); color: #FFFFFF; }
.chip.ok { background: rgba(16,185,129,.20); border-color: rgba(16,185,129,.52); color: var(--green); font-weight: 600; }
.chip.warn { background: rgba(217,119,6,.20); border-color: rgba(217,119,6,.52); color: var(--amber); font-weight: 600; }
.sec { font-size: .78rem; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); margin: .4rem 0 .6rem 0; font-weight: 700; }
.glass { background: var(--panel); border: 1px solid var(--border); border-radius: 18px; padding: 1.05rem 1.2rem; height: 100%; box-shadow: var(--shadow); transition: transform .25s ease, border-color .25s ease; color: var(--ink); }
.glass:hover { transform: translateY(-3px); border-color: var(--c2); }
.muted { color: var(--muted); font-size: .9rem; line-height: 1.5; }
.stat { background: var(--panel); border: 1px solid var(--border); border-radius: 18px; padding: 1rem 1.2rem; box-shadow: var(--shadow); }
.stat .sl { color: var(--muted); font-size: .8rem; }
.stat .sv { font-family: 'Fredoka', sans-serif; font-size: 1.8rem; font-weight: 700; color: var(--ink); line-height: 1.25; }
.stat .ss { color: var(--c1); font-size: .78rem; font-weight: 600; }
.notice { background: var(--notice_bg); border: 1px solid var(--notice_bd); border-left: 4px solid var(--amber); border-radius: 12px; padding: .75rem 1.1rem; margin: .5rem 0 1rem 0; font-size: .9rem; color: var(--notice_ink); box-shadow: var(--shadow); }
.notice b { color: var(--notice_ink); }
.badge { display: inline-block; padding: .12rem .6rem; border-radius: 999px; font-size: .72rem; font-weight: 600; margin-left: .5rem; background: rgba(16,185,129,.18); color: var(--green); border: 1px solid rgba(16,185,129,.45); }
.track { flex: 1; height: 10px; background: var(--grid); border-radius: 99px; overflow: hidden; display: block; }
.fill { display: block; height: 100%; width: 0; border-radius: 99px; background: linear-gradient(90deg, var(--c1), var(--c2)); animation: grow 1s .15s ease forwards; }
.fill.dim { background: var(--muted); opacity: .42; }
.pbar { display: flex; align-items: center; gap: .6rem; margin: .5rem 0; }
.pbar .lab { width: 96px; font-size: .85rem; color: var(--muted); font-weight: 600; }
.pbar .val { width: 58px; text-align: right; font-size: .85rem; color: var(--ink); font-variant-numeric: tabular-nums; font-weight: 700; }
.mrow { margin: .3rem 0 1rem 0; }
.mrow .ml { font-size: .8rem; color: var(--muted); text-transform: uppercase; letter-spacing: .08em; margin-bottom: .2rem; }
.mline { display: flex; align-items: center; gap: .6rem; margin: .3rem 0; }
.mline .mn { width: 104px; font-size: .84rem; color: var(--ink); }
.mline .val { width: 58px; text-align: right; font-size: .85rem; color: var(--ink); font-variant-numeric: tabular-nums; font-weight: 600; }
.res { display: flex; align-items: center; gap: 1.1rem; margin-bottom: .6rem; }
.ring { --p: var(--t); position: relative; width: 112px; height: 112px; flex: none; border-radius: 50%; background: conic-gradient(var(--c) calc(var(--p) * 1%), var(--grid) 0); display: grid; place-items: center; animation: ringfill 1.2s ease-out; }
.ring::before { content: ""; position: absolute; inset: 10px; border-radius: 50%; background: var(--panel_solid); }
.ring .in { position: relative; text-align: center; line-height: 1.15; }
.ring .in b { display: block; font-family: 'Fredoka', sans-serif; font-size: 1.15rem; color: var(--ink); }
.ring .in small { color: var(--muted); font-size: .68rem; }
.res .k { font-size: .75rem; text-transform: uppercase; letter-spacing: .1em; color: var(--muted); font-weight: 700; }
.res .v { font-family: 'Fredoka', sans-serif; font-size: 1.7rem; font-weight: 700; color: var(--ink); line-height: 1.2; }
.steps { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: .75rem; }
.step { background: var(--panel); border: 1px solid var(--border); border-radius: 16px; padding: .9rem 1rem; box-shadow: var(--shadow); transition: transform .25s ease, border-color .25s ease; }
.step:hover { transform: translateY(-3px); border-color: var(--c2); }
.step .n { font-family: 'Fredoka', sans-serif; font-size: .85rem; color: var(--c2); font-weight: 700; }
.step .t { color: var(--ink); font-weight: 600; margin: .15rem 0; }
.step .d { color: var(--muted); font-size: .8rem; line-height: 1.4; }
.pair { display: flex; align-items: center; justify-content: space-between; gap: .6rem; padding: .6rem .9rem; margin: .4rem 0; border-radius: 12px; background: var(--pair_bg); border: 1px solid var(--pair_bd); font-size: .92rem; color: var(--ink); }
.pair span { color: var(--rose); font-weight: 700; }
.tblwrap { overflow-x: auto; border: 1px solid var(--border); border-radius: 14px; background: var(--panel); }
.tbl { width: 100%; border-collapse: collapse; font-size: .88rem; }
.stApp .tbl th { color: var(--muted) !important; text-align: left; font-weight: 600; font-size: .74rem; text-transform: uppercase; letter-spacing: .06em; padding: .6rem .8rem; border-bottom: 1px solid var(--border); white-space: nowrap; }
.tbl td { padding: .5rem .8rem; border-bottom: 1px solid var(--border); font-variant-numeric: tabular-nums; white-space: nowrap; }
.tbl tr:last-child td { border-bottom: none; }
div[role="radiogroup"] { gap: .45rem; flex-wrap: wrap; }
div[role="radiogroup"] > label { background: var(--panel); border: 1px solid var(--border); border-radius: 999px; padding: .22rem .95rem .22rem .6rem; margin: 0; cursor: pointer; transition: all .2s ease; }
div[role="radiogroup"] > label:hover { border-color: var(--c2); background: var(--hover); }
div[role="radiogroup"] > label:has(input:checked) { background: linear-gradient(120deg, var(--c2), var(--c1)); border-color: transparent; box-shadow: var(--shadow); }
.stApp div[role="radiogroup"] > label:has(input:checked) p { color: #FFFFFF !important; font-weight: 600; }
[data-baseweb="select"] > div, [data-baseweb="input"] > div { background: var(--field) !important; border-color: var(--border) !important; }
[data-baseweb="select"] *, [data-baseweb="input"] * { color: var(--ink) !important; }
[data-baseweb="select"] svg { fill: var(--muted) !important; }
[data-baseweb="popover"] [role="listbox"], [data-baseweb="popover"] ul, [data-baseweb="menu"] { background: var(--panel_solid) !important; }
[data-baseweb="popover"] li, [data-baseweb="popover"] li * { color: var(--ink) !important; background: transparent; }
[data-baseweb="popover"] li:hover { background: var(--hover) !important; }
[data-testid="stSliderThumbValue"], [data-testid="stSliderThumbValue"] *, [data-testid="stTickBarMin"], [data-testid="stTickBarMax"], [data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] { color: var(--ink) !important; }
[data-testid="stFileUploaderDropzone"] { background: var(--panel) !important; border: 2px dashed var(--c1) !important; border-radius: 16px; transition: all .25s ease; }
[data-testid="stFileUploaderDropzone"]:hover { background: var(--hover) !important; }
[data-testid="stFileUploaderDropzone"] * { color: var(--ink) !important; }
[data-testid="stFileUploaderDropzone"] button { background: var(--field) !important; border: 1px solid var(--border) !important; }
/* Paksa item file di dalam uploader ikut gelap / seragam (tidak putih sendiri) */
[data-testid="stFileUploaderFile"],
[data-testid="stFileUploader"] section,
[data-testid="stFileUploader"] ul li {
  background: var(--field) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
  color: var(--ink) !important;
}
[data-testid="stFileUploaderFile"] * {
  color: var(--ink) !important;
}
[data-testid="stExpander"] details { background: var(--panel) !important; border: 1px solid var(--border) !important; border-radius: 14px; }
button[data-baseweb="tab"] p { color: var(--muted) !important; }
button[data-baseweb="tab"][aria-selected="true"] p { color: var(--ink) !important; font-weight: 700; }
[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--panel) !important;
  border: 1px solid var(--border) !important;
  border-radius: 20px !important;
  padding: 1.15rem 1.25rem !important;
  box-shadow: var(--shadow) !important;
  transition: transform .25s ease, border-color .25s ease;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
  transform: translateY(-3px);
  border-color: var(--c2) !important;
}
.stButton > button { border-radius: 12px; border: 1px solid var(--border); background: var(--panel); transition: all .2s ease; }
.stButton > button:hover:not(:disabled) { border-color: var(--c2); transform: translateY(-1px); }
.stButton > button p { color: var(--ink) !important; }
[data-testid="stImage"] img { border-radius: 14px; border: 1px solid var(--border); }
.glass, .stat, .step, .tblwrap, .pair, .bubble { backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px); }
.hero-row { display: flex; align-items: center; justify-content: space-between; gap: 1rem; }
.hero .mascot { width: 150px; flex: none; filter: drop-shadow(0 10px 18px rgba(0,0,0,.28)); }
.say { display: flex; align-items: center; gap: 1rem; margin: .4rem 0 1rem 0; }
.say img { width: 84px; flex: none; filter: drop-shadow(0 6px 12px rgba(0,0,0,.22)); }
.bubble { position: relative; background: var(--panel); border: 1px solid var(--border); border-radius: 20px; padding: .8rem 1.1rem; color: var(--ink); max-width: 42rem; line-height: 1.55; box-shadow: var(--shadow); }
.bubble::before { content: ""; position: absolute; left: -8px; top: 50%; width: 14px; height: 14px; transform: translateY(-50%) rotate(45deg); background: var(--panel_solid); border-left: 1px solid var(--border); border-bottom: 1px solid var(--border); }
.bubble b { color: var(--pink); }
@media (max-width: 640px) {
  .hero { padding: 1.3rem 1.2rem; border-radius: 20px; }
  .stApp .hero h1 { font-size: 1.6rem; }
  .block-container { padding-top: .8rem; }
  .pbar .lab { width: 78px; }
  .res .v { font-size: 1.35rem; }
  .hero .mascot { display: none; }
  .say img { width: 60px; }
}
</style>
"""


def css_vars():
    uri = bg_data_uri()
    brain = f'--brain:url("{uri}")' if uri else "--brain:none"
    return "<style>.stApp{" + ";".join(f"--{k}:{v}" for k, v in PAL.items()) + ";" + brain + ";}</style>"


def mascot_svg(mood="happy"):
    circles = [(70, 98, 36), (86, 66, 33), (116, 58, 35), (146, 70, 33), (160, 100, 31), (146, 130, 31), (112, 140, 35), (78, 130, 31), (110, 98, 44)]
    stroke = "".join(f'<circle cx="{x}" cy="{y}" r="{r}" fill="#FFB3D1" stroke="#E0558F" stroke-width="7"/>' for x, y, r in circles)
    fill = "".join(f'<circle cx="{x}" cy="{y}" r="{r}" fill="#FFB3D1"/>' for x, y, r in circles)
    mouth = {
        "happy": '<path d="M99 120 q11 11 22 0" stroke="#2B2350" stroke-width="3.6" fill="none" stroke-linecap="round"/>',
        "unsure": '<path d="M100 123 q5 -4 10 0 q5 4 10 0" stroke="#2B2350" stroke-width="3.6" fill="none" stroke-linecap="round"/>',
        "oops": '<ellipse cx="110" cy="123" rx="6" ry="7.5" fill="#2B2350"/>',
    }.get(mood, "")
    brows = ""
    if mood == "unsure":
        brows = ('<path d="M79 84 l13 -4" stroke="#2B2350" stroke-width="3.2" stroke-linecap="round"/>'
                 '<path d="M128 80 l13 4" stroke="#2B2350" stroke-width="3.2" stroke-linecap="round"/>')
    if mood == "oops":
        brows = ('<path d="M80 82 l12 -5" stroke="#2B2350" stroke-width="3.2" stroke-linecap="round"/>'
                 '<path d="M128 77 l12 5" stroke="#2B2350" stroke-width="3.2" stroke-linecap="round"/>')
    star = "M0 -8 L2.2 -2.2 L8 0 L2.2 2.2 L0 8 L-2.2 2.2 L-8 0 L-2.2 -2.2 Z"
    stars = (f'<path class="tw" style="animation-delay:0s" transform="translate(26 44)" d="{star}" fill="#FDE68A"/>'
             f'<path class="tw" style="animation-delay:.7s" transform="translate(196 36)" d="{star}" fill="#A5F3FC"/>'
             f'<path class="tw" style="animation-delay:1.3s" transform="translate(192 156)" d="{star}" fill="#FDE68A"/>'
             f'<path class="tw" style="animation-delay:.4s" transform="translate(28 156)" d="{star}" fill="#C4B5FD"/>')
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 220 200">'
        '<style>.bob{animation:bob 3.2s ease-in-out infinite}'
        '@keyframes bob{0%,100%{transform:translateY(0)}50%{transform:translateY(-6px)}}'
        '.eye{transform-box:fill-box;transform-origin:50% 50%;animation:blink 4.2s infinite}'
        '@keyframes blink{0%,92%,100%{transform:scaleY(1)}96%{transform:scaleY(.1)}}'
        '.tw{transform-box:fill-box;transform-origin:50% 50%;animation:tw 2.4s ease-in-out infinite}'
        '@keyframes tw{0%,100%{opacity:.25;transform:scale(.7)}50%{opacity:1;transform:scale(1.15)}}</style>'
        '<ellipse cx="110" cy="188" rx="50" ry="7" fill="#000" opacity=".16"/>'
        f'{stars}<g class="bob">{stroke}{fill}'
        '<path d="M112 26 C107 40 116 52 110 64" stroke="#E0558F" stroke-width="4" fill="none" stroke-linecap="round"/>'
        '<path d="M50 102 q8 -12 18 -2 q8 8 16 -3" stroke="#F08DB6" stroke-width="4" fill="none" stroke-linecap="round"/>'
        '<path d="M126 50 q10 -8 18 2 q8 10 18 0" stroke="#F08DB6" stroke-width="4" fill="none" stroke-linecap="round"/>'
        '<path d="M58 134 q10 8 18 0" stroke="#F08DB6" stroke-width="4" fill="none" stroke-linecap="round"/>'
        '<path d="M144 134 q10 -8 20 0" stroke="#F08DB6" stroke-width="4" fill="none" stroke-linecap="round"/>'
        '<g class="eye"><circle cx="90" cy="100" r="11" fill="#fff"/><circle cx="91" cy="101" r="6" fill="#2B2350"/><circle cx="93" cy="98.5" r="2" fill="#fff"/></g>'
        '<g class="eye"><circle cx="130" cy="100" r="11" fill="#fff"/><circle cx="131" cy="101" r="6" fill="#2B2350"/><circle cx="133" cy="98.5" r="2" fill="#fff"/></g>'
        f'{brows}<ellipse cx="75" cy="116" rx="9" ry="5.5" fill="#FF7AA8" opacity=".6"/>'
        f'<ellipse cx="145" cy="116" rx="9" ry="5.5" fill="#FF7AA8" opacity=".6"/>{mouth}</g></svg>')


@st.cache_data(show_spinner=False)
def mascot_uri(mood="happy"):
    return "data:image/svg+xml;base64," + base64.b64encode(mascot_svg(mood).encode()).decode()


@st.cache_data(show_spinner=False)
def bg_data_uri():
    """Gambar latar otak (assets/brain_bg.jpeg) sebagai data URI; kosong jika file tidak ada."""
    p = ASSET_DIR / "brain_bg.jpeg"
    if not p.exists():
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode()


# ----------------------------------------------------------------- HTML dan komponen
def H(html):
    return " ".join(line.strip() for line in html.strip().splitlines())


def md(html):
    st.markdown(H(html), unsafe_allow_html=True)


def hero(title, sub, chips=(), kicker="UAP Machine Learning · Universitas Muhammadiyah Malang", mood="happy"):
    chip_html = "".join(f'<span class="chip">{c}</span>' for c in chips)
    md(f'<div class="hero fade"><div class="hero-row"><div><div class="kicker">{kicker}</div><h1>{title}</h1>'
       f'<p>{sub}</p><div class="chips">{chip_html}</div></div>'
       f'<img class="mascot" alt="" src="{mascot_uri(mood)}"/></div></div>')


def say(text, mood="happy"):
    md(f'<div class="say fade"><img alt="" src="{mascot_uri(mood)}"/><div class="bubble">{text}</div></div>')


def sec(text):
    md(f'<div class="sec">{text}</div>')


def stat(label, value, sub="", delay=1):
    return (f'<div class="stat fade d{delay}"><div class="sl">{label}</div>'
            f'<div class="sv">{value}</div><div class="ss">{sub}</div></div>')


def notice(html):
    md(f'<div class="notice">{html}</div>')


def page_footer():
    notice(DISCLAIMER)


def table_html(df, decimals=4):
    def cell(col, v):
        if col == "support" and isinstance(v, (float, int, np.floating, np.integer)):
            return f"{int(v):,}"
        if isinstance(v, (float, np.floating)):
            return f"{v:.{decimals}f}"
        return str(v)
    cols = list(df.columns)
    head = "<th></th>" + "".join(f"<th>{c}</th>" for c in cols)
    body = ""
    for idx, row in zip(df.index, df.values.tolist()):
        body += f"<tr><td><b>{DISPLAY.get(idx, idx)}</b></td>" + "".join(f"<td>{cell(c, v)}</td>" for c, v in zip(cols, row)) + "</tr>"
    return f'<div class="tblwrap"><table class="tbl"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def metric_rows(cmp, cols):
    html = ""
    for c in cols:
        html += f'<div class="mrow"><div class="ml">{METRIC_LABEL[c]}</div>'
        for m in cmp.index:
            v = float(cmp.loc[m, c])
            html += (f'<div class="mline"><span class="mn">{m}</span><span class="track">'
                     f'<span class="fill" style="--w:{v * 100:.1f}%;background:{mcolor(m)}"></span></span>'
                     f'<span class="val">{v:.1%}</span></div>')
        html += "</div>"
    return html


def result_html(name, pred, probs):
    conf = float(probs.max())
    low = conf < LOW_CONF
    color = "var(--amber)" if low else "var(--c1)"
    chip = '<span class="chip warn">Keyakinan rendah</span>' if low else '<span class="chip ok">Keyakinan tinggi</span>'
    rows = ""
    for i in np.argsort(probs)[::-1]:
        dim = "" if i == pred else " dim"
        rows += (f'<div class="pbar"><span class="lab">{DISPLAY[CLASSES[i]]}</span><span class="track">'
                 f'<span class="fill{dim}" style="--w:{probs[i] * 100:.1f}%"></span></span>'
                 f'<span class="val">{probs[i]:.1%}</span></div>')
    return (f'<div class="res"><div class="ring" style="--t:{conf * 100:.1f};--c:{color}"><div class="in">'
            f'<b>{conf:.1%}</b><small>confidence</small></div></div>'
            f'<div><div class="k">{name}</div><div class="v">{DISPLAY[CLASSES[pred]]}</div>{chip}</div></div>'
            f'<div class="sec" style="margin-top:.8rem">Probabilitas tiap kelas</div>{rows}')


# ----------------------------------------------------------------- grafik Altair
def style_chart(ch):
    return (ch.configure(background="transparent")
              .configure_view(strokeWidth=0)
              .configure_axis(labelColor=PAL["muted"], titleColor=PAL["muted"], gridColor=PAL["grid"],
                              domainColor=PAL["border"], tickColor=PAL["border"], labelFontSize=11, titleFontSize=11)
              .configure_legend(labelColor=PAL["muted"], titleColor=PAL["muted"], orient="top", labelFontSize=11)
              .configure_title(color=PAL["ink"], anchor="start", fontSize=13))


def metrics_chart(cmp, cols):
    d = cmp[cols].copy()
    d.index.name = "model"
    d = d.reset_index().melt("model", var_name="metric", value_name="value")
    d["metric"] = d["metric"].map(METRIC_LABEL)
    models = list(cmp.index)
    base = alt.Chart(d).encode(
        x=alt.X("metric:N", title=None, sort=[METRIC_LABEL[c] for c in cols], axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("model:N"),
        y=alt.Y("value:Q", title="Skor (sumbu mulai 0,5)", scale=alt.Scale(domain=[0.5, 1.0])),
        color=alt.Color("model:N", title=None, scale=alt.Scale(domain=models, range=[mhex(m) for m in models])),
        tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("metric:N", title="Metrik"),
                 alt.Tooltip("value:Q", title="Skor", format=".3f")])
    bars = base.mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
    labels = base.mark_text(dy=-7, fontSize=11).encode(text=alt.Text("value:Q", format=".3f"))
    return style_chart((bars + labels).properties(height=300))


def f1_chart(f1_by_model):
    rows = []
    for m, series in f1_by_model.items():
        for c in CLASSES:
            rows.append({"kelas": DISPLAY[c], "model": m, "f1": float(series[c])})
    d = pd.DataFrame(rows)
    models = list(f1_by_model)
    base = alt.Chart(d).encode(
        x=alt.X("kelas:N", title=None, sort=[DISPLAY[c] for c in CLASSES], axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("model:N"),
        y=alt.Y("f1:Q", title="F1-score (sumbu mulai 0,5)", scale=alt.Scale(domain=[0.5, 1.0])),
        color=alt.Color("model:N", title=None, scale=alt.Scale(domain=models, range=[mhex(m) for m in models])),
        tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("kelas:N", title="Kelas"),
                 alt.Tooltip("f1:Q", title="F1", format=".3f")])
    return style_chart(base.mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).properties(height=280))


def split_chart(sm):
    d = (pd.crosstab(sm["label"], sm["split"]).reindex(CLASSES)
         .rename(index=DISPLAY).reset_index().melt("label", var_name="split", value_name="jumlah"))
    ch = alt.Chart(d).mark_bar(cornerRadiusEnd=5).encode(
        y=alt.Y("label:N", title=None, sort=[DISPLAY[c] for c in CLASSES]),
        x=alt.X("jumlah:Q", title="Jumlah gambar"),
        color=alt.Color("split:N", title=None,
                        scale=alt.Scale(domain=["train", "val", "test"], range=[PAL["c1"], PAL["c2"], PAL["amber"]])),
        tooltip=[alt.Tooltip("label:N", title="Kelas"), alt.Tooltip("split:N", title="Split"),
                 alt.Tooltip("jumlah:Q", title="Jumlah")])
    return style_chart(ch.properties(height=230))


def confusion_chart(cm):
    rows = []
    for t in cm.index:
        tot = float(cm.loc[t].sum())
        for p in cm.columns:
            rows.append({"asli": DISPLAY.get(t, t), "prediksi": DISPLAY.get(p, p),
                         "jumlah": int(cm.loc[t, p]), "persen": float(cm.loc[t, p]) / tot})
    d = pd.DataFrame(rows)
    order = [DISPLAY[c] for c in CLASSES]
    base = alt.Chart(d).encode(
        x=alt.X("prediksi:N", sort=order, title="Prediksi", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("asli:N", sort=order, title="Label asli"))
    rect = base.mark_rect(cornerRadius=6).encode(
        color=alt.Color("persen:Q", legend=None,
                        scale=alt.Scale(domain=[0, 0.5, 1], range=[PAL["cm0"], PAL["c2"], PAL["c1"]])),
        tooltip=[alt.Tooltip("asli:N", title="Label asli"), alt.Tooltip("prediksi:N", title="Diprediksi"),
                 alt.Tooltip("jumlah:Q", title="Jumlah"), alt.Tooltip("persen:Q", title="% dari kelas asli", format=".1%")])
    text = base.mark_text(fontSize=13, fontWeight="bold").encode(
        text="jumlah:Q",
        color=alt.condition(alt.datum.persen > 0.3, alt.value(PAL["on_hi"]), alt.value(PAL["on_lo"])))
    return style_chart((rect + text).properties(width=340, height=290))


def curves_charts(h):
    x = "epoch_global" if "epoch_global" in h else "epoch"
    out = []
    for a, b, title in [("train_loss", "val_loss", "Loss"), ("train_acc", "val_acc", "Akurasi")]:
        d = pd.DataFrame({"epoch": h[x], "Train": h[a], "Validation": h[b]}).melt("epoch", var_name="seri", value_name="nilai")
        line = alt.Chart(d).mark_line(point=alt.OverlayMarkDef(size=36), strokeWidth=2.4).encode(
            x=alt.X("epoch:Q", title="Epoch"),
            y=alt.Y("nilai:Q", title=title, scale=alt.Scale(zero=False)),
            color=alt.Color("seri:N", title=None, scale=alt.Scale(domain=["Train", "Validation"], range=[PAL["c1"], PAL["c2"]])),
            tooltip=[alt.Tooltip("seri:N", title="Seri"), alt.Tooltip("epoch:Q", title="Epoch"),
                     alt.Tooltip("nilai:Q", title=title, format=".3f")])
        layers = [line]
        if "phase" in h and (h["phase"] == 2).any():
            xb = int((h["phase"] == 1).sum()) + 0.5
            layers.append(alt.Chart(pd.DataFrame({"x": [xb]})).mark_rule(strokeDash=[5, 4], color=PAL["muted"]).encode(x="x:Q"))
        out.append(style_chart(alt.layer(*layers).properties(height=250, title=title).interactive()))
    return out


def recall_chart(cm, color):
    d = pd.DataFrame({"kelas": [DISPLAY[c] for c in CLASSES],
                      "recall": [float(cm.loc[c, c]) / float(cm.loc[c].sum()) for c in CLASSES]})
    bars = alt.Chart(d).mark_bar(cornerRadiusEnd=6, color=color).encode(
        y=alt.Y("kelas:N", sort=None, title=None),
        x=alt.X("recall:Q", scale=alt.Scale(domain=[0, 1.12]), title="Recall"),
        tooltip=[alt.Tooltip("kelas:N", title="Kelas"), alt.Tooltip("recall:Q", title="Recall", format=".1%")])
    txt = bars.mark_text(align="left", dx=5, color=PAL["ink"]).encode(text=alt.Text("recall:Q", format=".1%"))
    return style_chart((bars + txt).properties(height=210))


def selective_chart(conf, ok, t):
    rows = []
    for th in np.linspace(0.5, 0.995, 60):
        m = (conf >= th).values
        rows.append({"ambang": float(th), "Cakupan": float(m.mean()),
                     "Akurasi": float(ok.values[m].mean()) if m.any() else np.nan})
    d = pd.DataFrame(rows).melt("ambang", var_name="seri", value_name="nilai")
    line = alt.Chart(d).mark_line(strokeWidth=2.4).encode(
        x=alt.X("ambang:Q", title="Ambang confidence minimum"),
        y=alt.Y("nilai:Q", title=None, scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("seri:N", title=None, scale=alt.Scale(domain=["Akurasi", "Cakupan"], range=[PAL["c1"], PAL["c2"]])),
        tooltip=[alt.Tooltip("seri:N", title="Seri"), alt.Tooltip("ambang:Q", title="Ambang", format=".2f"),
                 alt.Tooltip("nilai:Q", title="Nilai", format=".1%")])
    rule = alt.Chart(pd.DataFrame({"x": [t]})).mark_rule(color=PAL["amber"], strokeDash=[4, 3], strokeWidth=2).encode(x="x:Q")
    return style_chart(alt.layer(line, rule).properties(height=240))


# ----------------------------------------------------------------- data dan model
@st.cache_data(show_spinner=False)
def _read_csv(path_str, **kw):
    return pd.read_csv(path_str, **kw)


def quiet_csv(rel, **kw):
    p = ROOT / rel
    return _read_csv(str(p), **kw) if p.exists() else None


def load_csv(rel, **kw):
    df = quiet_csv(rel, **kw)
    if df is None:
        st.warning(f"File `{rel}` tidak ditemukan. Jalankan notebook terkait terlebih dahulu.")
    return df


def load_cmp():
    cmp = load_csv("outputs/metrics/model_comparison.csv", index_col=0)
    if cmp is not None:
        cmp = cmp.rename(index=CNAME)
        cmp.index.name = "model"
    return cmp


@st.cache_resource(show_spinner="Memuat model...")
def load_model(name):
    fname, arch, _ = MODELS[name]
    path = MODEL_DIR / fname
    if not path.exists():
        return None, arch
    model = CustomCNN() if arch == "custom_cnn" else build_mobilenetv2(pretrained=False)
    load_checkpoint(path, model, "cpu")
    model.eval()
    return model, arch


@st.cache_resource
def get_lock():
    # hook Grad-CAM dipasang pada model bersama, jadi inferensi dibuat bergantian antar sesi
    return threading.Lock()


@st.cache_data(show_spinner=False, max_entries=20)
def infer(name, data):
    model, arch = load_model(name)
    if model is None:
        return None
    with get_lock():
        e = explain(model, arch, io.BytesIO(data), "cpu")
    return {"rgb": e["rgb"], "cam": e["cam"], "probs": e["probs"], "pred": e["pred"]}


def read_upload(uploaded):
    """Validasi unggahan. Mengembalikan (bytes, pesan_error)."""
    if uploaded.size > MAX_UPLOAD_MB * 1024 * 1024:
        return None, f"Ukuran file melebihi {MAX_UPLOAD_MB} MB."
    data = uploaded.getvalue()
    try:
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
            if w < 64 or h < 64:
                return None, "Gambar terlalu kecil (minimal 64 x 64 piksel)."
            if w * h > 25_000_000:
                return None, "Resolusi gambar terlalu besar."
            im.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        return None, "File bukan gambar yang valid."
    return data, None


def list_samples():
    if not SAMPLE_DIR.exists():
        return []
    return sorted(p for p in SAMPLE_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def truth_from_name(name):
    prefix = name.split("_")[0].lower()
    return prefix if prefix in CLASSES else None


def heatmap_image(cam):
    return (matplotlib.colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)


def judge(name, pred_cls, truth):
    """Bandingkan prediksi dengan label asli (jika diketahui) dan hubungkan dengan error analysis."""
    if truth is None:
        return
    if pred_cls == truth:
        st.success("Prediksi sesuai dengan label asli.")
        return
    msg = f"Salah: label asli **{DISPLAY[truth]}**, diprediksi **{DISPLAY[pred_cls]}**."
    cm = quiet_csv(f"outputs/metrics/test_confusion_{MODELS[name][2]}.csv", index_col=0)
    if cm is not None and truth in cm.index and pred_cls in cm.columns:
        n, tot = int(cm.loc[truth, pred_cls]), int(cm.loc[truth].sum())
        msg += (f" Pada data Testing, model ini juga salah memprediksi {n} dari {tot} gambar "
                f"{DISPLAY[truth]} ({n / tot:.1%}) sebagai {DISPLAY[pred_cls]}. Lihat halaman Error Analysis.")
    st.error(msg)


# ----------------------------------------------------------------- halaman
def page_dashboard():
    hero('Klasifikasi MRI Otak dengan <span class="grad">Deep Learning</span>',
         "Membandingkan Custom CNN dan MobileNetV2 untuk mengenali empat kelas citra MRI otak, "
         "lengkap dengan penjelasan Grad-CAM dan analisis kesalahan.",
         chips=["Custom CNN", "MobileNetV2", "Grad-CAM", "Error Analysis", "Streamlit"])
    say("Hai, aku <b>Brainy</b>! Aku belajar mengenali empat jenis citra MRI otak. Kalau aku salah tebak, tolong dimaklumi ya, "
        "aku masih belajar. Aku <b>bukan dokter</b>, jadi jangan jadikan aku patokan medis.")
    sm = load_csv("data/metadata/split_manifest.csv")
    cmp = load_cmp()

    c1, c2, c3, c4 = st.columns(4)
    if sm is not None:
        n = sm["split"].value_counts()
        c1.markdown(H(stat("Gambar setelah cleaning", f"{len(sm):,}", "dari 7.200 gambar awal", 1)), unsafe_allow_html=True)
        c2.markdown(H(stat("Train / Val / Test", f"{n.get('train', 0):,} / {n.get('val', 0):,} / {n.get('test', 0):,}", "tanpa kebocoran antar-split", 2)), unsafe_allow_html=True)
    c3.markdown(H(stat("Jumlah kelas", str(len(CLASSES)), "glioma, meningioma, tanpa tumor, pituitary", 3)), unsafe_allow_html=True)
    if cmp is not None:
        best = cmp["accuracy"].idxmax()
        c4.markdown(H(stat("Akurasi Testing terbaik", f"{cmp.loc[best, 'accuracy']:.1%}", best, 4)), unsafe_allow_html=True)

    if cmp is not None:
        sec("Head-to-head pada data Testing")
        best = cmp["accuracy"].idxmax()
        cols = st.columns(2)
        for col, m in zip(cols, cmp.index):
            badge = '<span class="badge">Terbaik</span>' if m == best else ""
            col.markdown(H(
                f'<div class="glass fade"><div style="display:flex;align-items:center;margin-bottom:.4rem">'
                f'<span style="width:10px;height:10px;border-radius:50%;background:{mcolor(m)};margin-right:.5rem"></span>'
                f'<b style="font-size:1.15rem">{m}</b>{badge}</div>'
                f'<div class="muted" style="margin-bottom:.5rem">{int(cmp.loc[m, "parameter"]):,} parameter · {cmp.loc[m, "ukuran_file_mb"]:.1f} MB</div>'
                + metric_rows(cmp.loc[[m]], ["accuracy", "f1_macro"]) + "</div>"), unsafe_allow_html=True)
        st.altair_chart(metrics_chart(cmp, list(METRIC_LABEL)), theme=None)
        st.caption("Arahkan kursor ke batang untuk melihat nilainya.")

    sec("Alur proyek")
    steps = [("01", "Cleaning", "Duplikat persis dan near-duplicate"), ("02", "Split", "Stratified, group-aware"),
             ("03", "Augmentasi", "On-the-fly, hanya pada Train"), ("04", "Training", "Custom CNN dan MobileNetV2"),
             ("05", "Evaluasi", "Testing dan uji McNemar"), ("06", "Grad-CAM", "Menjelaskan prediksi"),
             ("07", "Web app", "Streamlit")]
    md('<div class="steps">' + "".join(
        f'<div class="step fade d{min(i % 4 + 1, 4)}"><div class="n">{n}</div><div class="t">{t}</div><div class="d">{d}</div></div>'
        for i, (n, t, d) in enumerate(steps)) + "</div>")
    st.write("")
    if "prediction" in PAGE:
        st.page_link(PAGE["prediction"], label="Coba prediksi sekarang", icon=":material/arrow_forward:")
    page_footer()


def page_dataset():
    hero('Informasi <span class="grad">Dataset</span>',
         "Brain Tumor MRI Dataset dari Kaggle: empat kelas, dibersihkan dari duplikat, dan dipisah tanpa kebocoran antar-split.",
         chips=["Kaggle", "Masoud Nickparvar", "224 x 224", "ImageNet norm"])
    st.markdown("Sumber: Masoud Nickparvar, "
                "[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Kaggle).")
    desc = {"glioma": "Tumor yang berasal dari sel glial otak.",
            "meningioma": "Tumor yang tumbuh dari selaput pelindung otak (meninges).",
            "notumor": "Citra MRI otak tanpa tumor.",
            "pituitary": "Tumor pada kelenjar hipofisis di dasar otak."}
    cols = st.columns(4)
    for i, (col, c) in enumerate(zip(cols, CLASSES)):
        col.markdown(H(f'<div class="glass fade d{i + 1}"><b>{DISPLAY[c]}</b><div class="muted">{desc[c]}</div></div>'),
                     unsafe_allow_html=True)

    sm = load_csv("data/metadata/split_manifest.csv")
    if sm is not None:
        sec("Distribusi setelah cleaning dan split")
        st.altair_chart(split_chart(sm), theme=None)
        st.caption("Testing = Testing asli dataset (setelah cleaning). Validation = 20% dari Training, stratified dan group-aware, seed 42.")

    cm = load_csv("data/metadata/cleaned_manifest.csv")
    if cm is not None:
        sec("Corong cleaning")
        n0 = len(cm)
        n_exact = int((cm["drop_reason"].fillna("") == "duplikat_persis").sum())
        n_keep = int(cm["keep"].sum())
        n_near = n0 - n_exact - n_keep
        rows = [("Dataset awal", n0, "var(--c2)"), ("Setelah buang duplikat persis", n0 - n_exact, "var(--c1)"),
                ("Setelah buang near-duplicate bocor/ambigu", n_keep, "var(--green)")]
        html = ""
        for lab, v, color in rows:
            html += (f'<div class="mline"><span class="mn" style="width:260px">{lab}</span><span class="track">'
                     f'<span class="fill" style="--w:{v / n0 * 100:.1f}%;background:{color}"></span></span>'
                     f'<span class="val" style="width:70px">{v:,}</span></div>')
        md(f'<div class="glass">{html}<div class="muted" style="margin-top:.6rem">{n_exact} duplikat persis dan {n_near} '
           f'near-duplicate dibuang. Tidak ada gambar yang dihapus dari disk; keputusan dicatat pada kolom <code>keep</code>.</div></div>')

    samples = list_samples()
    if samples:
        sec("Jelajahi contoh gambar")
        opts = [DISPLAY[c] for c in CLASSES]
        pick = st.radio("Kelas", opts, horizontal=True, key="ds_class", label_visibility="collapsed")
        key = CLASSES[opts.index(pick)]
        pics = [p for p in samples if truth_from_name(p.name) == key][:4]
        if pics:
            cols = st.columns(len(pics))
            for col, p in zip(cols, pics):
                col.image(str(p), width=200)

    sec("Karakteristik gambar dan preprocessing")
    st.markdown(
        "- Format JPEG; campuran mode grayscale dan RGB; ukuran beragam (± 150 sampai 1.446 piksel, median 512 x 512).\n"
        "- Preprocessing sama untuk semua model: konversi RGB, resize **224 x 224**, normalisasi ImageNet.\n"
        "- Augmentasi hanya pada Train, on-the-fly (rotasi ±10°, affine ringan, brightness dan contrast, horizontal flip), "
        "peluang 70% per gambar, tanpa menyimpan gambar baru.\n"
        "- Loss dibobot berdasarkan frekuensi kelas pada Train.")
    page_footer()


def page_predict():
    hero('Prediksi <span class="grad">Citra MRI</span>',
         "Unggah citra MRI otak atau pilih contoh, lalu lihat prediksi, probabilitas tiap kelas, dan area yang memengaruhi keputusan model.",
         chips=["Grad-CAM interaktif", "Perbandingan dua model", "Analisis kesalahan"])
    notice(DISCLAIMER)

    samples = list_samples()
    sources = ["Unggah gambar"] + (["Contoh gambar"] if samples else [])
    c1, c2 = st.columns(2)
    with c1:
        sec("Sumber gambar")
        src = st.radio("Sumber gambar", sources, horizontal=True, key="src_pick", label_visibility="collapsed")
    with c2:
        sec("Model")
        choice = st.radio("Model", ["MobileNetV2", "Custom CNN", "Keduanya"], horizontal=True, key="model_pick", label_visibility="collapsed")

    left, right = st.columns([1, 2.3], gap="large")
    data, default_truth, tag = None, None, "upload"
    with left:
        sec("1 · Pilih gambar")
        if src == "Unggah gambar":
            up = st.file_uploader("Seret dan lepas citra MRI (JPG atau PNG)", type=["jpg", "jpeg", "png"])
            if up is not None:
                data, err = read_upload(up)
                tag = f"up_{up.name}_{up.size}"
                if err:
                    st.error(err)
        else:
            names = [p.name for p in samples]
            cur = st.session_state.get("sample")
            if cur not in names:
                cur = names[0]
            cols = st.columns(4)
            for i, p in enumerate(samples[:8]):
                with cols[i % 4]:
                    st.image(str(p), width=70)
                    if st.button("Dipilih" if p.name == cur else "Pilih", key=f"pick_{p.name}", disabled=(p.name == cur)):
                        st.session_state["sample"] = p.name
                        st.rerun()
            data = (SAMPLE_DIR / cur).read_bytes()
            default_truth = truth_from_name(cur)
            tag = f"sm_{cur}"

        options = ["Tidak diketahui"] + [DISPLAY[c] for c in CLASSES]
        idx = CLASSES.index(default_truth) + 1 if default_truth else 0
        truth_label = st.selectbox("Label asli (opsional)", options, index=idx, key=f"truth_{tag}")
        truth = None if truth_label == "Tidak diketahui" else CLASSES[options.index(truth_label) - 1]

        sec("2 · Atur tampilan")
        alpha = st.slider("Intensitas Grad-CAM", 0.1, 0.9, 0.45, 0.05)
        if data is not None:
            st.image(Image.open(io.BytesIO(data)).convert("RGB"), caption="Gambar yang dianalisis", width=260)

    with right:
        if data is None:
            say("Taruh citra MRI di panel kiri atau pilih contoh, ya! Aku hanya mengenal empat kelas: <b>Glioma</b>, "
                "<b>Meningioma</b>, <b>Tanpa tumor</b>, dan <b>Pituitary</b>. Gambar non-MRI tetap akan kutebak ke salah satu kelas itu, "
                "jadi hasilnya tidak bermakna.")
        else:
            names = ["MobileNetV2", "Custom CNN"] if choice == "Keduanya" else [choice]
            sec("3 · Hasil")
            with st.spinner("Memproses..."):
                results = {n: infer(n, data) for n in names}
            if len(names) == 2 and all(results[n] is not None for n in names):
                same = results[names[0]]["pred"] == results[names[1]]["pred"]
                md('<span class="chip ok">Kedua model sepakat</span>' if same else
                   '<span class="chip warn">Kedua model berbeda pendapat</span>')
            cols = st.columns(len(names))
            for col, name in zip(cols, names):
                with col:
                    with st.container(border=True):
                        res = results[name]
                        if res is None:
                            st.error(f"File model untuk {name} tidak ditemukan di folder `models/`.")
                            continue
                        md(result_html(name, res["pred"], res["probs"]))
                        t1, t2, t3 = st.tabs(["Overlay", "Heatmap", "Asli"])
                        with t1:
                            st.image(overlay_cam(res["rgb"], res["cam"], alpha), width=270)
                        with t2:
                            st.image(heatmap_image(res["cam"]), width=270)
                        with t3:
                            st.image(res["rgb"], width=270)
                        judge(name, CLASSES[res["pred"]], truth)
            valid = [r for r in results.values() if r is not None]
            if valid:
                confs = [float(r["probs"].max()) for r in valid]
                wrong = truth is not None and any(CLASSES[r["pred"]] != truth for r in valid)
                if wrong:
                    say("Ups, tebakanku ada yang meleset. Yuk lihat halaman <b>Error Analysis</b> untuk tahu kenapa.", "oops")
                elif min(confs) < LOW_CONF:
                    say("Hmm, aku kurang yakin dengan yang satu ini. Jangan terlalu dipercaya ya.", "unsure")
                else:
                    say("Aku cukup yakin! Tapi ingat, yakin belum tentu benar, dan aku <b>bukan dokter</b>.", "happy")
            st.caption("Confidence tinggi bukan jaminan hasil benar: pada Testing, MobileNetV2 tetap membuat beberapa kesalahan "
                       "dengan confidence 100%. Grad-CAM menunjukkan area berpengaruh pada skor, bukan lokasi tumor yang terverifikasi.")


def page_compare():
    hero('Perbandingan <span class="grad">Model</span>',
         "Custom CNN dan MobileNetV2 dievaluasi pada data Testing yang sama.",
         chips=["Accuracy", "Precision", "Recall", "F1", "McNemar"])
    cmp = load_cmp()
    if cmp is None:
        return

    sec("Metrik pada data Testing")
    md('<div class="glass">' + metric_rows(cmp, list(METRIC_LABEL)) + "</div>")
    st.altair_chart(metrics_chart(cmp, list(METRIC_LABEL)), theme=None)

    f1 = {}
    for m in cmp.index:
        rep = quiet_csv(f"outputs/metrics/test_classification_report_{MODELS[m][2]}.csv", index_col=0)
        if rep is not None:
            f1[m] = rep["f1-score"]
    if len(f1) == len(cmp.index):
        sec("F1-score per kelas")
        st.altair_chart(f1_chart(f1), theme=None)

    sec("Ukuran dan kecepatan")
    cols = st.columns(len(cmp.index))
    for col, m in zip(cols, cmp.index):
        col.markdown(H(
            f'<div class="glass"><b>{m}</b><div class="muted" style="margin-top:.4rem">'
            f'{int(cmp.loc[m, "parameter"]):,} parameter<br>{cmp.loc[m, "ukuran_file_mb"]:.2f} MB<br>'
            f'{cmp.loc[m, "ms_per_gambar_cpu"]:.1f} ms per gambar (forward, CPU)<br>'
            f'Akurasi Validation {cmp.loc[m, "val_acc_saat_training"]:.1%} → Testing {cmp.loc[m, "accuracy"]:.1%}</div></div>'),
            unsafe_allow_html=True)

    sec("Signifikansi statistik")
    st.markdown("Uji McNemar pada 1.582 gambar Testing: hanya MobileNetV2 benar pada **136** gambar, hanya CNN benar "
                "pada **20** gambar (p ≈ 2e-22). Selisih performa kedua model **bermakna secara statistik**.")

    sec("Mengapa dua model ini?")
    a, b = st.columns(2)
    p_cnn, p_mnv = int(cmp.loc["Custom CNN", "parameter"]), int(cmp.loc["MobileNetV2", "parameter"])
    a.markdown(H(f'<div class="glass"><b style="color:var(--c2)">Custom CNN</b> · ± {p_cnn / 1e6:.2f} juta parameter'
                 '<div class="muted" style="margin-top:.4rem">Baseline yang dilatih dari nol: 5 blok Conv-BatchNorm-ReLU-MaxPool dan classifier kecil. '
                 'Dipilih agar terlihat seberapa jauh model sederhana belajar tanpa pengetahuan sebelumnya, ringan di CPU, '
                 'dan mudah dijelaskan serta dianalisis dengan Grad-CAM.</div></div>'), unsafe_allow_html=True)
    b.markdown(H(f'<div class="glass"><b style="color:var(--c1)">MobileNetV2</b> · ± {p_mnv / 1e6:.2f} juta parameter'
                 '<div class="muted" style="margin-top:.4rem">Transfer learning dari bobot ImageNet. Dipilih karena data latih terbatas (± 4 ribu gambar), '
                 'arsitekturnya ringan (depthwise separable convolution) sehingga cocok untuk CPU dan hosting gratis, '
                 'dan fitur visual yang sudah dipelajari mempercepat serta menstabilkan pelatihan.</div></div>'), unsafe_allow_html=True)

    sec("Upaya meningkatkan akurasi")
    with st.expander("Lihat daftar upaya", expanded=True):
        st.markdown(
            "- **Preprocessing lebih baik:** pembersihan duplikat persis dan near-duplicate, serta split group-aware agar evaluasi tidak bocor.\n"
            "- **Ketidakseimbangan kelas:** loss dibobot berdasarkan frekuensi kelas pada Train.\n"
            "- **Augmentasi terkendali** hanya pada Train, di bawah batas rasio 1:4.\n"
            "- **Transfer learning dua fase** (classifier saja, lalu fine-tuning blok akhir) dengan learning rate lebih kecil.\n"
            "- **Early Stopping dan checkpoint terbaik** berdasarkan val loss, serta perpanjangan epoch CNN dari 15 ke 30 setelah terlihat belum konvergen.")
    page_footer()


def page_eval():
    hero('Metrik <span class="grad">Evaluasi</span>',
         "Evaluasi pada data Testing (1.582 gambar) yang tidak dipakai untuk training maupun pemilihan model, "
         "serta kurva training untuk memeriksa underfitting dan overfitting.",
         chips=["Classification report", "Confusion matrix", "Kurva training"])
    cmp = load_cmp()
    tabs = st.tabs(list(MODELS))
    for tab, name in zip(tabs, MODELS):
        key = MODELS[name][2]
        with tab:
            if cmp is not None and name in cmp.index:
                r = cmp.loc[name]
                cs = st.columns(4)
                for i, (c, lab) in enumerate([("accuracy", "Accuracy"), ("precision_macro", "Precision (macro)"),
                                              ("recall_macro", "Recall (macro)"), ("f1_macro", "F1 (macro)")]):
                    cs[i].markdown(H(stat(lab, f"{r[c]:.1%}", name, i + 1)), unsafe_allow_html=True)
            rep = load_csv(f"outputs/metrics/test_classification_report_{key}.csv", index_col=0)
            cm = load_csv(f"outputs/metrics/test_confusion_{key}.csv", index_col=0)
            c1, c2 = st.columns([3, 2])
            with c1:
                sec("Classification report")
                if rep is not None:
                    md(table_html(rep))
            with c2:
                sec("Confusion matrix")
                if cm is not None:
                    st.altair_chart(confusion_chart(cm), theme=None)
                    st.caption("Angka = jumlah gambar; warna = proporsi per kelas asli. Arahkan kursor untuk detail.")

            hist = quiet_csv(f"outputs/metrics/{key}_history.csv")
            if hist is not None:
                sec("Kurva training")
                lc, ac = curves_charts(hist)
                g1, g2 = st.columns(2)
                g1.altair_chart(lc, theme=None)
                g2.altair_chart(ac, theme=None)
                b = hist.loc[hist["val_loss"].idxmin()]
                fit = pd.DataFrame({
                    "Akurasi Train": [float(b["train_acc"])], "Akurasi Validation": [float(b["val_acc"])],
                    "Selisih (Train - Val)": [float(b["train_acc"] - b["val_acc"])],
                    "Loss Train": [float(b["train_loss"])], "Loss Validation": [float(b["val_loss"])],
                    "Jumlah epoch": [int(len(hist))]}, index=["Epoch terbaik"])
                md(table_html(fit))
                st.caption("Metrik Train dihitung saat augmentasi dan dropout aktif sehingga bisa lebih rendah dari Validation. "
                           "Kurva Train dan Validation yang berdekatan menunjukkan tidak ada tanda overfitting. "
                           "Seret atau zoom pada grafik untuk memperbesar.")
    page_footer()


def page_errors():
    hero('<span class="grad">Error Analysis</span>',
         "Pola kesalahan klasifikasi pada data Testing: kelas yang tertukar, tingkat keyakinan model, dan contoh kesalahan dengan Grad-CAM.",
         chips=["Kelas tertukar", "Confidence", "Grad-CAM pada kesalahan"], mood="oops")
    sec("Model")
    name = st.radio("Model", list(MODELS), horizontal=True, key="err_model", label_visibility="collapsed")
    key = MODELS[name][2]
    cm = load_csv(f"outputs/metrics/test_confusion_{key}.csv", index_col=0)

    if cm is not None:
        rows = []
        for t in cm.index:
            for p in cm.columns:
                if t != p and cm.loc[t, p] > 0:
                    rows.append({"asli": t, "pred": p, "n": int(cm.loc[t, p]), "pct": 100 * cm.loc[t, p] / cm.loc[t].sum()})
        err = pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)
        c1, c2, c3 = st.columns(3)
        c1.markdown(H(stat("Salah prediksi", f"{int(err['n'].sum())}", f"dari {int(cm.values.sum()):,} gambar Testing", 1)), unsafe_allow_html=True)
        c2.markdown(H(stat("Error rate", f"{err['n'].sum() / cm.values.sum():.1%}", name, 2)), unsafe_allow_html=True)
        top = err.iloc[0]
        c3.markdown(H(stat("Paling sering tertukar", f"{DISPLAY[top['asli']]} → {DISPLAY[top['pred']]}", f"{int(top['n'])} gambar ({top['pct']:.1f}%)", 3)), unsafe_allow_html=True)

        l, r = st.columns([2, 3])
        with l:
            sec("Pasangan kelas tertukar")
            md("".join(f'<div class="pair"><div>{DISPLAY[x.asli]} → {DISPLAY[x.pred]}</div><span>{x.n} ({x.pct:.1f}%)</span></div>'
                       for x in err.head(5).itertuples()))
            sec("Recall per kelas")
            st.altair_chart(recall_chart(cm, mhex(name)), theme=None)
        with r:
            sec("Confusion matrix")
            st.altair_chart(confusion_chart(cm), theme=None)

    pr = quiet_csv("assets/test_predictions.csv")
    if pr is not None:
        sec("Simulasi: bagaimana jika prediksi yakin saja yang diterima?")
        conf, ok = pr[f"conf_{key}"], pr[f"benar_{key}"]
        t = st.slider("Ambang confidence minimum", 0.50, 0.99, 0.90, 0.01)
        m = conf >= t
        acc_acc = float(ok[m].mean()) if m.any() else float("nan")
        wrong_total, wrong_left = int((~ok).sum()), int((~ok & m).sum())
        s1, s2, s3 = st.columns(3)
        s1.markdown(H(stat("Gambar diterima", f"{m.mean():.1%}", f"{int(m.sum())} dari {len(pr)}", 1)), unsafe_allow_html=True)
        s2.markdown(H(stat("Akurasi pada yang diterima", f"{acc_acc:.1%}", "pada data Testing", 2)), unsafe_allow_html=True)
        s3.markdown(H(stat("Kesalahan yang masih lolos", f"{wrong_left} / {wrong_total}", "karena model yakin tetapi salah", 3)), unsafe_allow_html=True)
        st.altair_chart(selective_chart(conf, ok, t), theme=None)
        st.caption("Eksploratif, dihitung pada data Testing dan tidak dipakai untuk menyetel model. Meskipun ambang dinaikkan, "
                   "sebagian kesalahan tetap lolos karena model overconfident.")

    sec("Contoh kesalahan dengan Grad-CAM (MobileNetV2)")
    t1, t2 = st.tabs(["Kesalahan paling yakin", "Salah di kedua model"])
    for tab, fname, cap in [(t1, "09_error_gradcam_confident.png", "Enam kesalahan dengan confidence tertinggi"),
                            (t2, "09_error_gradcam_both_wrong.png", "Enam gambar acak yang salah di kedua model")]:
        with tab:
            p = ASSET_DIR / fname
            if p.exists():
                st.image(str(p), caption=cap, width=520)
            else:
                st.info(f"Gambar `assets/{fname}` belum ada. Salin dari `outputs/gradcam/`.")
    st.caption("Kolom ketiga menampilkan peta untuk kelas label asli. Jika probabilitasnya mendekati nol, peta itu hanya noise "
               "yang diperbesar oleh normalisasi dan tidak boleh ditafsirkan.")

    sec("Temuan")
    findings = [
        ("Glioma adalah kelas tersulit", "Pada MobileNetV2, recall glioma ± 0,79 (precision ± 0,99): sebagian diprediksi meningioma atau tanpa tumor. CNN lebih sering memprediksi *tanpa tumor* untuk gambar bertumor."),
        ("Kesalahan yakin terjadi saat lesi tidak di pusat", "Pada kesalahan ber-confidence 100%, area panas Grad-CAM berupa gumpalan di tengah otak, sedangkan lesi berada di sisi lateral atau depan. Model tampak sebagian bergantung pada fitur pusat otak."),
        ("Ada gambar dengan karakter berbeda", "Misalnya tampak seperti CT atau kontras sangat berbeda, tetapi tetap diprediksi dengan yakin."),
        ("Penurunan Validation ke Testing", "Gambar non-512 x 512 berjumlah ± 37% di Testing dibanding ± 19% di Train, dan error rate-nya jauh lebih tinggi (MobileNetV2: 12,7% vs 3,1%). Ini mengindikasikan perbedaan sumber atau protokol pencitraan, bukan bukti pasti."),
        ("Model overconfident", "Kesalahan terparah memiliki confidence 1,00, sehingga confidence tidak boleh dipakai sebagai jaminan."),
    ]
    for title, body in findings:
        with st.expander(title):
            st.markdown(body)

    sec("Saran perbaikan")
    st.markdown("- Split berbasis pasien atau sumber data, serta data dari sumber yang lebih beragam.\n"
                "- Resolusi peta fitur yang lebih halus untuk penjelasan yang lebih presisi.\n"
                "- Kalibrasi confidence (misalnya temperature scaling) agar skor lebih jujur.\n"
                "- Validasi oleh ahli radiologi sebelum penggunaan klinis apa pun.")
    page_footer()


def page_about():
    hero('Tentang <span class="grad">Proyek</span>',
         "Deep Learning-Based Brain Tumor MRI Classification Using CNN and MobileNetV2 with Grad-CAM Explainability",
         chips=["UAP Machine Learning", "Laboratorium Informatika", "UMM"])
    st.markdown(f"**Pengembang:** {AUTHOR}")
    if GITHUB_URL:
        st.markdown(f"**Repository:** [{GITHUB_URL}]({GITHUB_URL})")
    a, b = st.columns(2)
    with a:
        sec("Teknologi")
        md('<div class="chips">' + "".join(f'<span class="chip">{t}</span>' for t in
           ["Python", "PyTorch", "Torchvision", "NumPy", "Pandas", "Scikit-learn", "Pillow", "Altair", "Streamlit", "PDM", "Jupyter"]) + "</div>")
        sec("Sumber dataset")
        st.markdown("Masoud Nickparvar, *Brain Tumor MRI Dataset*, Kaggle. Periksa lisensi dan versi pada halaman dataset.")
    with b:
        sec("Keterbatasan")
        st.markdown(
            "- Satu dataset publik tanpa ID pasien, sehingga kebocoran antar irisan pasien yang sama tidak dapat dikesampingkan sepenuhnya.\n"
            "- Tidak ada validasi klinis maupun anotasi lokasi tumor untuk menilai Grad-CAM secara kuantitatif.\n"
            "- Performa menurun pada gambar dengan ukuran atau protokol yang jarang di data Training.\n"
            "- Model overconfident pada sebagian kesalahan.")
    page_footer()


def main():
    top_l, top_r = st.columns([5, 2])
    with top_r:
        mode = st.radio("Tema", ["Terang", "Gelap"], index=1, horizontal=True, key="mode", label_visibility="collapsed")
    PAL.clear()
    PAL.update(PALETTES[mode])
    st.markdown(CSS + css_vars(), unsafe_allow_html=True)
    with top_l:
        md('<div class="brand">🧠 Brainy · Brain Tumor <span>MRI</span> Classifier</div>')

    PAGE["dashboard"] = st.Page(page_dashboard, title="Dashboard", icon=":material/dashboard:", url_path="dashboard", default=True)
    PAGE["dataset"] = st.Page(page_dataset, title="Dataset", icon=":material/database:", url_path="dataset")
    PAGE["prediction"] = st.Page(page_predict, title="Prediction", icon=":material/biotech:", url_path="prediction")
    PAGE["comparison"] = st.Page(page_compare, title="Model Comparison", icon=":material/compare_arrows:", url_path="comparison")
    PAGE["evaluation"] = st.Page(page_eval, title="Evaluation", icon=":material/analytics:", url_path="evaluation")
    PAGE["errors"] = st.Page(page_errors, title="Error Analysis", icon=":material/troubleshoot:", url_path="error-analysis")
    PAGE["about"] = st.Page(page_about, title="About", icon=":material/info:", url_path="about")
    st.navigation(list(PAGE.values()), position="top").run()


main()