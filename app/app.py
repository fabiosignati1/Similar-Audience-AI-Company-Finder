# -*- coding: utf-8 -*-
"""
Similar Audience B2B — Streamlit app
Run:  streamlit run app.py
"""
import os
import json
import re
import time
import base64
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchAny, HnswConfigDiff,
)

# ---------------------------------------------------------------- configuration
ART = Path(__file__).resolve().parent
load_dotenv(ART / ".env")                # API keys, if any

# The original artifacts are built from licensed data and are not in the repository. When they are
# missing, the app uses the fictional companies created by make_demo_data.py.
DATA = ART
if not (ART / "embeddings.npz").exists() and (ART / "demo_data" / "embeddings.npz").exists():
    DATA = ART / "demo_data"
CONFIG_PATH  = DATA / "config.json"
EMB_PATH     = DATA / "embeddings.npz"
PAYLOAD_PATH = DATA / "payload.parquet"
SIG_PATH     = DATA / "embeddings.sig"   # optional MD5 of embeddings.npz (integrity check)
DB_PATH      = DATA / "qdrant_db"         # on-disk Qdrant index (built once, reused across restarts)

# Embedding models served via the OpenRouter embeddings API (too big to run locally on CPU).
# For these the query is embedded through the API; the pre-computed DB vectors come from the npz.
API_EMBED_MODELS = {
    "qwen/qwen3-embedding-8b",
    "qwen/qwen3-embedding-4b",
    "qwen/qwen3-embedding-0.6b",
}
OPENROUTER_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()

DEFAULT_CFG = {
    "model_id": "intfloat/multilingual-e5-base",
    "backend": "local",   # "local" = sentence-transformers on CPU · "openrouter" = embeddings API
    "query_prefix": "query: ", "passage_prefix": "passage: ", "dim": 768,
    "fields": ["activity", "industries", "target", "business_model", "stack"],
    "field_labels_ui": {
        "activity":       "What the company does",
        "industries":     "Industries served",
        "target":         "Type of customers",
        "business_model": "Business model",
        "stack":          "Technologies used",
    },
}

# Model used for intent reading, re-ranking and reasons. Override with the env var
# OPENROUTER_MODEL (e.g. "openrouter/free" to stay on free models).
LLM_MODEL       = os.getenv("OPENROUTER_MODEL", "openai/gpt-6-luna")
OPENROUTER_BASE = "https://openrouter.ai/api/v1"

LEVELS       = {"Doesn't matter": 0.0, "A little": 0.3, "Somewhat": 0.6, "Very important": 1.0}
LEVELS_ORDER = list(LEVELS.keys())

FIELD_LABELS_EN = {
    "activity":       "what it does",
    "industries":     "industries served",
    "target":         "customers / target audience",
    "business_model": "business model",
    "stack":          "technologies used",
}

# ---------------------------------------------------------------- page config + CSS
BRAND     = ART / "assets" / "branding"
_FAVICON  = BRAND / "favicon-192.png"
_AVATAR   = BRAND / "soundsgood-avatar.png"

st.set_page_config(page_title="Similar Audience · SoundsGood",
                   page_icon=str(_FAVICON) if _FAVICON.exists() else "◎", layout="wide")
# No st.logo(): the sidebar is a working panel — its top space goes to the filters, and the
# product identity is already carried by the main header (archer avatar + name + claim).

st.markdown("""
<style>
/* ── Palette ────────────────────────────────────────────────────── */
:root {
    --bg:        #14314F;   /* blu notte — sfondo principale (SoundsGood) */
    --bg2:       #0E2338;   /* blu notte scuro — sidebar                  */
    --bg3:       #0A1B2B;   /* blu ancora più scuro — hover/accenti       */
    --panel:     #1C3E63;   /* blu — pannelli/card/input                   */
    --border:    #2E5A82;   /* blu medio — bordi                          */
    --ink:       #FFFFFF;   /* bianco — testo principale su scuro         */
    --ink2:      #AFC6DD;   /* azzurro chiaro — testo secondario          */
    --white:     #FFFFFF;   /* bianco — testo su scuro                    */
    --accent:    #F08838;   /* arancio — accento bottoni (SoundsGood)     */
    --accent2:   #D4752C;   /* arancio scuro — hover                      */
    --accent3:   #50B0E0;   /* azzurro — accento secondario/link          */
}

/* ── Global ─────────────────────────────────────────────────────── */
/* base type scale: everything below is in rem, so this one value scales the whole UI */
html { font-size: 18px; }
html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--bg) !important;
    color: var(--ink) !important;
    font-family: 'Segoe UI','Helvetica Neue',Arial,sans-serif;
}
[data-testid="stHeader"] { background-color: var(--bg) !important; }

/* ── Sidebar ─────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background-color: var(--bg2) !important;
    border-right: 2px solid var(--bg3) !important;
}
[data-testid="stSidebar"] * { color: var(--white) !important; }
/* tighter vertical rhythm: the sidebar holds a lot of controls, every px saved is less scrolling */
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.45rem !important; }
[data-testid="stSidebar"] > div:first-child { padding-top: 1.1rem !important; }
[data-testid="stSidebar"] [data-testid="stSlider"] { padding-bottom: 0 !important; }
[data-testid="stSidebar"] label { margin-bottom: 0.1rem !important; }
/* live status chip: how many companies survive the current filters */
.sg-chip { display:block; padding:.45rem .7rem; border-radius:9px; font-size:.9rem;
           font-weight:600; margin:.1rem 0 .5rem; border:1px solid transparent; }
.sg-chip-ok   { background:rgba(80,176,224,.13); border-color:rgba(80,176,224,.45); color:var(--ink) !important; }
.sg-chip-warn { background:rgba(240,136,56,.15); border-color:rgba(240,136,56,.55); color:var(--accent) !important; }
.sg-chip-bad  { background:rgba(226,59,59,.16); border-color:rgba(226,59,59,.6);  color:#FFB4B4 !important; }
[data-testid="stSidebar"] h2 {
    color: var(--white) !important;
    font-size: 0.85rem !important;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    border-bottom: 1px solid rgba(255,255,255,0.15);
    padding-bottom: 0.3rem;
    margin-top: 1.2rem !important;
}
[data-testid="stSidebar"] .stCaption { color: rgba(253,246,237,0.6) !important; }
/* section heading carrying the mascot icon — same look as the plain h2 headings above */
.sg-sec { display:flex; align-items:center; gap:15px; margin:1.4rem 0 0.3rem;
          border-bottom:1px solid rgba(255,255,255,0.15); padding-bottom:0.5rem; }
.sg-sec-ico { flex:0 0 auto; width:66px; height:66px; border-radius:17px;
              border:2px solid rgba(240,136,56,0.8); box-shadow:0 3px 10px rgba(0,0,0,0.4); }
.sg-sec-txt { color:var(--white) !important; font-size:0.95rem; font-weight:700;
              text-transform:uppercase; letter-spacing:0.1em; line-height:1.25; }

/* slider track + thumb in sidebar */
[data-testid="stSidebar"] [data-baseweb="slider"] [role="slider"] {
    background-color: var(--white) !important;
    border-color: var(--white) !important;
}
[data-testid="stSidebar"] [data-baseweb="slider"] [data-highlighted="true"] {
    background-color: rgba(253,246,237,0.5) !important;
}
[data-testid="stSidebar"] [data-baseweb="slider"] [data-highlighted="false"] {
    background-color: rgba(253,246,237,0.2) !important;
}

/* select/multiselect in sidebar */
[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background-color: rgba(255,255,255,0.1) !important;
    border-color: rgba(255,255,255,0.3) !important;
}
[data-testid="stSidebar"] input { color: var(--white) !important; }
[data-testid="stSidebar"] [data-baseweb="tag"] {
    background-color: rgba(255,255,255,0.15) !important;
    color: var(--white) !important;
}

/* text input in sidebar */
[data-testid="stSidebar"] input[type="text"] {
    background-color: rgba(255,255,255,0.1) !important;
    border: 1px solid rgba(255,255,255,0.3) !important;
    color: var(--white) !important;
}

/* ── Typography (main) ───────────────────────────────────────────── */
h1 {
    font-size: 2.2rem !important;
    color: var(--ink) !important;
    font-weight: 400 !important;
    letter-spacing: -0.02em;
}
h2 {
    font-size: 0.82rem !important;
    color: var(--ink) !important;
    font-weight: 700 !important;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-top: 1.6rem !important;
}
p, label, div { color: var(--ink) !important; }
.stCaption { color: var(--ink2) !important; font-size: 0.88rem !important; }

/* ── Inputs (main area) ──────────────────────────────────────────── */
textarea, input[type="text"] {
    background-color: var(--panel) !important;
    border: 1.5px solid var(--border) !important;
    border-radius: 6px !important;
    color: var(--ink) !important;
    font-family: 'Segoe UI','Helvetica Neue',Arial,sans-serif !important;
    font-size: 0.95rem !important;
}
textarea:focus, input[type="text"]:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(240,136,56,0.35) !important;
}
/* placeholder */
textarea::placeholder, input::placeholder { color: var(--ink2) !important; opacity: 0.5; }

/* ── Buttons ─────────────────────────────────────────────────────── */
[data-testid="baseButton-primary"] {
    background-color: var(--accent) !important;
    color: var(--white) !important;
    border: none !important;
    border-radius: 6px !important;
    font-family: 'Segoe UI','Helvetica Neue',Arial,sans-serif !important;
    font-size: 0.95rem !important;
    letter-spacing: 0.02em;
    padding: 0.5rem 1.4rem !important;
}
[data-testid="baseButton-primary"]:hover {
    background-color: var(--accent2) !important;
}
[data-testid="baseButton-secondary"] {
    background-color: var(--panel) !important;
    color: var(--accent) !important;
    border: 1.5px solid var(--accent) !important;
    border-radius: 6px !important;
    font-family: 'Segoe UI','Helvetica Neue',Arial,sans-serif !important;
    font-weight: 600 !important;
}
[data-testid="baseButton-secondary"]:hover {
    background-color: var(--accent) !important;
    color: var(--white) !important;
}

/* ── Radio ───────────────────────────────────────────────────────── */
[data-testid="stRadio"] label { color: var(--ink) !important; font-size: 1rem !important; }

/* ── Expander ────────────────────────────────────────────────────── */
[data-testid="stExpander"] {
    background-color: var(--panel) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    margin-bottom: 0.4rem !important;
}
[data-testid="stExpander"] summary {
    color: var(--ink) !important;
    font-weight: 600 !important;
}

/* ── Dataframe ───────────────────────────────────────────────────── */
[data-testid="stDataFrame"] {
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    overflow: hidden;
}

/* ── Divider ─────────────────────────────────────────────────────── */
hr { border-color: var(--border) !important; opacity: 0.6; }

/* ── Alerts ──────────────────────────────────────────────────────── */
[data-testid="stAlert"] {
    border-radius: 6px !important;
    background-color: var(--panel) !important;
    color: var(--ink) !important;
}
[data-testid="stAlert"] p,
[data-testid="stAlert"] div { color: var(--ink) !important; }

/* ── Info / warning / success alerts — readable on cappuccino bg ── */
[data-testid="stNotification"] { color: var(--ink) !important; }

/* ── Dataframe — force readable text ────────────────────────────── */
[data-testid="stDataFrame"] th,
[data-testid="stDataFrame"] td { color: #EAF2FA !important; }

/* ── Progress bar ────────────────────────────────────────────────── */
[data-testid="stProgress"] > div > div {
    background-color: var(--accent) !important;
}

/* ── Spinner text ────────────────────────────────────────────────── */
[data-testid="stSpinner"] p { color: var(--ink) !important; }

/* ── Download buttons ────────────────────────────────────────────── */
[data-testid="stDownloadButton"] button {
    background-color: var(--accent) !important;
    color: var(--white) !important;
    border: none !important;
    border-radius: 6px !important;
    font-family: 'Segoe UI','Helvetica Neue',Arial,sans-serif !important;
    width: 100%;
}
[data-testid="stDownloadButton"] button:hover {
    background-color: var(--accent2) !important;
}

/* ── Selectbox / multiselect in main area ────────────────────────── */
[data-baseweb="select"] > div {
    background-color: var(--panel) !important;
    border-color: var(--border) !important;
    color: var(--ink) !important;
}
[data-baseweb="menu"] { background-color: var(--panel) !important; }
[data-baseweb="option"] { color: var(--ink) !important; }
[data-baseweb="option"]:hover { background-color: var(--border) !important; }

/* ── Tabs (if used) ──────────────────────────────────────────────── */
[data-baseweb="tab"] { color: var(--ink) !important; }
[aria-selected="true"][data-baseweb="tab"] {
    color: var(--accent) !important;
    border-bottom-color: var(--accent) !important;
}

/* ── Loading splash ──────────────────────────────────────────────── */
#loading-splash {
    position: fixed; inset: 0;
    background: #14314F;
    display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    z-index: 9999;
    transition: opacity 0.6s ease;
}
#loading-splash h1 {
    color: #FFFFFF !important;
    font-family: 'Segoe UI','Helvetica Neue',Arial,sans-serif;
    font-weight: 400;
    font-size: 2rem;
    letter-spacing: 0.05em;
    margin-bottom: 0.5rem;
}
#loading-splash p {
    color: rgba(253,246,237,0.6) !important;
    font-family: 'Segoe UI','Helvetica Neue',Arial,sans-serif;
    font-size: 0.9rem;
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- helpers: load
def l2_normalize(v):
    v = np.asarray(v, dtype="float32")
    n = np.linalg.norm(v)
    return v / n if n > 0 else v

# ---------------------------------------------------------------- strict filters (V3)
# Everything the user filters on (country, NACE, technologies) goes through these helpers.
# Rule: a company that does not satisfy the filters is NEVER returned (Qdrant filter + python guard).
from functools import lru_cache

def _is_missing(x):
    if x is None:
        return True
    try:
        if pd.isna(x):
            return True
    except (TypeError, ValueError):
        pass
    return str(x).strip().lower() in ("", "nan", "none", "<na>")

def norm_country(x):
    return "" if _is_missing(x) else str(x).strip().upper()

def norm_section(x):
    return "" if _is_missing(x) else str(x).strip().upper()

def norm_division(x):
    """NACE division -> 2-char zero-padded string: 10.0 / '10.81' -> '10', 1.0 -> '01', NaN -> ''."""
    if _is_missing(x):
        return ""
    m = re.match(r"^(\d{1,2})(?:\D|$)", str(x).strip())
    return m.group(1).zfill(2) if m else ""

def fmt_nace_code(x):
    """Display-only: 10.8 -> '10.80', 1.11 -> '01.11', 35.0 -> '35'."""
    if _is_missing(x):
        return ""
    m = re.match(r"^(\d{1,2})(?:\.(\d+))?", str(x).strip())
    if not m:
        return str(x).strip()
    head, tail = m.group(1).zfill(2), (m.group(2) or "")
    return head + ("." + tail.ljust(2, "0") if tail.strip("0") else "")

def normalize_payload(df):
    """Clean types once, at load: country/section upper-case strings, division as '01'..'99' strings.
    (In the old payload nace_division was a float like 10.0, which does not match string filters.)"""
    df = df.copy()
    df["country"]            = df["country"].map(norm_country)
    df["nace_division"]      = df["nace_division"].map(norm_division)
    df["nace_section"]       = df["nace_section"].map(norm_section)
    df["nace_section_label"] = df["nace_section_label"].map(lambda x: "" if _is_missing(x) else str(x).strip())
    df["nace_code"]          = df["nace_code"].map(fmt_nace_code)
    for c in ["company_name", "domain", "city", "f_activity", "f_industries",
              "f_target", "f_business_model", "f_stack"]:
        if c in df.columns:
            df[c] = df[c].map(lambda x: "" if _is_missing(x) else str(x))
    return df

def make_filters(countries=None, sections=None, divisions=None):
    def clean(xs, f):
        return sorted({f(x) for x in (xs or []) if f(x)}) or None
    return {"countries": clean(countries, norm_country),
            "sections":  clean(sections,  norm_section),
            "divisions": clean(divisions, norm_division)}

def passes_filters(p, flt):
    """Hard guard: True only if the payload satisfies EVERY active filter."""
    if flt.get("countries") and norm_country(p.get("country"))       not in flt["countries"]: return False
    if flt.get("sections")  and norm_section(p.get("nace_section"))  not in flt["sections"]:  return False
    if flt.get("divisions") and norm_division(p.get("nace_division")) not in flt["divisions"]: return False
    return True

def qdrant_filter(flt):
    conds = []
    if flt.get("countries"): conds.append(FieldCondition(key="country",       match=MatchAny(any=flt["countries"])))
    if flt.get("sections"):  conds.append(FieldCondition(key="nace_section",  match=MatchAny(any=flt["sections"])))
    if flt.get("divisions"): conds.append(FieldCondition(key="nace_division", match=MatchAny(any=flt["divisions"])))
    return Filter(must=conds) if conds else None

# technologies: whole-word match (so 'java' does not match 'javascript', 'sql' not 'mysql') + aliases
TECH_ALIASES = {
    "aws": ["aws", "amazon web services"], "amazon web services": ["aws", "amazon web services"],
    "gcp": ["gcp", "google cloud"], "google cloud": ["gcp", "google cloud"],
    "azure": ["azure"], "excel": ["excel"],
    "power bi": ["power bi", "powerbi"], "powerbi": ["power bi", "powerbi"],
    "node.js": ["node.js", "nodejs", "node js"],
}

@lru_cache(maxsize=512)
def _tech_pattern(tok):
    return re.compile(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])")

def tech_matches(text, tok):
    low  = (text or "").lower()
    tok  = tok.lower().strip()
    return any(_tech_pattern(a).search(low) for a in TECH_ALIASES.get(tok, [tok]))

def tech_ok(text, req, mode="all"):
    if not req:
        return True
    hits = [tech_matches(text, t) for t in req]
    return all(hits) if mode == "all" else any(hits)

def eligible_mask(df, flt, stack_req=None, stack_mode="all"):
    """Boolean mask of the companies that satisfy the filters (used for the live counter)."""
    m = pd.Series(True, index=df.index)
    if flt.get("countries"): m &= df["country"].isin(flt["countries"])
    if flt.get("sections"):  m &= df["nace_section"].isin(flt["sections"])
    if flt.get("divisions"): m &= df["nace_division"].isin(flt["divisions"])
    if stack_req:            m &= df["f_stack"].map(lambda t: tech_ok(t, stack_req, stack_mode))
    return m

def describe_filters(flt, stack_req=None, stack_mode="all", section_labels=None):
    out = []
    if flt.get("countries"): out.append("country: " + ", ".join(flt["countries"]))
    if flt.get("sections"):
        sl = section_labels or {}
        out.append("NACE section: " + ", ".join(f"{s} ({sl[s]})" if sl.get(s) else s for s in flt["sections"]))
    if flt.get("divisions"): out.append("NACE division: " + ", ".join(flt["divisions"]))
    if stack_req:
        out.append("stack: " + (" + " if stack_mode == "all" else " | ").join(stack_req))
    return out


@st.cache_data(show_spinner=False)
def load_config():
    if CONFIG_PATH.exists():
        return {**DEFAULT_CFG, **json.loads(CONFIG_PATH.read_text(encoding="utf-8"))}
    return DEFAULT_CFG

@st.cache_data(show_spinner=False)
def load_payload():
    return normalize_payload(pd.read_parquet(PAYLOAD_PATH))

@st.cache_data(show_spinner=False)
def load_embeddings(fields):
    data = np.load(EMB_PATH)
    return {c: data[c] for c in fields}

def check_integrity():
    """If embeddings.sig is present, verify it matches the MD5 of embeddings.npz.
    Returns (ok, message). Absent signature -> skipped (ok=True)."""
    if not SIG_PATH.exists():
        return True, "no signature file (skipped)"
    import hashlib
    expected = SIG_PATH.read_text().strip().split()[0].lower()
    actual   = hashlib.md5(EMB_PATH.read_bytes()).hexdigest()
    if actual == expected:
        return True, f"OK ({actual[:8]}…)"
    return False, (f"embeddings.npz does not match embeddings.sig "
                   f"(expected {expected[:8]}…, got {actual[:8]}…)")

def is_api_model(cfg):
    return cfg.get("backend") == "openrouter" or cfg.get("model_id") in API_EMBED_MODELS

@st.cache_data(show_spinner=False)
def load_division_labels():
    """Map NACE division code ('01'..'99') -> human description, for the sub-sector filter.
    Loaded from the data sidecar; empty dict if missing (filter then falls back to the bare code)."""
    p = ART / "nace_divisions.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


# ---------------------------------------------------------------- archer loading animation
@st.cache_data(show_spinner=False)
def _img_uri(path_str):
    """Base64 data URI of a PNG, for inline HTML/CSS animations (empty string if missing)."""
    p = Path(path_str)
    if p.exists():
        return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()
    return ""

def sidebar_section(title, icon_name):
    """Sidebar section heading carrying a mascot icon (plain h2 if the icon is missing)."""
    uri = _img_uri(str(BRAND / icon_name))
    if uri:
        st.markdown(f"<div class='sg-sec'><img class='sg-sec-ico' src='{uri}' alt=''/>"
                    f"<span class='sg-sec-txt'>{title}</span></div>", unsafe_allow_html=True)
    else:
        st.markdown(f"## {title}")


def archer_loader_html(phase="run", caption=""):
    """Frame-based HTML/CSS loader with the business archer.
    phase='run'   -> archer stands on the LEFT aiming at the target on the RIGHT (gentle idle).
    phase='shoot' -> when results are ready, fires the arrow left->right into the bullseye, then fades."""
    aim_uri = _img_uri(str(BRAND / "archer-aim.png"))          # drawing-the-bow pose (275x333)
    if not aim_uri:
        return f"<div style='color:var(--ink2);padding:12px'>{caption or 'Loading…'}</div>"
    shoot = phase == "shoot"
    cap = caption or ("Bullseye — locking your matches." if shoot else "Taking aim at your best-fit companies…")
    root_anim = "animation: sg-fade 1.6s ease-in forwards;" if shoot else ""
    aim_anim  = "sg-recoil .5s ease-out .2s both" if shoot else "sg-idle 2.4s ease-in-out infinite"
    target_cls = "sg-target sg-target-hit" if shoot else "sg-target sg-target-idle"
    arrow = ('<svg class="sg-arrow" width="70" height="16" viewBox="0 0 70 16">'
             '<line x1="2" y1="8" x2="56" y2="8" stroke="#F08838" stroke-width="4" stroke-linecap="round"/>'
             '<polygon points="54,1 68,8 54,15" fill="#F08838"/></svg>') if shoot else ""
    html = f"""
    <div class="sg-loader" style="{root_anim}">
      <div class="sg-track">
        <div class="sg-ground"></div>
        <img class="sg-aim" style="animation:{aim_anim};" src="{aim_uri}" alt="archer aiming"/>
        {arrow}
        <div class="sg-pole"></div>
        <div class="{target_cls}"></div>
      </div>
      <div class="sg-cap">{cap}</div>
    </div>
    <style>
    .sg-loader {{ padding: 4px 0 2px; }}
    .sg-track {{ position:relative; height:172px; width:100%; max-width:560px; margin:0 auto;
                 overflow:hidden; background:#152F4A; border-radius:14px; }}
    .sg-ground {{ position:absolute; left:5%; right:5%; bottom:20px; height:3px; border-radius:3px;
                  background:linear-gradient(90deg,transparent,var(--accent3,#50B0E0),transparent); opacity:.4; }}
    .sg-aim {{ position:absolute; bottom:14px; left:4%; height:150px; width:auto; transform-origin:30% 80%;
               z-index:2; filter:drop-shadow(0 7px 5px rgba(0,0,0,.35)); }}
    /* bow/arrow sit at 110px from the ground (measured on the sprite) -> everything lines up there */
    .sg-target {{ position:absolute; right:7%; bottom:80px; width:60px; height:60px; border-radius:50%;
                  z-index:2;
                  background: radial-gradient(circle,
                     #e23b3b 0 17%, #fff 17% 33%, #e23b3b 33% 50%,
                     #fff 50% 66%, #e23b3b 66% 83%, #fff 83% 100%);
                  box-shadow: 0 4px 6px rgba(0,0,0,.4); }}
    .sg-pole   {{ position:absolute; right:calc(7% + 26px); bottom:20px; width:8px; height:62px;
                  z-index:1; background:#2A4668; border-radius:3px; }}
    /* z-index:3 -> the arrow flies IN FRONT of the target, so the tip is visibly stuck in the centre */
    .sg-arrow  {{ position:absolute; bottom:102px; left:23%; z-index:3;
                  filter:drop-shadow(0 2px 3px rgba(0,0,0,.45));
                  animation: sg-arrow .5s cubic-bezier(.3,0,.7,.5) .25s both; }}
    .sg-cap    {{ text-align:center; color:var(--ink2,#AFC6DD); font-size:.92rem; margin-top:4px; }}
    @keyframes sg-idle   {{ 0%,100% {{ transform:scale(1); }} 50% {{ transform:scale(1.015); }} }}
    @keyframes sg-recoil {{ 0% {{ transform:translateX(0); }} 30% {{ transform:translateX(-7px); }}
                            100% {{ transform:translateX(0); }} }}
    @keyframes sg-arrow  {{ 0% {{ left:23%; opacity:0; }} 12% {{ opacity:1; }} 100% {{ left:76%; opacity:1; }} }}
    @keyframes sg-tidle  {{ 0%,100% {{ transform:scale(1); opacity:.9; }} 50% {{ transform:scale(1.06); opacity:1; }} }}
    .sg-target-idle {{ animation: sg-tidle 1.5s ease-in-out infinite; }}
    @keyframes sg-hit    {{ 0% {{ transform:scale(1); }} 30% {{ transform:scale(1.45); }}
                            100% {{ transform:scale(1.14); }} }}
    .sg-target-hit {{ animation: sg-hit .55s ease-out .6s both; }}
    @keyframes sg-fade   {{ 0%,72% {{ opacity:1; }} 100% {{ opacity:0; }} }}
    </style>
    """
    # strip per-line indentation so Markdown never treats a line as an (indented) code block
    return "\n".join(line.strip() for line in html.splitlines() if line.strip())


class OpenRouterEmbedder:
    """Drop-in replacement for SentenceTransformer, limited to the .encode() signature the app
    uses: .encode(list_of_texts, normalize_embeddings=True) -> np.ndarray (n, dim).
    Embeds through the OpenRouter embeddings API (OpenAI-compatible)."""
    def __init__(self, model_id):
        from openai import OpenAI
        self.model_id = model_id
        self.client = OpenAI(base_url=OPENROUTER_BASE, api_key=OPENROUTER_KEY)

    def encode(self, texts, normalize_embeddings=True, **_):
        if isinstance(texts, str):
            texts = [texts]
        resp = self.client.embeddings.create(model=self.model_id, input=list(texts))
        vecs = np.asarray([d.embedding for d in resp.data], dtype="float32")
        if normalize_embeddings:
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            vecs = vecs / np.clip(norms, 1e-12, None)
        return vecs

@st.cache_resource(show_spinner=True)
def load_model(model_id, backend="local"):
    # heavy import (torch + transformers, can take a minute on Windows): done HERE, i.e. AFTER the
    # loading screen has been shown, so the browser never sits on a blank page while it runs
    if backend == "openrouter":
        return OpenRouterEmbedder(model_id)
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_id)

def _populate_qdrant(qclient, _emb, fields, dim):
    """Create the collection (exact search, no HNSW graph) and upsert every company."""
    # With ~3k companies an approximate HNSW index is pure overhead: building the graph over 5
    # named vectors at 4096 dim takes minutes. m=0 disables the graph -> exact (brute-force) search,
    # which is both FASTER to build (~seconds) and more accurate. HNSW only pays off at ~1M+ vectors.
    qclient.create_collection(
        collection_name="companies",
        vectors_config={c: VectorParams(size=dim, distance=Distance.COSINE,
                                         hnsw_config=HnswConfigDiff(m=0)) for c in fields},
    )
    pay = load_payload()          # already normalised (string country / NACE)
    n = len(next(iter(_emb.values())))
    points = []
    for i in range(n):
        row = pay.iloc[i]
        points.append(PointStruct(
            id=int(i),
            vector={c: _emb[c][i].tolist() for c in fields},
            payload={
                "company_name":      row["company_name"],
                "domain":            row["domain"],
                "country":           row["country"],
                "city":              row.get("city", ""),
                "employees":         int(row["employees"]) if pd.notna(row["employees"]) else None,
                "nace_code":         row["nace_code"],
                "nace_division":     row["nace_division"],
                "nace_section":      row["nace_section"],
                "nace_section_label":row["nace_section_label"],
                "txt_activity":      row["f_activity"],
                "txt_industries":    row["f_industries"],
                "txt_target":        row["f_target"],
                "txt_business_model":row["f_business_model"],
                "txt_stack":         row["f_stack"],
            },
        ))
    qclient.upsert("companies", points=points, wait=True)


@st.cache_resource(show_spinner=True)
def build_qdrant(_emb, fields, dim, version="filters-v4-exact"):
    """Persist the index on disk and reuse it across restarts. The build (~15-20s) runs only when
    the embeddings change: the on-disk index is tagged with a build key derived from embeddings.sig,
    so a new dataset/model triggers an automatic rebuild. Falls back to in-memory if the path is
    locked (e.g. a second app instance) or unwritable, so the app always starts."""
    import shutil
    n = len(next(iter(_emb.values())))
    key_src   = SIG_PATH.read_text().strip() if SIG_PATH.exists() else str(EMB_PATH.stat().st_mtime_ns)
    build_key = f"{version}|dim={dim}|n={n}|{key_src}"
    marker    = DB_PATH / ".build_key"

    # 1) reuse an index already built on disk (fast path: no upsert, loads in ~1s)
    if marker.exists() and marker.read_text().strip() == build_key:
        try:
            qclient = QdrantClient(path=str(DB_PATH))
            if qclient.count("companies").count == n:
                return qclient
            qclient.close()
        except Exception:
            pass  # stale/corrupt -> rebuild below

    # 2) (re)build on disk
    if DB_PATH.exists():
        shutil.rmtree(DB_PATH, ignore_errors=True)
    try:
        qclient = QdrantClient(path=str(DB_PATH))
        _populate_qdrant(qclient, _emb, fields, dim)
        marker.write_text(build_key)   # tag the index so later launches can reuse it
        return qclient
    except Exception:
        # last resort: path locked/unwritable -> build in memory (slower startup, but app runs)
        qclient = QdrantClient(":memory:")
        _populate_qdrant(qclient, _emb, fields, dim)
        return qclient


# ---------------------------------------------------------------- helpers: search
def embed_query(model, cfg, text):
    v = model.encode([cfg["query_prefix"] + text], normalize_embeddings=True)[0]
    return np.asarray(v, dtype="float32")

# common multi-part public suffixes, so "allianz.co.uk" -> brand "allianz" (not "co")
_SECOND_LEVEL_SUFFIX = {
    "co.uk", "com.au", "co.jp", "co.nz", "com.br", "co.za", "com.tr", "co.in", "com.mx",
    "com.sg", "co.kr", "com.cn", "com.hk", "com.tw", "co.il", "com.ua", "com.pl", "com.gr",
}

def brand_key(domain):
    """Registrable brand label of a domain, lower-case: the label just before the public suffix.
    allianz.com / allianz.ch / www.allianz.co.uk / group.allianz.com  ->  'allianz'.
    Used to drop a group's national subsidiaries (same brand, different TLD) from the results."""
    d = str(domain or "").lower().strip()
    d = re.sub(r"^https?://", "", d).split("/")[0].strip()
    d = re.sub(r"^www\.", "", d)
    if not d or "." not in d:
        return ""
    labels = d.split(".")
    if len(labels) >= 3 and ".".join(labels[-2:]) in _SECOND_LEVEL_SUFFIX:
        core = labels[:-2]
    else:
        core = labels[:-1]
    return core[-1] if core else ""


def search_candidates(qclient, query_vecs, fields, flt=None, stack_required=None,
                      stack_mode="all", exclude_ids=None, pool=None, exclude_brands=None):
    """One Qdrant query per aspect. Filters are applied TWICE: inside Qdrant (fast) and again in
    python on every hit (hard guard) -> a company outside the filters can never be returned.
    pool defaults to ALL companies, so the fused score never silently uses 0 for a missing aspect.
    exclude_brands: domain brand roots to drop (a seed's own national subsidiaries)."""
    flt  = flt or make_filters()
    qf   = qdrant_filter(flt)
    pool = pool or POOL
    exclude_ids    = set(exclude_ids or [])
    exclude_brands = set(b for b in (exclude_brands or set()) if b)
    scores   = {c: {} for c in fields}
    payloads = {}
    for c in fields:
        res = qclient.query_points("companies", query=query_vecs[c].tolist(), using=c,
                                   query_filter=qf, limit=pool, with_payload=True)
        for h in res.points:
            if h.id in exclude_ids:
                continue
            if exclude_brands and brand_key(h.payload.get("domain", "")) in exclude_brands:
                continue
            if not passes_filters(h.payload, flt):
                continue
            if stack_required and not tech_ok(h.payload.get("txt_stack", ""), stack_required, stack_mode):
                continue
            scores[c][h.id] = float(h.score)
            payloads[h.id]  = h.payload
    return scores, payloads

def fuse(scores, payloads, weights, fields, k):
    tot = sum(w for w in weights.values() if w > 0) or 1.0
    out = []
    for i, pay in payloads.items():
        total = sum((weights.get(c, 0.0) / tot) * scores[c].get(i, 0.0) for c in fields)
        bd    = {c: scores[c].get(i, 0.0) for c in fields}
        out.append({"id": i, "payload": pay, "total": total, "breakdown": bd})
    out.sort(key=lambda x: x["total"], reverse=True)
    return out[:k]


# ---------------------------------------------------------------- helpers: reason
REASON_FIELDS = {
    "activity":       "what it does",
    "industries":     "industries served",
    "target":         "type of customers",
    "business_model": "business model",
    "stack":          "technologies used",
}

def aspect_baseline(ranked, fields):
    if not ranked:
        return {c: 0.0 for c in fields}
    return {c: float(np.mean([r["breakdown"].get(c, 0.0) for r in ranked])) for c in fields}

def reason_template(cand, weights, fields, base, constraints=None):
    tot = sum(w for w in weights.values() if w > 0) or 1.0
    rel = [(c, (weights.get(c, 0.0) / tot) * (cand["breakdown"].get(c, 0.0) - base.get(c, 0.0)))
           for c in fields if weights.get(c, 0.0) > 0]
    stand_out = [c for c, d in sorted(rel, key=lambda x: -x[1]) if d > 0][:2]
    if stand_out:
        s = "Above average on: " + " and ".join(REASON_FIELDS[c] for c in stand_out) + "."
    else:
        c = max(fields, key=lambda c: weights.get(c, 0.0) * cand["breakdown"].get(c, 0.0))
        s = "Closest match on: " + REASON_FIELDS[c] + "."
    if constraints:
        s += " Matches filters: " + ", ".join(constraints) + "."
    return s

def llm_call(system, user, temperature=0.6):
    try:
        from openai import OpenAI
        api_key = os.getenv("OPENROUTER_API_KEY", "")
        if not api_key:
            st.warning("OPENROUTER_API_KEY not set — falling back to template reason.")
            return None
        oc = OpenAI(base_url=OPENROUTER_BASE, api_key=api_key)
        r  = oc.chat.completions.create(
            model=LLM_MODEL, temperature=temperature,
            messages=[{"role": "system", "content": system},
                      {"role": "user",   "content": user}])
        return r.choices[0].message.content
    except Exception as e:
        st.warning(f"LLM unavailable — using template reason: {e}")
        return None

def fields_from_payload(p):
    return {c: (p.get("txt_" + c, "") or "") for c in DEFAULT_CFG["fields"]}

def company_profile(name, f):
    return (f"{name}\n"
            f"  {FIELD_LABELS_EN['activity']}: {f['activity'][:300]}\n"
            f"  {FIELD_LABELS_EN['industries']}: {f['industries'][:150]}\n"
            f"  {FIELD_LABELS_EN['target']}: {f['target'][:150]}\n"
            f"  {FIELD_LABELS_EN['business_model']}: {f['business_model'][:150]}\n"
            f"  {FIELD_LABELS_EN['stack']}: {f['stack'][:200]}")

def generate_reasons(ranked, weights, fields, reference, base, constraints=None):
    if not ranked:
        return ranked
    blocks = [f"[{n}] " + company_profile(
                  r["payload"]["company_name"],
                  fields_from_payload(r["payload"]))
              for n, r in enumerate(ranked, 1)]
    system = (
        "You are a B2B analyst. You get the profile of a reference company and several candidate "
        "companies. For EACH candidate, write ONE sentence in English explaining — looking at the "
        "OVERALL picture of both companies — why they are similar. Rules: use ONLY the information "
        "in the profiles (no outside knowledge, no invention); vary the sentence structure; "
        "do not reduce it to 'same field = similar', capture the overall sense. "
        'Reply ONLY with a JSON object like {"1":"...","2":"..."}.')
    user = "REFERENCE COMPANY:\n" + reference + "\n\nCANDIDATES:\n\n" + "\n\n".join(blocks)
    out  = llm_call(system, user)
    if out:
        try:
            d = json.loads(out[out.index("{"): out.rindex("}") + 1])
            for n, r in enumerate(ranked, 1):
                r["reason"] = d.get(str(n)) or reason_template(r, weights, fields, base, constraints)
            return ranked
        except Exception:
            pass
    for r in ranked:
        r["reason"] = reason_template(r, weights, fields, base, constraints)
    return ranked


def reasons_cached(tag, ranked, weights, fields, reference, base, constraints):
    """generate_reasons() with a session cache: filters/weights now re-run the search at every
    interaction, so identical results must not trigger a new LLM call."""
    key   = (tag, tuple(r["id"] for r in ranked), tuple(sorted(weights.items())), tuple(constraints or ()))
    cache = st.session_state.setdefault("_reason_cache", {})
    if key in cache:
        for r, txt in zip(ranked, cache[key]):
            r["reason"] = txt
        return ranked
    generate_reasons(ranked, weights, fields, reference, base, constraints)
    if len(cache) > 60:
        cache.clear()
    cache[key] = [r.get("reason", "") for r in ranked]
    return ranked




# ---------------------------------------------------------------- lexical retrieval
# Why: the embedding model packs every company into a narrow cone (all cosines ~0.79), so on a
# long request the semantic ranking is close to noise and obvious suppliers never reach the
# re-ranker. A plain TF-IDF keyword index finds them instantly: a company whose text says
# "glass packaging" matches the word "glass". The two pools are merged before re-ranking.
LEX_POOL = 40          # keyword candidates added to the pool

@st.cache_resource(show_spinner=False)
def build_lexical(_texts, version="lex-v1"):
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2,
                          stop_words="english", max_features=60000)
    return vec, vec.fit_transform(_texts)

def lexical_top(vec, mat, query_text, n):
    """Returns [(row index, similarity)] for the n best keyword matches."""
    import numpy as _np
    q = vec.transform([query_text])
    sims = (mat @ q.T).toarray().ravel()
    idx = _np.argsort(-sims)[:n]
    return [(int(i), float(sims[i])) for i in idx if sims[i] > 0]

def payload_of(df_row):
    return {
        "company_name": df_row["company_name"], "domain": df_row["domain"],
        "country": df_row["country"], "city": df_row.get("city", ""),
        "employees": int(df_row["employees"]) if pd.notna(df_row["employees"]) else None,
        "nace_code": df_row["nace_code"], "nace_division": df_row["nace_division"],
        "nace_section": df_row["nace_section"], "nace_section_label": df_row["nace_section_label"],
        "txt_activity": df_row["f_activity"], "txt_industries": df_row["f_industries"],
        "txt_target": df_row["f_target"], "txt_business_model": df_row["f_business_model"],
        "txt_stack": df_row["f_stack"]}

def add_lexical(scores, payloads, query_vecs, emb, payload_df, fields, hits,
                flt, stack_required=None, stack_mode="all"):
    """Adds keyword hits to the candidate pool, with the SAME hard filters as the vector search.
    Their per-aspect cosines are computed directly, so the fused score stays comparable."""
    added = 0
    for i, _ in hits:
        if i in payloads:
            continue
        p = payload_of(payload_df.iloc[i])
        if not passes_filters(p, flt):
            continue
        if stack_required and not tech_ok(p.get("txt_stack", ""), stack_required, stack_mode):
            continue
        payloads[i] = p
        for c in fields:
            scores[c][i] = float(np.dot(emb[c][i], query_vecs[c]))
        added += 1
    return added

# ---------------------------------------------------------------- smart search (LLM)
# Two LLM steps turn a NEED into a RANKING:
#   1. extract_intent(): rewrites "help me launch my cosmetic product" into the PROFILE of the
#      company to look for ("manufacturer of glass bottles, jars ... supplying beauty brands"),
#      which is what actually gets embedded. Plus role, industries, countries, what to avoid.
#   2. rerank_llm(): scores each candidate 0-100 on fit to that need, so retailers stop
#      outranking suppliers even when their texts look similar.
# Both degrade gracefully: no API key or bad JSON -> the app behaves exactly as before.
RERANK_POOL  = 60     # how many vector candidates the LLM re-reads (raise it for more recall,
                      # at the cost of one extra LLM call per 20 candidates)
RERANK_BATCH = 20     # candidates per LLM call

INTENT_SYSTEM = (
    "You convert a business request into a search spec for a company database. "
    "The user says WHAT THEY NEED; you describe THE COMPANY THEY ARE LOOKING FOR. "
    "Reply ONLY with a JSON object with these keys: "
    '"need" (one sentence, in English, restating what the user wants to achieve), '
    '"profile" (2-4 sentences, in English, written like the activity description of the ideal '
    'company: what it makes or does, what it supplies and to whom - never the user\'s own words '
    'like "I want" or "help me"), '
    '"role" (one of: supplier, manufacturer, distributor, retailer, service provider, brand, '
    'investor, any), '
    '"industries" (list of industries the company should serve), '
    '"countries" (list of ISO2 codes, ONLY if the user named a place, else []), '
    '"technologies" (list, ONLY if the user named tools, else []), '
    '"named_companies" (list of the company names the user cited as EXAMPLES of what they are '
    'looking for, e.g. "companies like Heineken" -> ["Heineken"]; [] if none), '
    '"avoid" (short sentence: the kinds of companies that must NOT be returned). '
    "No text outside the JSON."
)

RERANK_SYSTEM = (
    "You are a B2B analyst ranking candidate companies against a stated need. "
    "For EACH candidate return a fit score 0-100 and ONE short sentence in English. "
    "100 = exactly the kind of company the user asked for; 50 = adjacent but not what was asked; "
    "0 = wrong kind of company (for example a retailer or a competing brand when a supplier was "
    "requested). Judge the ROLE first (can it actually provide what the user needs?), then the "
    "industry and product fit. Use ONLY the profiles given: no outside knowledge, no invention. "
    "Use the whole 0-100 range and avoid giving many candidates the same score: keep 90+ for "
    "companies that clearly provide exactly what is needed. "
    'Reply ONLY with a JSON object {"<id>": {"score": <number>, "why": "<sentence>"}, ...} '
    "containing every candidate id you were given."
)

def _json_from(text):
    try:
        return json.loads(text[text.index("{"): text.rindex("}") + 1])
    except Exception:
        return None

def extract_intent(prompt):
    """Need -> search spec. Returns None if the LLM is unavailable or answers badly."""
    out = llm_call(INTENT_SYSTEM, prompt, temperature=0.1)
    d   = _json_from(out) if out else None
    if not isinstance(d, dict) or not str(d.get("profile", "")).strip():
        return None
    def _list(key):
        v = d.get(key) or []
        return [str(x).strip() for x in v if str(x).strip()] if isinstance(v, list) else []
    return {
        "need":         str(d.get("need", "") or prompt).strip(),
        "profile":      str(d["profile"]).strip(),
        "role":         str(d.get("role", "any") or "any").strip(),
        "industries":   _list("industries"),
        "countries":    [c.upper() for c in _list("countries") if len(c) == 2],
        "technologies": _list("technologies"),
        "named_companies": _list("named_companies"),
        "avoid":        str(d.get("avoid", "") or "").strip(),
    }

def _norm_name(x):
    return re.sub(r"[^a-z0-9]", "", str(x).lower())

def named_company_ids(names, payload_df):
    """Rows matching the companies the user cited as examples, so they are not returned to him."""
    out = set()
    for raw in names or []:
        n = _norm_name(raw)
        if len(n) < 4:
            continue
        for i, cname in enumerate(payload_df["company_name"]):
            c = _norm_name(cname)
            if n in c or (len(c) >= 4 and c in n):
                out.add(i)
    return out

def _cand_block(i, p):
    return (f"[{i}] {p.get('company_name','')} ({p.get('country','')}, "
            f"{p.get('nace_section_label','')})\n"
            f"    does: {(p.get('txt_activity','') or '')[:220]}\n"
            f"    industries: {(p.get('txt_industries','') or '')[:120]}\n"
            f"    customers: {(p.get('txt_target','') or '')[:80]}\n"
            f"    model: {(p.get('txt_business_model','') or '')[:60]}")

def rerank_llm(intent, candidates):
    """candidates: list of (id, payload). Returns {id: {"score": float, "why": str}}."""
    spec = (f"NEED: {intent['need']}\n"
            f"IDEAL COMPANY: {intent['profile']}\n"
            f"ROLE WANTED: {intent['role']}\n"
            + (f"MUST NOT BE: {intent['avoid']}\n" if intent.get("avoid") else ""))
    fits = {}
    for start in range(0, len(candidates), RERANK_BATCH):
        chunk = candidates[start:start + RERANK_BATCH]
        user  = spec + "\nCANDIDATES:\n\n" + "\n\n".join(_cand_block(i, p) for i, p in chunk)
        d = _json_from(llm_call(RERANK_SYSTEM, user, temperature=0.2) or "") or {}
        for i, _ in chunk:
            v = d.get(str(i))
            if isinstance(v, dict):
                try:
                    fits[i] = {"score": max(0.0, min(100.0, float(v.get("score")))),
                               "why":   str(v.get("why", "")).strip()}
                except (TypeError, ValueError):
                    pass
    return fits

def rerank_cached(prompt_key, intent, ranked):
    """Scores only the candidates not scored yet for this prompt, so changing the weights
    re-ranks instantly instead of paying for a new LLM call."""
    store = st.session_state.setdefault("_fit_cache", {}).setdefault(prompt_key, {})
    todo  = [(r["id"], r["payload"]) for r in ranked if r["id"] not in store]
    if todo:
        store.update(rerank_llm(intent, todo))
    return store


# ---------------------------------------------------------------- cold-start enrichment
def domain_of(site):
    """Extract bare domain from a URL or domain string."""
    site = re.sub(r"^https?://", "", site.strip().lower()).split("/")[0]
    return site

def fetch_site_text(site, max_chars=4000):
    """Fetch website text via Firecrawl. Returns empty string on failure."""
    try:
        from firecrawl import FirecrawlApp
        api_key = os.getenv("FIRECRAWL_API_KEY", "")
        if not api_key:
            return ""
        app = FirecrawlApp(api_key=api_key)
        result = app.scrape_url(f"https://{domain_of(site)}", params={"formats": ["markdown"]})
        return (result.get("markdown") or "")[:max_chars]
    except Exception:
        return ""

def fetch_tech_stack(domain):
    """Fetch tech stack from Findymail API. Returns comma-separated string."""
    try:
        import requests
        api_key = os.getenv("FINDYMAIL_API_KEY", "")
        if not api_key:
            return ""
        resp = requests.get(
            "https://app.findymail.com/api/technologies",
            params={"domain": domain},
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=10)
        if resp.ok:
            data = resp.json()
            techs = data.get("technologies") or data.get("data", {}).get("technologies", [])
            if isinstance(techs, list):
                return ", ".join(str(t.get("name", t) if isinstance(t, dict) else t) for t in techs)
        return ""
    except Exception:
        return ""

def enrich_company(name, site):
    """Cold-start: build a company profile from name + website.
    Descriptive fields from Firecrawl + LLM; stack from Findymail."""
    site_text = fetch_site_text(site)
    system = (
        "You are a B2B analyst. From the company website text, extract the fields IN ENGLISH, in "
        "the concise style of a company-registry entry. Use ONLY what is in the text; if a field "
        "is missing, use an empty string. Reply ONLY with a JSON with keys: "
        "activity, industries, target, business_model.")
    user = f"COMPANY: {name}\nWEBSITE: {site}\n\nWEBSITE TEXT:\n{site_text}"
    out  = llm_call(system, user, temperature=0.2)
    data = {}
    if out:
        try:
            data = json.loads(out[out.index("{"): out.rindex("}") + 1])
        except Exception:
            pass
    f = {c: data.get(c, "") for c in ["activity", "industries", "target", "business_model"]}
    f["stack"] = fetch_tech_stack(domain_of(site))
    return f

def embed_enriched(enriched_fields, model, cfg, fields):
    """Embed an enriched company profile into named vectors (same recipe as the DB)."""
    FIELD_TO_TEXT = {
        "activity":       enriched_fields.get("activity", ""),
        "industries":     enriched_fields.get("industries", ""),
        "target":         enriched_fields.get("target", ""),
        "business_model": (enriched_fields.get("business_model", "") + " " +
                           enriched_fields.get("activity", ""))[:300],
        "stack":          enriched_fields.get("stack", ""),
    }
    vecs = {}
    for c in fields:
        text = cfg["passage_prefix"] + FIELD_TO_TEXT.get(c, "")
        v    = model.encode([text], normalize_embeddings=True)[0]
        vecs[c] = np.asarray(v, dtype="float32")
    return vecs


# ---------------------------------------------------------------- prompt parser
ISO = {"IT","DE","FR","GB","ES","NL","CH","BE","AT","SE","NO","DK","FI","IE","PT","PL","RO","HU","IS"}

# Demonyms / adjectives → ISO code (Italian/francesi/tedesco/etc.)
DEMONYM_MAP: dict[str, str] = {
    # Italian demonyms (all variants people might type)
    "italian": "IT", "italiane": "IT", "italiani": "IT", "italiana": "IT", "italiano": "IT",
    "italy": "IT",
    # German
    "german": "DE", "tedesche": "DE", "tedeschi": "DE", "tedesca": "DE", "tedesco": "DE",
    "germany": "DE", "deutsch": "DE", "deutsche": "DE",
    # French
    "french": "FR", "francese": "FR", "francesi": "FR", "france": "FR", "français": "FR",
    # Spanish
    "spanish": "ES", "spagnola": "ES", "spagnole": "ES", "spagnoli": "ES", "spagnolo": "ES",
    "spain": "ES", "españa": "ES",
    # UK / British
    "british": "GB", "inglese": "GB", "inglesi": "GB", "uk": "GB",
    "united kingdom": "GB", "england": "GB",
    # Netherlands
    "dutch": "NL", "olandese": "NL", "olandesi": "NL", "netherlands": "NL",
    # Swiss
    "swiss": "CH", "svizzera": "CH", "svizzere": "CH", "svizzeri": "CH", "switzerland": "CH",
    # Belgian
    "belgian": "BE", "belga": "BE", "belgi": "BE", "belgium": "BE",
    # Austrian
    "austrian": "AT", "austriaca": "AT", "austriache": "AT", "austriaci": "AT", "austria": "AT",
    # Swedish
    "swedish": "SE", "svedese": "SE", "svedesi": "SE", "sweden": "SE",
    # Norwegian
    "norwegian": "NO", "norvegese": "NO", "norvegesi": "NO", "norway": "NO",
    # Danish
    "danish": "DK", "danese": "DK", "danesi": "DK", "denmark": "DK",
    # Finnish
    "finnish": "FI", "finlandese": "FI", "finlandesi": "FI", "finland": "FI",
    # Irish
    "irish": "IE", "irlandese": "IE", "irlandesi": "IE", "ireland": "IE",
    # Portuguese
    "portuguese": "PT", "portoghese": "PT", "portoghesi": "PT", "portugal": "PT",
    # Polish
    "polish": "PL", "polacca": "PL", "polacche": "PL", "polacchi": "PL", "poland": "PL",
    # Romanian
    "romanian": "RO", "romena": "RO", "romene": "RO", "romeni": "RO", "romania": "RO",
    # Hungarian
    "hungarian": "HU", "ungherese": "HU", "ungheresi": "HU", "hungary": "HU",
}

DEMONYM_MAP.update({
    "italia": "IT", "germania": "DE", "francia": "FR", "spagna": "ES", "regno unito": "GB",
    "gran bretagna": "GB", "paesi bassi": "NL", "olanda": "NL", "belgio": "BE", "irlanda": "IE",
    "polonia": "PL", "portogallo": "PT", "ungheria": "HU", "norvegia": "NO", "danimarca": "DK",
    "finlandia": "FI", "svezia": "SE",
})

TECH_VOCAB = ["aws", "amazon web services", "azure", "google cloud", "gcp", "pyspark", "spark", "python",
              "sap", "oracle", "excel", "salesforce", "hubspot", "snowflake", "databricks", "kubernetes",
              "docker", "tableau", "power bi", "sql", "java", "javascript", "react", "node.js",
              "tensorflow", "pytorch", "servicenow", "workday", "jira", "sharepoint", "terraform"]

# ISO codes that are also everyday words (it, se, no, at, be, is, de, es, ie, fi, pl as in PL/SQL):
# accepted from the prompt ONLY if written in capitals right after "country/paese/..." (e.g. "country IT, DE").
AMBIGUOUS_ISO = {"IT", "SE", "NO", "AT", "BE", "IS", "DE", "ES", "IE", "FI", "PL"}
_COUNTRY_CUE  = r"(?:country|countries|paese|paesi|nazione|nazioni)"

def parse_prompt(text):
    """Extract implicit filters from the free-text prompt. Returns the evidence too, so the UI can
    show exactly what was detected (and the sidebar filters can override it)."""
    low, found, evidence = f" {text.lower()} ", set(), {}
    # 1a. unambiguous ISO codes: only if written in CAPITALS in the original text
    for iso in sorted(ISO - AMBIGUOUS_ISO):
        if re.search(rf"\b{iso}\b", text):
            found.add(iso); evidence[iso] = iso
    # 1b. ambiguous ISO codes: capitals + country cue ("country: IT, DE")
    for m in re.finditer(rf"(?i:\b{_COUNTRY_CUE}\b)\s*[:=]?\s*((?:[A-Z]{{2}}\b[\s,/&]*(?:\b(?:and|e)\b[\s,/&]*)?)+)", text):
        for iso in re.findall(r"\b[A-Z]{2}\b", m.group(1)):
            if iso in ISO:
                found.add(iso); evidence[iso] = iso
    # 2. demonyms / country names (word-boundary match on the lower-cased text)
    for word, iso in DEMONYM_MAP.items():
        if re.search(rf"\b{re.escape(word)}\b", low):
            found.add(iso); evidence.setdefault(iso, word)
    stack = [t for t in TECH_VOCAB if re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", low)]
    mode  = "any" if len(stack) > 1 and re.search(r"\b(or|oppure|either)\b", low) else "all"
    return {"countries": sorted(found), "stack": stack, "stack_mode": mode, "evidence": evidence}


# ================================================================ UI
cfg    = load_config()
FIELDS = cfg["fields"]
UI_LABELS = {k: v for k, v in DEFAULT_CFG["field_labels_ui"].items()}  # always English

if not (EMB_PATH.exists() and PAYLOAD_PATH.exists()):
    st.error("No data found. Run `python make_demo_data.py` to create a demo with fictional "
             "companies, or generate embeddings.npz, payload.parquet and config.json with the "
             "notebooks and copy them into this folder.")
    st.stop()

# ---- integrity check: embeddings.npz must match embeddings.sig (if present) ----
_sig_ok, _sig_msg = check_integrity()
if not _sig_ok:
    st.error(f"Integrity check failed: {_sig_msg}\n\n"
             "The embeddings file looks corrupted or out of sync. "
             "Re-download embeddings.npz (and its embeddings.sig).")
    st.stop()

# ---- backend: qwen3 (and other big models) are embedded via the OpenRouter API ----
_API = is_api_model(cfg)
EMB_BACKEND = "openrouter" if _API else "local"
if _API and not OPENROUTER_KEY:
    st.error("This build uses the **" + cfg["model_id"] + "** embedding model via OpenRouter, "
             "but no API key was found.\n\n"
             "Set the environment variable `OPENROUTER_API_KEY` before launching, e.g.:\n\n"
             "```bash\nexport OPENROUTER_API_KEY=sk-or-...\n```")
    st.stop()

# ---- loading splash (only on first ever load — model not yet cached) ----
_first_load = "app_ready" not in st.session_state
if _first_load:
    _splash_msg = ("Connecting to the embedding API…" if _API
                   else "Loading the model — the first run downloads about 1 GB and can take a few minutes…")
    st.markdown(f"""
    <div id="loading-splash">
      <h1>◎ Similar Audience</h1>
      <p>{_splash_msg}</p>
    </div>
    <style>
    @keyframes pulse {{
      0%,100% {{ opacity: 0.5; }} 50% {{ opacity: 1; }}
    }}
    #loading-splash p {{ animation: pulse 1.6s ease-in-out infinite; }}
    </style>
    """, unsafe_allow_html=True)

payload_df = load_payload()
emb        = load_embeddings(FIELDS)
model_st   = load_model(cfg["model_id"], EMB_BACKEND)
qclient    = build_qdrant(emb, FIELDS, cfg["dim"], "filters-v4-exact")
POOL       = len(payload_df)          # search over ALL companies (no silent truncation)
LEX_TEXTS  = (payload_df["f_activity"] + " " + payload_df["f_industries"] + " " +
              payload_df["f_target"] + " " + payload_df["f_business_model"]).tolist()
LEX_VEC, LEX_MAT = build_lexical(LEX_TEXTS)
SECTION_LABELS = {s: l for s, l in zip(payload_df["nace_section"], payload_df["nace_section_label"]) if s}

if _first_load:
    st.session_state["app_ready"] = True
    st.rerun()   # immediately re-render without splash once everything is cached

dom2idx  = {str(d).lower().strip(): i for i, d in enumerate(payload_df["domain"])}
name2idx = {re.sub(r"[^a-z0-9]", "", str(n).lower()): i
            for i, n in enumerate(payload_df["company_name"])}

# ---- Sidebar: weights + filters ------------------------------------
with st.sidebar:
    sidebar_section("Similarity weights", "icon-weights.png")
    st.caption("How much should each dimension influence the results?")
    choices = {}
    default_lv = {
        "activity": "Very important", "industries": "Somewhat",
        "target": "A little", "business_model": "A little", "stack": "A little",
    }
    for c in FIELDS:
        choices[c] = st.select_slider(
            UI_LABELS[c], options=LEVELS_ORDER,
            value=default_lv.get(c, "Somewhat"), key=f"w_{c}")

    sidebar_section("Filters", "icon-filters.png")
    st.caption("Hard filters: companies outside them are never shown.")
    # the live count is the most useful feedback here, so it sits at the TOP of the section:
    # the slot is reserved now and filled once the widgets below are read.
    _count_slot = st.empty()

    f_country = st.multiselect(
        "Country",
        sorted([c for c in payload_df["country"].unique().tolist() if c]),
        key="f_country", placeholder="All countries")
    _sec = (payload_df.loc[payload_df["nace_section"] != "", ["nace_section", "nace_section_label"]]
            .drop_duplicates().sort_values("nace_section"))
    SECTION_OPTIONS = {f"{r.nace_section} · {r.nace_section_label}": r.nace_section
                       for r in _sec.itertuples()}
    f_section_labels = st.multiselect("Sector (NACE section)", list(SECTION_OPTIONS),
                                      key="f_sections", placeholder="All sectors")
    f_sections = [SECTION_OPTIONS[l] for l in f_section_labels]
    _dpool = payload_df[payload_df["nace_section"].isin(f_sections)] if f_sections else payload_df
    _div_counts = _dpool.loc[_dpool["nace_division"] != "", "nace_division"].value_counts().sort_index()
    _div_labels = load_division_labels()
    def _fmt_division(d):
        label = _div_labels.get(d, "")
        head  = f"{d} · {label}" if label else d
        return f"{head}  ({int(_div_counts[d])} companies)"
    f_divisions = st.multiselect(
        "Sub-sector (NACE division, optional)", list(_div_counts.index),
        format_func=_fmt_division, key="f_divisions", placeholder="All sub-sectors")
    f_stack = st.text_input("Required technologies", "", key="f_stack",
                            placeholder="e.g. SAP, Excel",
                            help="Comma-separated. Only companies whose tech stack matches are kept.")
    stack_sidebar = [s.strip() for s in f_stack.split(",") if s.strip()]
    # the match mode is meaningless without technologies: show it only when it applies
    if len(stack_sidebar) > 1:
        f_stack_mode = st.radio("Match technologies", ["All of them", "At least one"],
                                horizontal=True, key="f_stackmode")
    else:
        f_stack_mode = st.session_state.get("f_stackmode", "All of them")
    STACK_MODE = "all" if f_stack_mode.startswith("All") else "any"

    flt_sidebar = make_filters(f_country, f_sections, f_divisions)
    _n_ok = int(eligible_mask(payload_df, flt_sidebar, stack_sidebar, STACK_MODE).sum())

    sidebar_section("Results", "icon-results.png")
    k = st.slider("How many to show", 5, 100, 10, key="f_k")

    # fill the reserved slot at the top of Filters
    if _n_ok == 0:
        _cls, _msg = "sg-chip-bad", "No company matches these filters — loosen them."
    elif _n_ok < k:
        _cls, _msg = "sg-chip-warn", f"Only {_n_ok} companies match (fewer than the {k} requested)."
    elif _n_ok == len(payload_df):
        _cls, _msg = "sg-chip-ok", "✓ All companies are eligible."
    else:
        _cls, _msg = "sg-chip-ok", f"✓ {_n_ok} companies match the filters."
    _count_slot.markdown(f"<span class='sg-chip {_cls}'>{_msg}</span>", unsafe_allow_html=True)

    st.divider()
    if st.button("↺ Reset weights & filters", use_container_width=True, key="reset_all"):
        for _k in [f"w_{c}" for c in FIELDS] + ["f_country", "f_sections", "f_divisions",
                                                "f_stack", "f_stackmode", "f_k"]:
            st.session_state.pop(_k, None)
        st.rerun()

weights = {c: LEVELS[choices[c]] for c in FIELDS}

# ---- Header --------------------------------------------------------
_av_uri = _img_uri(str(_AVATAR))
_av_tag = f'<img class="sg-hd-avatar" src="{_av_uri}" alt="Similar Audience"/>' if _av_uri else ""
st.markdown("\n".join(line.strip() for line in f"""
<div class="sg-hd">
  {_av_tag}
  <div class="sg-hd-txt">
    <h1 class="sg-hd-title">Similar Audience</h1>
    <p class="sg-hd-claim">Stop guessing, start finding.</p>
    <p class="sg-hd-sub">Find B2B companies that match your ideal customer profile —
       guided, explainable, cross-border.</p>
  </div>
</div>
<style>
.sg-hd {{ display:flex; align-items:center; gap:20px; margin:.2rem 0 1.6rem; }}
.sg-hd-avatar {{ flex:0 0 auto; width:110px; height:110px; border-radius:26px; object-fit:cover;
                 border:3px solid var(--accent,#F08838); box-shadow:0 8px 22px rgba(0,0,0,.4); }}
.sg-hd-txt {{ min-width:0; }}
.sg-hd-title {{ margin:0 0 .12rem !important; padding:0 !important; font-size:2.3rem !important;
                line-height:1.08 !important; font-weight:800 !important; }}
.sg-hd-claim {{ margin:.1rem 0 .45rem !important; color:var(--accent,#F08838);
                font-weight:800; font-size:1.75rem; line-height:1.18; letter-spacing:.01em;
                text-shadow:0 2px 8px rgba(0,0,0,.35); }}
.sg-hd-sub {{ margin:0 !important; color:var(--ink2,#AFC6DD); font-size:1.02rem;
              line-height:1.5; max-width:780px; }}
@media (max-width: 640px) {{
  .sg-hd {{ gap:14px; }}
  .sg-hd-avatar {{ width:78px; height:78px; border-radius:19px; }}
  .sg-hd-title {{ font-size:1.7rem !important; }}
  .sg-hd-claim {{ font-size:1.1rem; }}
}}
</style>
""".splitlines() if line.strip()), unsafe_allow_html=True)

if cfg.get("demo"):
    st.info(f"Demo mode: {len(payload_df)} fictional companies, for illustration only. "
            "The original dataset is licensed and is not distributed.")

# ---- Step 1: mode selector ----------------------------------------
# Handle pivot from Discover → Lookalike (must set index BEFORE widget is created)
_MODE_OPTIONS = [
    "🏢  I have a list of companies — find me more like them",
    "🔍  I want to describe the audience I'm looking for",
]
if st.session_state.pop("_switch_to_look", False):
    st.session_state["mode_radio_idx"] = 0
    st.session_state["_auto_search_lookalike"] = True   # trigger search automatically
    if "prefill_raw" in st.session_state:
        st.session_state["raw_list"] = st.session_state.pop("prefill_raw")
_radio_idx = st.session_state.get("mode_radio_idx", 0)

st.markdown("## How do you want to start?")
mode = st.radio(
    "mode",
    options=_MODE_OPTIONS,
    index=_radio_idx,
    label_visibility="collapsed",
    key="mode_radio")
st.session_state["mode_radio_idx"] = _MODE_OPTIONS.index(mode)

lookalike_mode = mode.startswith("🏢")

st.markdown("---")

# ================================================================ LOOKALIKE MODE
if lookalike_mode:

    # ---- show the Discover origin list (if came from Discover pivot) ----
    if "discover_origin" in st.session_state:
        orig = st.session_state["discover_origin"]
        with st.expander(f"📋 Starting list — results from: *{orig['prompt']}*", expanded=True):
            orig_ranked = orig["ranked"]
            st.dataframe(pd.DataFrame([{
                "#":        n,
                "Company":  r["payload"]["company_name"],
                "Country":  r["payload"]["country"],
                "Sector":   r["payload"]["nace_section_label"],
                "Employees":r["payload"].get("employees"),
                "Score":    round(r["total"] * 100, 1),
            } for n, r in enumerate(orig_ranked, 1)]),
            hide_index=True, use_container_width=True)
            if st.button("✕ Clear starting list", key="clear_origin"):
                st.session_state.pop("discover_origin", None)
                st.rerun()
        st.markdown("---")

    st.markdown("## Your seed companies")
    st.caption("Paste one company per line — domain (shell.co.uk) or name (Novartis). "
               "The engine finds companies similar to this group.")

    raw = st.text_area("", placeholder="agrana.com\nfresenius-kabi.com\nmm.group",
                       height=130, label_visibility="collapsed", key="raw_list")

    go = st.button("Find similar companies →", type="primary", use_container_width=False,
                   key="go_lookalike")

    _auto = st.session_state.pop("_auto_search_lookalike", False)

    if go or _auto or "lookalike_seeds" in st.session_state:
        if go or _auto:
            lines = [x.strip() for x in raw.splitlines() if x.strip()]
            if not lines:
                st.warning("Paste at least one company name or domain.")
                st.stop()

            # ---- resolve each seed (DB lookup + cold-start fallback) ----
            per_seed_data = []   # list of {name, seed_id_or_None, qv, reference, enriched}
            enriched_companies = []

            progress = st.progress(0, text="Looking up companies…")
            for i, line in enumerate(lines):
                kd = line.lower().strip()
                kn = re.sub(r"[^a-z0-9]", "", line.lower())
                progress.progress((i + 1) / len(lines), text=f"Processing: {line}")

                if kd in dom2idx:
                    idx = dom2idx[kd]
                    row = payload_df.iloc[idx]
                    qv  = {c: emb[c][idx] for c in FIELDS}
                    ref = company_profile(row["company_name"],
                                          fields_from_payload({f"txt_{c}": row[f"f_{c}"] for c in FIELDS}))
                    per_seed_data.append({"name": row["company_name"], "seed_id": idx,
                                          "domain": row["domain"], "qv": qv, "reference": ref, "cold": False})
                elif kn in name2idx:
                    idx = name2idx[kn]
                    row = payload_df.iloc[idx]
                    qv  = {c: emb[c][idx] for c in FIELDS}
                    ref = company_profile(row["company_name"],
                                          fields_from_payload({f"txt_{c}": row[f"f_{c}"] for c in FIELDS}))
                    per_seed_data.append({"name": row["company_name"], "seed_id": idx,
                                          "domain": row["domain"], "qv": qv, "reference": ref, "cold": False})
                else:
                    # Cold-start: enrich silently from name + site
                    enriched_companies.append(line)
                    firecrawl_ok = bool(os.getenv("FIRECRAWL_API_KEY"))
                    if firecrawl_ok:
                        f   = enrich_company(line, line)
                        qv  = embed_enriched(f, model_st, cfg, FIELDS)
                        ref = company_profile(line, f)
                        per_seed_data.append({"name": line, "seed_id": None,
                                              "domain": line, "qv": qv, "reference": ref, "cold": True})
                    # if no Firecrawl key: silently skip — user sees nothing, company just won't appear

            progress.empty()

            if not per_seed_data:
                st.warning("No companies could be resolved. Check names/domains.")
                st.stop()

            # seeds are resolved ONCE (cold-start enrichment can be slow/expensive);
            # the SEARCH is re-run at every interaction so the filters are always the current ones
            st.session_state["lookalike_seeds"] = {
                "per_seed": per_seed_data, "enriched": enriched_companies}

        if "lookalike_seeds" in st.session_state:
            _ss = st.session_state["lookalike_seeds"]

            exclude_ids = {s["seed_id"] for s in _ss["per_seed"] if s["seed_id"] is not None}
            if "discover_origin" in st.session_state:       # don't re-propose the Discover list
                exclude_ids |= {r.get("id") for r in st.session_state["discover_origin"]["ranked"]
                                if r.get("id") is not None}
            # drop a group's own national subsidiaries (same brand, e.g. allianz.ch for allianz.com)
            exclude_brands = {brand_key(s.get("domain", "")) for s in _ss["per_seed"]}
            exclude_brands.discard("")

            stack_req   = stack_sidebar or None
            constraints = describe_filters(flt_sidebar, stack_req, STACK_MODE, SECTION_LABELS)
            st.caption("Active filters: " + " · ".join(constraints) if constraints
                       else "No filters active — all companies are eligible.")

            # archer loading animation: only on an explicit search click, not on filter/weight re-runs
            _show_anim = bool(go or _auto)
            _anim = st.empty() if _show_anim else None
            if _anim is not None:
                _anim.markdown(archer_loader_html("run"), unsafe_allow_html=True)

            live = []
            for seed in _ss["per_seed"]:
                scores, payloads = search_candidates(
                    qclient, seed["qv"], FIELDS, flt=flt_sidebar,
                    stack_required=stack_req, stack_mode=STACK_MODE, exclude_ids=exclude_ids,
                    exclude_brands=exclude_brands)
                live.append({"seed_name": seed["name"], "reference": seed["reference"],
                             "cold": seed["cold"], "scores": scores, "payloads": payloads})
            cand = {"per_seed": live}

            if _anim is not None:
                # do the slow work (fuse + LLM reasons) NOW, while the archer runs; the render
                # loop below then reuses the cached reasons, so results appear instantly after.
                for seed_data in cand["per_seed"]:
                    _rk = fuse(seed_data["scores"], seed_data["payloads"], weights, FIELDS, k)
                    if _rk:
                        reasons_cached(seed_data["seed_name"], _rk, weights, FIELDS,
                                       seed_data["reference"], aspect_baseline(_rk, FIELDS), constraints)
                # results ready -> fire the arrow into the bullseye, then the animation fades away
                _anim.markdown(archer_loader_html("shoot"), unsafe_allow_html=True)
                time.sleep(1.6)
                _anim.empty()

            all_rows_export = []   # collect all results for global export

            for seed_data in cand["per_seed"]:
                ranked = fuse(seed_data["scores"], seed_data["payloads"], weights, FIELDS, k)
                if not ranked:
                    st.warning(f"No companies similar to {seed_data['seed_name']} match the current filters.")
                    continue

                st.markdown(f"## Similar to {seed_data['seed_name']}")
                st.caption(f"{len(ranked)} companies · adjust weights in the sidebar to re-rank instantly.")

                base = aspect_baseline(ranked, FIELDS)
                with st.spinner("Analysing matches…"):
                    reasons_cached(seed_data["seed_name"], ranked, weights, FIELDS,
                                   seed_data["reference"], base, constraints)

                rows = [{
                    "Seed":     seed_data["seed_name"],
                    "#":        n,
                    "Company":  r["payload"]["company_name"],
                    "Domain":   r["payload"].get("domain", ""),
                    "Country":  r["payload"]["country"],
                    "Sector":   r["payload"]["nace_section_label"],
                    "Employees":r["payload"].get("employees"),
                    "Score":    round(r["total"] * 100, 1),
                    "Why":      r.get("reason", ""),
                } for n, r in enumerate(ranked, 1)]
                all_rows_export.extend(rows)

                st.dataframe(pd.DataFrame([{k: v for k, v in row.items() if k != "Seed"}
                                           for row in rows]),
                             hide_index=True, use_container_width=True)

                st.markdown("#### Why they match")
                for n, r in enumerate(ranked, 1):
                    p = r["payload"]
                    with st.expander(
                        f"{n}.  {p['company_name']}  —  {p['country']}  ·  {p['nace_section_label']}"):
                        st.markdown(f"*{r.get('reason', '')}*")
                        st.caption(
                            "Similarity by dimension: " +
                            "  ·  ".join(
                                f"{FIELD_LABELS_EN[c]}: {round(r['breakdown'].get(c,0.0),3)}"
                                for c in FIELDS))
                        st.caption("Technologies: " + (p.get("txt_stack","")[:160] or "—"))
                st.markdown("---")

            # ---- Export ------------------------------------------------
            if all_rows_export:
                df_exp = pd.DataFrame(all_rows_export)
                st.markdown("### Export results")
                col_csv, col_xls = st.columns(2)

                csv_bytes = df_exp.to_csv(index=False).encode("utf-8")
                col_csv.download_button(
                    "⬇ Download CSV",
                    data=csv_bytes,
                    file_name="similar_audience.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

                try:
                    import io, openpyxl  # noqa
                    buf = io.BytesIO()
                    with pd.ExcelWriter(buf, engine="openpyxl") as wr:
                        df_exp.to_excel(wr, index=False, sheet_name="Results")
                    col_xls.download_button(
                        "⬇ Download Excel",
                        data=buf.getvalue(),
                        file_name="similar_audience.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True,
                    )
                except ImportError:
                    col_xls.caption("Install `openpyxl` for Excel export.")


# ================================================================ DISCOVER MODE
else:
    st.markdown("## Describe the audience you are looking for")
    st.caption("Write in any language. Be specific: industry, size, geography, tools they use.")

    prompt = st.text_area(
        "",
        placeholder="Software companies selling to SMEs in Italy, using Salesforce or HubSpot",
        height=100, label_visibility="collapsed", key="discover_prompt")

    _has_key = bool(os.getenv("OPENROUTER_API_KEY"))
    smart = st.checkbox(
        "Smart search — let the model work out what I am looking for",
        value=_has_key, key="smart_search", disabled=not _has_key,
        help="The model rewrites your request as the profile of the company to look for, "
             "then re-reads the top candidates and ranks them by how well they fit your need. "
             "No filters to set by hand.")
    if not _has_key:
        st.caption("Smart search needs OPENROUTER_API_KEY — without it the search stays "
                   "purely semantic.")

    go_discover = st.button("Search →", type="primary", key="go_discover")

    # ---- Discover results ------------------------------------------
    # The prompt is embedded/parsed ONCE; the search is re-run at every interaction,
    # so changing a filter in the sidebar immediately changes the results.
    if go_discover and prompt.strip():
        intent = None
        if smart:
            with st.spinner("Reading your request…"):
                intent = extract_intent(prompt)
            if intent is None:
                st.warning("The model could not read the request — falling back to a plain "
                           "semantic search.")
        # what actually gets embedded: the profile of the company to look for, not the need
        query_text = intent["profile"] if intent else prompt
        if intent and intent["industries"]:
            query_text += " Industries served: " + ", ".join(intent["industries"]) + "."
        st.session_state["discover_query"] = {
            "prompt": prompt, "query_text": query_text, "intent": intent,
            "q": embed_query(model_st, cfg, query_text), "parsed": parse_prompt(prompt)}
        st.session_state.pop("discover_seed_domains", None)
        st.session_state.pop("_fit_cache", None)

    cand = None
    if "discover_query" in st.session_state:
        dq     = st.session_state["discover_query"]
        parsed = dq["parsed"]

        intent     = dq.get("intent")
        auto_countries = (intent["countries"] if intent and intent["countries"]
                          else parsed["countries"])
        countries  = f_country or auto_countries or None                # sidebar overrides the rest
        flt        = make_filters(countries, f_sections, f_divisions)
        stack_req  = stack_sidebar or parsed["stack"] or None
        stack_mode = STACK_MODE if stack_sidebar else parsed["stack_mode"]

        if intent:
            with st.expander("What the model understood", expanded=True):
                st.markdown(f"**You need:** {intent['need']}")
                st.markdown(f"**So it is looking for:** {intent['profile']}")
                bits = [f"role: {intent['role']}"]
                if intent["industries"]: bits.append("industries: " + ", ".join(intent["industries"]))
                if intent["avoid"]:      bits.append("excluding: " + intent["avoid"])
                st.caption(" · ".join(bits))

        detected = []
        if not f_country and auto_countries:
            detected.append("country " + ", ".join(auto_countries))
        if not stack_sidebar and parsed["stack"]:
            detected.append("technologies " + ", ".join(parsed["stack"]) +
                            (" (all required)" if stack_mode == "all" else " (at least one)"))
        if detected:
            st.info("Filters detected in your prompt — " + "; ".join(detected) +
                    ". Use the sidebar filters to override them.")

        qvecs = {c: dq["q"] for c in FIELDS}
        # "companies like Heineken" -> Heineken itself is the example, not an answer
        excluded = named_company_ids(intent["named_companies"], payload_df) if intent else set()
        scores, payloads = search_candidates(
            qclient, qvecs, FIELDS, flt=flt,
            stack_required=stack_req, stack_mode=stack_mode, exclude_ids=excluded)
        n_lex = 0
        if intent:   # hybrid pool: keyword hits on the rewritten profile join the semantic ones
            n_lex = add_lexical(scores, payloads, qvecs, emb, payload_df, FIELDS,
                                [(i, sc) for i, sc in
                                 lexical_top(LEX_VEC, LEX_MAT, dq["query_text"], LEX_POOL)
                                 if i not in excluded],
                                flt, stack_req, stack_mode)
        if excluded:
            st.caption("Excluded from the results, you named them as examples: " +
                       ", ".join(sorted(payload_df["company_name"].iloc[i] for i in excluded)[:6]))
        cand = {"scores": scores, "payloads": payloads, "n_lex": n_lex,
                "reference": "User description: " + dq["prompt"],
                "stack_req": stack_req, "stack_mode": stack_mode, "flt": flt, "prompt": dq["prompt"],
                "intent": intent, "query_text": dq["query_text"]}

    if cand is not None:
        _intent  = cand.get("intent")
        _reranked = False
        _n_lex = 0
        if _intent:
            pool = fuse(cand["scores"], cand["payloads"], weights, FIELDS, max(k, RERANK_POOL))
            # keyword hits always get re-read, even when their semantic score is low
            _in_pool = {r["id"] for r in pool}
            _lex_ids = [i for i, _ in lexical_top(LEX_VEC, LEX_MAT, cand["query_text"], LEX_POOL)
                        if i in cand["payloads"] and i not in _in_pool]
            _n_lex = len(_lex_ids)
            if _lex_ids:
                pool += [r for r in fuse(cand["scores"], cand["payloads"], weights, FIELDS, 10**6)
                         if r["id"] in set(_lex_ids)]
            with st.spinner(f"Re-reading the top {len(pool)} candidates…"):
                fits = rerank_cached(cand["prompt"], _intent, pool)
            if fits:
                _reranked = True
                for r in pool:
                    f = fits.get(r["id"])
                    r["fit"]    = f["score"] if f else None
                    r["reason"] = (f or {}).get("why", "")
                # fit decides; the vector score only breaks ties
                ranked = sorted(pool, key=lambda r: (-(r["fit"] if r["fit"] is not None else -1.0),
                                                     -r["total"]))[:k]
            else:
                st.warning("Re-ranking unavailable — showing the semantic order.")
                ranked = pool[:k]
        else:
            ranked = fuse(cand["scores"], cand["payloads"], weights, FIELDS, k)

        if not ranked:
            st.warning("No results with the current filters — try loosening them.")
        else:
            st.markdown(f"## Matching companies")
            st.caption(f"Results for: *{cand['prompt']}* · "
                       "Adjust weights in the sidebar to re-rank instantly.")

            constraints = describe_filters(cand["flt"], cand["stack_req"], cand["stack_mode"], SECTION_LABELS)

            if _reranked:
                st.caption(f"Ranked by fit to your request: the model re-read {len(pool)} candidates, "
                           f"of which {_n_lex} reached it through the keyword index and would have "
                           "been missed by the semantic search alone; "
                           "the semantic score only breaks ties.")
            else:
                base = aspect_baseline(ranked, FIELDS)
                with st.spinner("Generating similarity reasons…"):
                    reasons_cached("discover", ranked, weights, FIELDS, cand["reference"],
                                   base, constraints)

            # table
            def _row(n, r):
                row = {"#": n,
                       "Company":  r["payload"]["company_name"],
                       "Country":  r["payload"]["country"],
                       "Sector":   r["payload"]["nace_section_label"],
                       "Employees":r["payload"].get("employees")}
                if _reranked:
                    row["Fit"] = r.get("fit")
                row["Score"] = round(r["total"] * 100, 1)
                return row
            st.dataframe(pd.DataFrame([_row(n, r) for n, r in enumerate(ranked, 1)]),
                         hide_index=True, use_container_width=True)

            # expanders
            st.markdown("## Why they match")
            for n, r in enumerate(ranked, 1):
                p = r["payload"]
                with st.expander(
                    f"{n}.  {p['company_name']}  —  {p['country']}  ·  {p['nace_section_label']}"):
                    st.markdown(f"*{r['reason']}*")
                    st.caption(
                        "Similarity by dimension: " +
                        "  ·  ".join(
                            f"{FIELD_LABELS_EN[c]}: {round(r['breakdown'].get(c,0.0),3)}"
                            for c in FIELDS))
                    st.caption("Technologies: " + (p.get("txt_stack","")[:160] or "—"))

            # ---- CTA: use discover results as seed for lookalike ---
            st.markdown("---")
            st.markdown("### Want to find companies similar to these?")
            st.caption("Use this list as your seed to run a lookalike search.")

            seed_domains = "\n".join(
                r["payload"]["domain"] for r in ranked if r["payload"].get("domain"))

            if st.button("Use these as seed list → switch to Lookalike",
                         type="secondary", key="discover_to_lookalike"):
                st.session_state["prefill_raw"]     = seed_domains
                st.session_state["_switch_to_look"] = True
                # save the discover list so it stays visible in Lookalike mode
                st.session_state["discover_origin"] = {
                    "prompt":  cand["prompt"],
                    "ranked":  ranked,
                }
                # clear any stale lookalike results so user starts fresh
                st.session_state.pop("lookalike_seeds", None)
                # force the radio widget to reset so index= takes effect
                st.session_state.pop("mode_radio", None)
                st.rerun()

    # pre-fill already handled above before widget creation
