import ast
import json
import math
import os
import re
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components


TRACK_CSV = os.environ.get("TRACK_CSV", "telemetry.csv")
LIVE_FILE = os.environ.get("LIVE_FILE", "live_timing.txt")
SESSION_MODE = os.environ.get("SESSION_MODE", "auto")
OPENF1_API_KEY = os.environ.get("OPENF1_API_KEY", "")
def safe_json(obj):
    return json.dumps(obj).replace("</", "<\\/")


DRIVER_COLORS = {
    # Red Bull
    "VER": "#3671C6", "LAW": "#3671C6",
    # Ferrari
    "LEC": "#e10600", "HAM": "#e10600",
    # Mercedes
    "RUS": "#27F4D2", "ANT": "#27F4D2",
    # McLaren
    "NOR": "#FF8000", "PIA": "#FF8000",
    # Aston Martin
    "ALO": "#358C75", "STR": "#358C75",
    # Alpine
    "GAS": "#FF87BC", "COL": "#FF87BC",
    # Williams
    "ALB": "#64C4FF", "SAI": "#64C4FF",
    # Haas
    "BEA": "#B6BABD", "OCO": "#B6BABD",
    # Kick Sauber
    "HUL": "#52E252", "BOR": "#52E252",
    # VCARB / RB
    "TSU": "#6692FF", "HAD": "#6692FF",
}

STATIC_GRID_OVERRIDES = {
    ("2026", "Canadian Grand Prix", "Race"): {
        "RUS": 1,
        "ANT": 2,
        "NOR": 3,
        "PIA": 4,
        "HAM": 5,
        "VER": 6,
        "HAD": 7,
        "LEC": 8,
        "LIN": 9,
        "COL": 10,
        "HUL": 11,
        "LAW": 12,
        "BOR": 13,
        "GAS": 14,
        "SAI": 15,
        "BEA": 16,
        "OCO": 17,
        "ALB": 18,
        "ALO": 19,
        "PER": 20,
        "STR": 21,
        "BOT": 22,
    }
}


st.set_page_config(page_title="F1 Live Telemetry", layout="wide", initial_sidebar_state="collapsed")
title_slot = st.empty()

# ── Global F1 Theme CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Titillium+Web:wght@400;600;700;900&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');
@import url('https://fonts.googleapis.com/icon?family=Material+Icons|Material+Icons+Outlined|Material+Icons+Round');

/* ─── CSS design tokens ─────────────────────────────── */
:root {
  /* ── Core palette (brief-exact) ───────────────────── */
  --f1-bg:       #ffffff;   --bg-primary:   #ffffff;
  --f1-surface:  #f8f8f8;   --bg-secondary: #f8f8f8;
  --bg-card:     #ffffff;
  --f1-elevated: #f0f0f0;
  --f1-border:   #e8e8e8;   --border-light: #e8e8e8;
  --f1-border-strong: rgba(0,0,0,0.14);
  --f1-red:      #e10600;   --f1-red-light: #ff1801;
  --f1-red-glow: rgba(225,6,0,0.18);
  --f1-red-pale: rgba(225,6,0,0.06);
  --f1-gold:     #c9a227;   --gold:   #c9a227;
  --f1-silver:   #9e9e9e;   --silver: #9e9e9e;
  --f1-bronze:   #cd7f32;   --bronze: #cd7f32;
  --f1-white:    #1a1a1a;   --text-primary: #1a1a1a;
  --f1-muted:    #666666;   --text-muted:   #666666;
  --f1-blue:     #0067ff;

  /* ── Tyre compounds (brief-exact) ─────────────────── */
  --soft:  #e10600; --medium: #ffd700; --hard: #1a1a1a;
  --inter: #00a550; --wet:    #0067ff;
  --tyre-s: #e10600; --tyre-m: #ffd700; --tyre-h: #1a1a1a;
  --tyre-i: #00a550; --tyre-w: #0067ff;

  /* ── Gradients ────────────────────────────────────── */
  --grad-header:   linear-gradient(135deg, #fff 0%, #f0f0f0 100%);
  --grad-red:      linear-gradient(135deg, #e10600 0%, #ff1801 100%);
  --grad-card:     linear-gradient(180deg, #fff 0%, #fafafa 100%);
  --grad-track-bg: radial-gradient(ellipse at center, #f5f5f5 0%, #ebebeb 100%);
  --grad-leader:   linear-gradient(90deg, rgba(225,6,0,0.08) 0%, transparent 100%);
  --grad-gold:     linear-gradient(135deg, #e6c75a 0%, #c9a227 100%);
  --grad-silver:   linear-gradient(135deg, #cfcfcf 0%, #9e9e9e 100%);
  --grad-bronze:   linear-gradient(135deg, #e3a368 0%, #cd7f32 100%);
  --grad-sheen:    linear-gradient(115deg, transparent 0%, rgba(255,255,255,0.55) 50%, transparent 100%);

  /* ── Shadows ──────────────────────────────────────── */
  --shadow-card:  0 2px 12px rgba(0,0,0,0.06);
  --shadow-panel: 0 4px 24px rgba(0,0,0,0.08);
  --shadow-red:   0 6px 24px rgba(225,6,0,0.28);

  /* ── Typography scale ─────────────────────────────── */
  --font-size-xs: 11px; --font-size-sm: 13px; --font-size-md: 15px;
  --font-size-lg: 18px; --font-size-xl: 24px;
  --font-weight-normal: 400; --font-weight-bold: 700;
  --letter-spacing-caps: 0.08em;
  --radius: 8px; --radius-lg: 12px;

  /* ── Motion ───────────────────────────────────────── */
  --tf: 150ms cubic-bezier(0.4,0,0.2,1);
  --tb: 300ms cubic-bezier(0.4,0,0.2,1);
  --ts: 600ms cubic-bezier(0.4,0,0.2,1);
  --ease-spring: cubic-bezier(0.34,1.56,0.64,1);
}

/* ─── Strip ALL Streamlit chrome ────────────────────── */
#MainMenu, footer, header[data-testid="stHeader"],
[data-testid="stDecoration"], [data-testid="stToolbar"],
[data-testid="stStatusWidget"], .stDeployButton,
[data-testid="manage-app-button"], button[kind="header"] {
  display: none !important; visibility: hidden !important; height: 0 !important;
}
.main > div:first-child { padding-top: 0 !important; }

/* ─── Page base ─────────────────────────────────────── */
html, body, .stApp {
  background:
    radial-gradient(ellipse 90% 30% at 50% 0%, rgba(225,6,0,0.06) 0%, transparent 65%),
    linear-gradient(180deg, #FFFFFF 0%, #F8F4F5 100%) fixed !important;
  font-family: 'Inter', system-ui, sans-serif !important;
}
.main .block-container {
  padding: 0 1rem 2rem 1rem !important;
  max-width: 100% !important;
  background: transparent !important;
}

/* ─── Typography ────────────────────────────────────── */
/* Apply Inter to layout and content elements — NOT svg, NOT icon spans */
body, div, p, span:not([aria-hidden="true"]), a, li, td, th,
label, input, textarea, select, button,
[data-testid]:not([data-testid*="Icon"]) {
  font-family: 'Inter', system-ui, sans-serif !important;
}
/* Streamlit icon spans: leave completely alone so glyphs render correctly */
span[aria-hidden="true"], svg, [class*="material"], [class*="Material"] {
  font-family: inherit !important; text-transform: none !important;
}
h1 {
  font-family: 'Titillium Web', sans-serif !important;
  font-weight: 900 !important; font-size: 28px !important;
  letter-spacing: -0.02em !important;
  background: linear-gradient(90deg, #0A0A10 0%, #e10600 70%);
  -webkit-background-clip: text !important; -webkit-text-fill-color: transparent !important;
  background-clip: text !important;
}
h2 {
  font-family: 'Inter', sans-serif !important; font-weight: 700 !important;
  font-size: 13px !important; letter-spacing: 0.10em !important;
  text-transform: uppercase !important; color: #0A0A10 !important;
}
h3 {
  font-family: 'Inter', sans-serif !important; font-weight: 600 !important;
  font-size: 11px !important; letter-spacing: 0.08em !important;
  text-transform: uppercase !important; color: var(--f1-muted) !important;
}
p  { color: #4A4A58 !important; font-size: 13px !important; line-height: 1.6 !important; }
hr { border-color: var(--f1-border) !important; margin: 0.5rem 0 !important; }

/* ─── Scrollbar ─────────────────────────────────────── */
::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: var(--f1-surface); }
::-webkit-scrollbar-thumb { background: var(--f1-red); border-radius: 2px; }
::-webkit-scrollbar-thumb:hover { background: #ff1801; }

/* ─── Sidebar ───────────────────────────────────────── */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #F8F8FC 0%, #F0F0F6 100%) !important;
  border-right: 1px solid var(--f1-border) !important;
}
[data-testid="stSidebar"] .stMarkdown p,
[data-testid="stSidebar"] label { color: var(--f1-muted) !important; }
[data-testid="stSidebar"] strong { color: #0A0A10 !important; }
section[data-testid="stSidebar"] > div:first-child { padding-top: 1rem !important; }
/* Sidebar expanders: force white cards so they don't inherit dark base theme */
[data-testid="stSidebar"] [data-testid="stExpander"],
[data-testid="stSidebar"] [data-testid="stExpander"] > div,
[data-testid="stSidebar"] [data-testid="stExpander"] details,
[data-testid="stSidebar"] [data-testid="stExpander"] details > div {
  background: #FFFFFF !important;
  color: #0A0A10 !important;
}
/* Sidebar expander: wipe all children to font-size:0, restore only label p */
[data-testid="stSidebar"] [data-testid="stExpander"] summary,
[data-testid="stSidebar"] [data-testid="stExpander"] summary * {
  font-size: 0 !important; color: transparent !important;
}
[data-testid="stSidebar"] [data-testid="stExpander"] summary p,
[data-testid="stSidebar"] [data-testid="stExpander"] summary > div > p {
  font-family: 'Inter', sans-serif !important; font-weight: 700 !important;
  font-size: 11px !important; letter-spacing: 0.12em !important;
  text-transform: uppercase !important;
  color: #4A4A58 !important; margin: 0 !important;
}
[data-testid="stSidebar"] [data-testid="stExpander"] summary svg,
[data-testid="stSidebar"] [data-testid="stExpander"] summary svg * {
  font-size: inherit !important; color: #6B6B78 !important;
  width: 16px !important; height: 16px !important;
}

/* ─── Tab bar ───────────────────────────────────────── */
[data-baseweb="tab-list"] {
  background: #FFFFFF !important;
  border-bottom: 2px solid var(--f1-border) !important;
  gap: 0 !important; padding: 0 1rem !important;
  box-shadow: 0 2px 16px rgba(0,0,0,0.06), 0 1px 0 rgba(225,6,0,0.08) !important;
}
[data-baseweb="tab"] {
  color: var(--f1-muted) !important;
  font-family: 'Inter', sans-serif !important;
  font-weight: 700 !important; font-size: 11px !important;
  letter-spacing: 0.12em !important; text-transform: uppercase !important;
  border-bottom: 3px solid transparent !important;
  border-radius: 0 !important; padding: 14px 20px !important;
  background: transparent !important;
  transition: color var(--tf), border-color var(--tb), background var(--tf) !important;
}
[data-baseweb="tab"]:hover {
  color: #0A0A10 !important;
  background: rgba(225,6,0,0.03) !important;
}
[aria-selected="true"][data-baseweb="tab"] {
  color: var(--f1-red) !important;
  border-bottom-color: var(--f1-red) !important;
  background: var(--f1-red-pale) !important;
}
[data-baseweb="tab-highlight"] { display: none !important; }
[data-baseweb="tab-panel"] { padding: 1rem 0 0 0 !important; animation: fadeInUp 0.3s ease both; }

/* ─── Fade-in animations ────────────────────────────── */
@keyframes fadeInUp {
  from { opacity: 0; transform: translateY(12px); }
  to   { opacity: 1; transform: translateY(0); }
}
@keyframes slideInRight {
  from { opacity: 0; transform: translateX(20px); }
  to   { opacity: 1; transform: translateX(0); }
}
@keyframes rainDrop {
  0%,100% { transform: translateY(0); opacity: 1; }
  50%      { transform: translateY(3px); opacity: 0.6; }
}
[data-testid="stHorizontalBlock"] > div:nth-child(1) { animation: fadeInUp 0.4s 0.05s ease both; }
[data-testid="stHorizontalBlock"] > div:nth-child(2) { animation: fadeInUp 0.4s 0.10s ease both; }
[data-testid="stHorizontalBlock"] > div:nth-child(3) { animation: fadeInUp 0.4s 0.15s ease both; }
[data-testid="stHorizontalBlock"] > div:nth-child(4) { animation: fadeInUp 0.4s 0.20s ease both; }

/* ─── Metrics ───────────────────────────────────────── */
[data-testid="metric-container"] {
  background: #FFFFFF !important;
  border: 1px solid var(--f1-border) !important;
  border-top: 3px solid var(--f1-red) !important;
  border-radius: 8px !important; padding: 14px 18px !important;
  box-shadow: 0 2px 12px rgba(0,0,0,0.06), 0 1px 3px rgba(0,0,0,0.04) !important;
  transition: box-shadow var(--tb), transform var(--tf) !important;
}
[data-testid="metric-container"]:hover {
  box-shadow: 0 6px 24px rgba(0,0,0,0.10), 0 0 0 1px rgba(225,6,0,0.14) !important;
  transform: translateY(-1px) !important;
}
[data-testid="stMetricLabel"] {
  font-family: 'Inter', sans-serif !important;
  font-size: 9px !important; font-weight: 700 !important;
  letter-spacing: 0.22em !important; text-transform: uppercase !important;
  color: var(--f1-muted) !important;
}
[data-testid="stMetricValue"] {
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 24px !important; font-weight: 600 !important;
  color: #0A0A10 !important;
}
[data-testid="stMetricDelta"] {
  font-family: 'JetBrains Mono', monospace !important; font-size: 11px !important;
}

/* ─── Buttons ───────────────────────────────────────── */
.stButton > button {
  background: linear-gradient(90deg, #e10600 0%, #ff1801 100%) !important;
  color: #fff !important; border: none !important; border-radius: 3px !important;
  font-family: 'Inter', sans-serif !important; font-weight: 700 !important;
  font-size: 11px !important; letter-spacing: 0.14em !important;
  text-transform: uppercase !important; padding: 10px 24px !important;
  box-shadow: 0 4px 20px var(--f1-red-glow) !important;
  transition: transform var(--tf), box-shadow var(--tb) !important;
}
.stButton > button:hover {
  transform: translateY(-1px) !important;
  box-shadow: 0 6px 28px rgba(225,6,0,0.5) !important;
}
.stButton > button:active { transform: translateY(0) scale(0.98) !important; }

/* ─── Selects / Sliders ─────────────────────────────── */
[data-baseweb="select"] > div {
  background: #FFFFFF !important;
  border-color: var(--f1-border) !important; border-radius: 4px !important;
  box-shadow: 0 1px 4px rgba(0,0,0,0.06) !important;
}
[data-baseweb="slider"] [role="slider"] {
  background: var(--f1-red) !important;
  box-shadow: 0 0 8px var(--f1-red-glow) !important;
}

/* ─── Info / Warning ────────────────────────────────── */
.stInfo > div {
  background: #FFFFFF !important;
  border: 1px solid var(--f1-border) !important;
  border-left: 3px solid var(--f1-red) !important;
  border-radius: 6px !important; color: var(--f1-muted) !important;
  box-shadow: 0 1px 6px rgba(0,0,0,0.05) !important;
}
.stWarning > div {
  background: #FFFDF0 !important;
  border-left: 3px solid #C8A000 !important; border-radius: 6px !important;
}

/* ─── Plotly charts ─────────────────────────────────── */
[data-testid="stPlotlyChart"] > div {
  background: #FFFFFF !important;
  border: 1px solid var(--f1-border) !important;
  border-top: 2px solid var(--f1-red) !important;
  border-radius: 10px !important;
  box-shadow: 0 4px 24px rgba(0,0,0,0.07), 0 1px 6px rgba(0,0,0,0.04) !important;
  overflow: hidden !important;
}
.js-plotly-plot .plotly .modebar { display: none !important; }

/* ─── Expander ──────────────────────────────────────── */
[data-testid="stExpander"],
[data-testid="stExpander"] > div,
[data-testid="stExpander"] details,
[data-testid="stExpander"] details > div {
  border: 1px solid var(--f1-border) !important; border-radius: 8px !important;
  background: #FFFFFF !important;
  box-shadow: 0 1px 6px rgba(0,0,0,0.05) !important;
}
/* Kill icon text: set font-size:0 on summary AND all its children.
   Streamlit's emotion CSS overrides per-element, so we must target both. */
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary * {
  font-size: 0 !important;
  color: transparent !important;
  background: transparent !important;
}
/* Then surgically restore only the label <p> */
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary > div > p {
  font-family: 'Inter', sans-serif !important; font-weight: 700 !important;
  font-size: 11px !important; letter-spacing: 0.12em !important;
  text-transform: uppercase !important;
  color: #0A0A10 !important; margin: 0 !important;
}
/* Restore SVG arrow visibility and dimensions */
[data-testid="stExpander"] summary svg,
[data-testid="stExpander"] summary svg * {
  font-size: inherit !important; color: #6B6B78 !important;
  width: 16px !important; height: 16px !important;
}

/* ─── Multiselect tags ──────────────────────────────── */
[data-baseweb="tag"] {
  background: var(--f1-red-pale) !important;
  border-radius: 3px !important; border: 1px solid rgba(225,6,0,0.15) !important;
  color: var(--f1-red) !important;
}

/* ─── iFrame (track map) ────────────────────────────── */
iframe {
  border-radius: 10px !important;
  box-shadow:
    0 0 0 1px rgba(225,6,0,0.12),
    0 8px 40px rgba(0,0,0,0.12),
    0 2px 8px rgba(0,0,0,0.06) !important;
}

/* ─── Dataframe ─────────────────────────────────────── */
[data-testid="stDataFrame"] {
  border: 1px solid var(--f1-border) !important;
  border-radius: 8px !important; overflow: hidden !important;
  box-shadow: 0 1px 6px rgba(0,0,0,0.05) !important;
}
[data-testid="stDataFrame"] th {
  background: var(--f1-surface) !important; color: var(--f1-muted) !important;
  font-family: 'Inter', sans-serif !important; font-size: 10px !important;
  font-weight: 700 !important; letter-spacing: 0.14em !important;
  text-transform: uppercase !important; border-color: var(--f1-border) !important;
}
[data-testid="stDataFrame"] td {
  color: #0A0A10 !important;
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 12px !important; border-color: var(--f1-border) !important;
  background: #FFFFFF !important;
}

/* ─── Section headers ───────────────────────────────── */
.f1-section {
  display: flex; align-items: center; gap: 10px;
  padding: 0 0 12px 0; margin-bottom: 16px;
  border-bottom: 1px solid var(--f1-border);
}
.f1-section::before {
  content: ''; display: block; width: 3px; height: 18px;
  background: linear-gradient(180deg, #ff1801 0%, #e10600 100%);
  border-radius: 2px;
  box-shadow: 0 0 10px rgba(225,6,0,0.35);
  flex-shrink: 0;
}
.f1-section-label {
  font-family: 'Inter', sans-serif;
  font-size: 10px; font-weight: 700;
  letter-spacing: 0.20em; text-transform: uppercase;
  color: #0A0A10;
}

/* ─── Race Control messages ─────────────────────────── */
.rc-message {
  padding: 12px 16px; margin: 4px 0;
  border-radius: 6px; border-left: 3px solid transparent;
  background: #FFFFFF;
  border: 1px solid var(--f1-border);
  box-shadow: 0 1px 6px rgba(0,0,0,0.05);
  animation: slideInRight 0.2s ease both;
}
.rc-message.rc-red    { border-left-color:#e10600; background:rgba(225,6,0,0.04); border-color:rgba(225,6,0,0.12); }
.rc-message.rc-yellow { border-left-color:#C8A000; background:rgba(200,160,0,0.04); border-color:rgba(200,160,0,0.12); }
.rc-message.rc-blue   { border-left-color:#0050CC; background:rgba(0,80,204,0.04); border-color:rgba(0,80,204,0.10); }
.rc-message.rc-green  { border-left-color:#1A8A2A; background:rgba(26,138,42,0.04); border-color:rgba(26,138,42,0.10); }
.rc-message.rc-sc     { border-left-color:#E07000; background:rgba(224,112,0,0.04); border-color:rgba(224,112,0,0.12); }

/* ═══ GRADIENT + MOTION ENHANCEMENTS ═══════════════════ */
@keyframes shimmer    { 0% { background-position: -200% 0; } 100% { background-position: 200% 0; } }
@keyframes gradShift  { 0%,100% { background-position: 0% 50%; } 50% { background-position: 100% 50%; } }
@keyframes pulseRed   { 0%,100% { box-shadow: 0 0 0 0 rgba(225,6,0,0.35); } 50% { box-shadow: 0 0 0 6px rgba(225,6,0,0); } }
@keyframes sheen      { 0% { transform: translateX(-120%); } 100% { transform: translateX(120%); } }
@keyframes floatUp    { from { opacity:0; transform: translateY(8px); } to { opacity:1; transform: translateY(0); } }

/* App background: subtle living gradient */
html, body, .stApp {
  background:
    radial-gradient(ellipse 90% 30% at 50% 0%, rgba(225,6,0,0.07) 0%, transparent 62%),
    linear-gradient(180deg, #ffffff 0%, #faf7f8 55%, #f5f1f2 100%) fixed !important;
}

/* Tab bar: animated red underline that grows from center */
[data-baseweb="tab"] { position: relative !important; }
[data-baseweb="tab"]::after {
  content: ''; position: absolute; left: 50%; right: 50%; bottom: 0; height: 3px;
  background: var(--grad-red); border-radius: 2px 2px 0 0;
  transition: left var(--tb), right var(--tb); opacity: 0;
}
[aria-selected="true"][data-baseweb="tab"]::after { left: 12px; right: 12px; opacity: 1; }
[aria-selected="true"][data-baseweb="tab"] { border-bottom-color: transparent !important; }

/* Metric cards: gradient surface + sheen sweep on hover */
[data-testid="metric-container"] {
  background: var(--grad-card) !important;
  position: relative !important; overflow: hidden !important;
}
[data-testid="metric-container"]::before {
  content: ''; position: absolute; top: 0; left: 0; width: 45%; height: 100%;
  background: var(--grad-sheen); transform: translateX(-160%);
  pointer-events: none;
}
[data-testid="metric-container"]:hover::before { animation: sheen 0.9s ease; }

/* Buttons: shifting red gradient + glow */
.stButton > button {
  background: linear-gradient(120deg, #e10600 0%, #ff1801 50%, #e10600 100%) !important;
  background-size: 200% 100% !important;
  transition: background-position var(--tb), transform var(--tf), box-shadow var(--tb) !important;
}
.stButton > button:hover { background-position: 100% 0 !important; }

/* Section header accent: living gradient bar */
.f1-section::before {
  background: linear-gradient(180deg, #ff1801 0%, #e10600 100%) !important;
  background-size: 100% 200% !important;
  animation: gradShift 3s ease-in-out infinite !important;
}

/* Plotly chart cards: gradient surface + lift on hover */
[data-testid="stPlotlyChart"] > div {
  background: var(--grad-card) !important;
  transition: box-shadow var(--tb), transform var(--tf) !important;
}
[data-testid="stPlotlyChart"]:hover > div {
  box-shadow: 0 8px 32px rgba(0,0,0,0.10), 0 0 0 1px rgba(225,6,0,0.14) !important;
  transform: translateY(-1px) !important;
}

/* Tab panels: gentle float-in */
[data-baseweb="tab-panel"] { animation: floatUp 0.35s var(--ease-spring) both !important; }
</style>
""", unsafe_allow_html=True)


def parse_lap_time(value):
    if value is None:
        return None

    if isinstance(value, dict):
        value = value.get("Value")

    if value in ("", None):
        return None

    try:
        if isinstance(value, float) and math.isnan(value):
            return None

        value = str(value)

        if ":" in value:
            parts = value.split(":")
            if len(parts) == 3:
                return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
            return float(parts[0]) * 60 + float(parts[1])

        parsed = float(value)
        return None if math.isnan(parsed) else parsed
    except Exception:
        return None


def parse_gap_text(value):
    if value is None:
        return None
    if isinstance(value, dict):
        value = value.get("Value")
    if value in ("", None):
        return None
    return str(value)


def parse_seconds(value):
    if value is None:
        return None

    try:
        if hasattr(value, "total_seconds"):
            return float(value.total_seconds())

        text = str(value).strip()

        if text.startswith("0 days "):
            text = text.replace("0 days ", "", 1)

        parts = text.split(":")

        if len(parts) == 3:
            hours = float(parts[0])
            minutes = float(parts[1])
            seconds = float(parts[2])
            return hours * 3600 + minutes * 60 + seconds

        if len(parts) == 2:
            minutes = float(parts[0])
            seconds = float(parts[1])
            return minutes * 60 + seconds

        return float(text)
    except Exception:
        return None


def parse_gap_seconds(value):
    text = parse_gap_text(value)
    if not text:
        return None
    text = text.strip().replace("+", "")
    if text.upper() in {"LAP", "PIT"}:
        return None
    try:
        if ":" in text:
            mins, secs = text.split(":")
            return (float(mins) * 60) + float(secs)
        return float(text.rstrip("s"))
    except Exception:
        return None


def safe_json_loads(line):
    try:
        return json.loads(line)
    except Exception:
        try:
            return ast.literal_eval(line)
        except Exception:
            return None


def normalize_payload(data):
    if isinstance(data, str):
        parsed = safe_json_loads(data)
        return parsed if parsed is not None else data
    return data


def parse_event_ts(value):
    if value is None:
        return None
    try:
        if isinstance(value, (int, float)):
            return float(value)
        text = str(value).strip()
        if not text:
            return None
        try:
            return float(text)
        except Exception:
            pass
        if text.endswith("Z"):
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        else:
            dt = datetime.fromisoformat(text)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return None


def detect_mode(lines):
    for line in reversed(lines[-200:]):
        msg = safe_json_loads(line.strip())
        if isinstance(msg, list) and msg:
            if msg[0] == "PositionEstimate":
                return "Replay"
            if msg[0] in {"TimingData", "TimingAppData"}:
                return "Live Capture"
    return "Waiting For Feed"


def read_live_timing_file(path, max_lines=20000):
    try:
        with open(path, "r") as file:
            return list(deque(file, maxlen=max_lines))
    except FileNotFoundError:
        return []


@st.cache_data(show_spinner=False)
def load_replay_session(track_csv, sample_ms=200):
    track = pd.read_csv(track_csv)
    required_cols = {"Date", "Driver", "LapNumber", "X", "Y", "Distance"}
    missing = required_cols.difference(track.columns)
    if missing:
        raise ValueError(
            f"telemetry.csv is missing required columns: {', '.join(sorted(missing))}"
        )

    track = track.dropna(subset=["Date", "Driver", "LapNumber", "X", "Y", "Distance"]).copy()
    track["Date"] = pd.to_datetime(track["Date"], errors="coerce")
    track["LapNumber"] = pd.to_numeric(track["LapNumber"], errors="coerce")
    track["Distance"] = pd.to_numeric(track["Distance"], errors="coerce")
    track["Speed"] = pd.to_numeric(track["Speed"], errors="coerce") if "Speed" in track.columns else None
    if "DistanceToDriverAhead" in track.columns:
        track["DistanceToDriverAhead"] = pd.to_numeric(track["DistanceToDriverAhead"], errors="coerce")
    track = track.dropna(subset=["Date", "LapNumber", "Distance"])
    track = track.sort_values(["Driver", "Date"])
    if "Compound" in track.columns:
        track["Compound"] = track.groupby("Driver")["Compound"].ffill().bfill()
    if "TyreLife" in track.columns:
        track["TyreLife"] = track.groupby("Driver")["TyreLife"].ffill()
    track = track.sort_values(["Date", "Driver"])

    start_ts = track["Date"].min()
    track["ReplaySeconds"] = (track["Date"] - start_ts).dt.total_seconds()
    track["Bucket"] = (track["ReplaySeconds"] * 1000 // sample_ms).astype(int)

    sampled = (
        track.groupby(["Driver", "Bucket"], as_index=False)
        .last()
        .sort_values(["Driver", "ReplaySeconds"])
    )

    session_info = {}
    first_row = track.iloc[0]
    for key in (
        "Year",
        "EventName",
        "SessionName",
        "SessionCode",
        "SessionPart",
        "SessionDate",
        "LapLengthEstimate",
    ):
        if key in track.columns:
            value = first_row.get(key)
            session_info[key] = None if pd.isna(value) else value

    classification = {}
    classification_cols = [
        col
        for col in (
            "Driver",
            "Team",
            "OfficialPosition",
            "GridPosition",
            "BroadcastName",
            "FullName",
            "Q1Time",
            "Q2Time",
            "Q3Time",
            "ClassificationStatus",
        )
        if col in track.columns
    ]
    if "OfficialPosition" in track.columns:
        classified = (
            track[classification_cols]
            .drop_duplicates(subset=["Driver"], keep="last")
        )
        for row in classified.itertuples(index=False):
            classification[row.Driver] = {
                "team": getattr(row, "Team", None),
                "official_position": getattr(row, "OfficialPosition", None),
                "grid_position": getattr(row, "GridPosition", None),
                "broadcast_name": getattr(row, "BroadcastName", None),
                "full_name": getattr(row, "FullName", None),
                "q1_time": getattr(row, "Q1Time", None),
                "q2_time": getattr(row, "Q2Time", None),
                "q3_time": getattr(row, "Q3Time", None),
                "status": getattr(row, "ClassificationStatus", None),
            }

    driver_samples = {}
    for driver, group in sampled.groupby("Driver", sort=False):
        driver_samples[driver] = [
            {
                "t": float(row.ReplaySeconds),
                "x": float(row.X),
                "y": float(row.Y),
                "lap": int(row.LapNumber) if pd.notna(row.LapNumber) else None,
                "distance": float(row.Distance) if pd.notna(row.Distance) else None,
                "speed": float(row.Speed) if pd.notna(row.Speed) else None,
                "gap_ahead_m": (
                    float(row.DistanceToDriverAhead)
                    if "DistanceToDriverAhead" in group.columns and pd.notna(row.DistanceToDriverAhead)
                    else None
                ),
                "session_part": getattr(row, "SessionPart", None) if "SessionPart" in group.columns else None,
                "team": classification.get(driver, {}).get("team"),
                "official_position": classification.get(driver, {}).get("official_position"),
                "compound": (str(getattr(row, "Compound", None)) if "Compound" in group.columns and pd.notna(getattr(row, "Compound", None)) else None),
                "tyre_life": (int(getattr(row, "TyreLife", None)) if "TyreLife" in group.columns and pd.notna(getattr(row, "TyreLife", None)) else None),
            }
            for row in group.itertuples(index=False)
        ]

    # Annotate each sample with lapStartT: the first replay-second at which
    # the driver began that lap number.  Used for tie-breaking in the leaderboard
    # sort: two drivers on lap N → whoever started lap N first is further ahead.
    for driver, samples in driver_samples.items():
        lap_first_t: dict = {}
        for s in samples:
            lap = s.get("lap")
            if lap is not None and lap not in lap_first_t:
                lap_first_t[lap] = s["t"]
        for s in samples:
            s["lapStartT"] = lap_first_t.get(s.get("lap"), s["t"])

    # ── Race control timeline: flag/SC glow states + ALL events with detail ──
    flag_events = []
    rc_events = []
    # Map car number -> 3-letter code so race-control messages can name drivers
    _num_to_code = {}
    if "DriverNumber" in track.columns:
        try:
            _pairs = (track.dropna(subset=["DriverNumber", "Driver"])
                           .drop_duplicates("DriverNumber")[["DriverNumber", "Driver"]])
            for _n, _c in _pairs.values:
                _num_to_code[str(int(float(_n)))] = str(_c)
        except Exception:
            _num_to_code = {}
    _rc_path = Path(track_csv).parent / "race_control.csv"
    if _rc_path.exists():
        try:
            _rc = pd.read_csv(_rc_path)
            _rc["_dt"] = pd.to_datetime(_rc["Time"], errors="coerce")
            _rc = _rc.dropna(subset=["_dt"]).sort_values("_dt")
            for _, _row in _rc.iterrows():
                _t = (_row["_dt"] - start_ts).total_seconds()
                _cat = str(_row.get("Category", "")).strip()
                _flag = str(_row.get("Flag", "")).upper().strip() if pd.notna(_row.get("Flag")) else ""
                _status = str(_row.get("Status", "")).upper().strip() if pd.notna(_row.get("Status")) else ""
                _msg = str(_row.get("Message", "")).strip() if pd.notna(_row.get("Message")) else ""
                _msg_up = _msg.upper()
                # resolve driver name from racing number
                _drv = ""
                _rn = _row.get("RacingNumber")
                if pd.notna(_rn):
                    try:
                        _drv = _num_to_code.get(str(int(float(_rn))), "")
                    except Exception:
                        _drv = ""
                try:
                    _lap = int(_row.get("Lap")) if pd.notna(_row.get("Lap")) else None
                except Exception:
                    _lap = None
                # Flag/SC state drives the persistent circuit glow
                _state = None
                if _cat == "SafetyCar":
                    if "DEPLOYED" in _status:
                        _state = "VSC" if "VIRTUAL" in _msg_up else "SafetyCar"
                    elif "ENDING" in _status:
                        _state = "VSCEnding" if "VIRTUAL" in _msg_up else "SCEnding"
                elif _cat == "Flag":
                    if _flag in ("RED",):
                        _state = "Red"
                    elif _flag in ("YELLOW", "DOUBLE YELLOW"):
                        _state = "Yellow"
                    elif _flag in ("CHEQUERED",):
                        _state = "Checkered"
                    elif _flag in ("GREEN", "CLEAR"):
                        _state = "Clear"
                if _state:
                    flag_events.append({"t": float(_t), "state": _state, "message": _msg[:80]})
                # Every event (with detail + driver) feeds the race-control ticker
                if _msg or _flag or _cat:
                    rc_events.append({
                        "t": float(_t), "cat": _cat, "flag": _flag,
                        "status": _status, "msg": _msg[:150], "driver": _drv, "lap": _lap,
                    })
        except Exception:
            pass

    meta = {
        "duration_seconds": float(sampled["ReplaySeconds"].max()),
        "sample_ms": int(sample_ms),
        "drivers": sorted(driver_samples.keys()),
        "session_info": session_info,
        "classification": classification,
        "flag_events": sorted(flag_events, key=lambda e: e["t"]),
        "rc_events": sorted(rc_events, key=lambda e: e["t"]),
    }

    return driver_samples, meta


@st.cache_data(show_spinner=False)
def load_qualifying_summary(track_csv):
    track = pd.read_csv(track_csv)
    required_cols = {"Driver", "Team", "OfficialPosition", "Q1Time", "Q2Time", "Q3Time"}
    if not required_cols.issubset(track.columns):
        return None

    always_cols = ["Driver", "Team", "OfficialPosition", "Q1Time", "Q2Time", "Q3Time"]
    optional_cols = ["BroadcastName", "FullName", "ClassificationStatus"]
    select_cols = always_cols + [c for c in optional_cols if c in track.columns]

    summary = (
        track[select_cols]
        .drop_duplicates(subset=["Driver"], keep="last")
        .copy()
    )
    for col in optional_cols:
        if col not in summary.columns:
            summary[col] = None

    if summary.empty:
        return None

    summary["OfficialPosition"] = pd.to_numeric(summary["OfficialPosition"], errors="coerce")
    summary = summary.sort_values(["OfficialPosition", "Driver"], na_position="last").reset_index(drop=True)

    def elimination_stage(row):
        q2 = row.get("Q2Time")
        q3 = row.get("Q3Time")
        if pd.notna(q3) and q3 not in ("", "None"):
            return "Q3"
        if pd.notna(q2) and q2 not in ("", "None"):
            return "Q2"
        return "Q1"

    summary["EliminatedIn"] = summary.apply(elimination_stage, axis=1)
    summary["Position"] = summary["OfficialPosition"]
    summary["BestQ"] = summary["Q3Time"].fillna(summary["Q2Time"]).fillna(summary["Q1Time"])

    eliminated = {
        "Q1": summary[summary["EliminatedIn"] == "Q1"]["Driver"].tolist(),
        "Q2": summary[summary["EliminatedIn"] == "Q2"]["Driver"].tolist(),
        "Q3": summary[summary["EliminatedIn"] == "Q3"]["Driver"].tolist(),
    }

    return {
        "table": summary,
        "eliminated": eliminated,
    }


def format_session_time(value):
    seconds = parse_seconds(value)
    if seconds is None:
        return None
    minutes = int(seconds // 60)
    remainder = seconds - (minutes * 60)
    return f"{minutes}:{remainder:06.3f}"


def render_qualifying_breakdown(summary, phase="All"):
    table = summary["table"].copy()
    for col in ("Q1Time", "Q2Time", "Q3Time", "BestQ"):
        if col in table.columns:
            table[col] = table[col].apply(format_session_time)

    st.subheader("Qualifying Breakdown")

    if phase == "Q1":
        eliminated = summary["eliminated"]["Q1"]
        st.markdown(f"**Eliminated in Q1**  \n{', '.join(eliminated) or 'None'}")
        phase_df = table[table["Q1Time"].notna()].copy()
        phase_df = phase_df.sort_values(["Q1Time", "Driver"], na_position="last")
        phase_df.insert(0, "Q1 Rank", range(1, len(phase_df) + 1))
        st.dataframe(
            phase_df[["Q1 Rank", "Driver", "Team", "Q1Time", "EliminatedIn"]],
            use_container_width=True,
            hide_index=True,
        )
        return

    if phase == "Q2":
        eliminated = summary["eliminated"]["Q2"]
        st.markdown(f"**Eliminated in Q2**  \n{', '.join(eliminated) or 'None'}")
        phase_df = table[table["Q2Time"].notna()].copy()
        phase_df = phase_df.sort_values(["Q2Time", "Driver"], na_position="last")
        phase_df.insert(0, "Q2 Rank", range(1, len(phase_df) + 1))
        st.dataframe(
            phase_df[["Q2 Rank", "Driver", "Team", "Q1Time", "Q2Time", "EliminatedIn"]],
            use_container_width=True,
            hide_index=True,
        )
        return

    if phase == "Q3":
        runners = summary["eliminated"]["Q3"]
        st.markdown(f"**Q3 Order**  \n{', '.join(runners) or 'None'}")
        phase_df = table[table["Q3Time"].notna()].copy()
        phase_df = phase_df.sort_values(["Q3Time", "Driver"], na_position="last")
        phase_df.insert(0, "Q3 Rank", range(1, len(phase_df) + 1))
        st.dataframe(
            phase_df[["Q3 Rank", "Driver", "Team", "Q1Time", "Q2Time", "Q3Time"]],
            use_container_width=True,
            hide_index=True,
        )
        return

    elim_cols = st.columns(3)
    elim_cols[0].markdown(
        f"**Eliminated in Q1**  \n{', '.join(summary['eliminated']['Q1']) or 'None'}"
    )
    elim_cols[1].markdown(
        f"**Eliminated in Q2**  \n{', '.join(summary['eliminated']['Q2']) or 'None'}"
    )
    elim_cols[2].markdown(
        f"**Q3 runners**  \n{', '.join(summary['eliminated']['Q3']) or 'None'}"
    )
    st.dataframe(
        table[
            [
                "Position",
                "Driver",
                "Team",
                "Q1Time",
                "Q2Time",
                "Q3Time",
                "BestQ",
                "EliminatedIn",
            ]
        ],
        width="stretch",
        hide_index=True,
    )


def filter_replay_session(replay_samples, replay_meta, selected_part):
    if selected_part == "All":
        return replay_samples, replay_meta

    # Find the global earliest timestamp for this part across ALL drivers so that
    # inter-driver timing relationships are preserved during replay.
    global_start_t = None
    for samples in replay_samples.values():
        for s in samples:
            if s.get("session_part") == selected_part:
                if global_start_t is None or s["t"] < global_start_t:
                    global_start_t = s["t"]
                break

    if global_start_t is None:
        empty_meta = dict(replay_meta, duration_seconds=0.0, selected_part=selected_part)
        return {}, empty_meta

    filtered_samples = {}
    max_t = None

    for driver, samples in replay_samples.items():
        part_samples = [s for s in samples if s.get("session_part") == selected_part]
        if not part_samples:
            continue
        normalized = []
        for sample in part_samples:
            sample_copy = dict(sample)
            sample_copy["t"] = float(sample["t"] - global_start_t)
            normalized.append(sample_copy)
        filtered_samples[driver] = normalized
        last_t = normalized[-1]["t"]
        max_t = last_t if max_t is None else max(max_t, last_t)

    filtered_meta = dict(replay_meta)
    filtered_meta["duration_seconds"] = float(max_t or 0.0)
    filtered_meta["selected_part"] = selected_part
    return filtered_samples, filtered_meta


@st.cache_data(show_spinner=False)
def load_reference_profiles(track_csv):
    track = pd.read_csv(track_csv)
    required_cols = {"Driver", "LapNumber", "Distance", "Time", "Speed"}
    missing = required_cols.difference(track.columns)
    if missing:
        return {}

    track = track.dropna(subset=["Driver", "LapNumber", "Distance", "Time"]).copy()
    track["LapNumber"] = pd.to_numeric(track["LapNumber"], errors="coerce")
    track["Distance"] = pd.to_numeric(track["Distance"], errors="coerce")
    track["Speed"] = pd.to_numeric(track["Speed"], errors="coerce")
    track["TimeSeconds"] = track["Time"].apply(parse_seconds)
    track = track.dropna(subset=["LapNumber", "Distance", "TimeSeconds"])

    lap_summary = (
        track.groupby(["Driver", "LapNumber"], as_index=False)
        .agg(
            lap_time=("TimeSeconds", "max"),
            lap_distance=("Distance", "max"),
            point_count=("Distance", "size"),
        )
    )
    valid = lap_summary[(lap_summary["lap_distance"] > 1000) & (lap_summary["point_count"] > 20)].copy()
    if valid.empty:
        return {}

    chosen = (
        valid.sort_values(by=["Driver", "lap_time"], ascending=[True, True], na_position="last")
        .groupby("Driver", as_index=False)
        .first()
    )

    profiles = {}
    for row in chosen.itertuples(index=False):
        profile = track[
            (track["Driver"] == row.Driver)
            & (track["LapNumber"] == row.LapNumber)
        ][["TimeSeconds", "Distance", "Speed"]].copy()
        profile = (
            profile.dropna()
            .sort_values("TimeSeconds")
            .drop_duplicates(subset=["TimeSeconds"], keep="last")
            .reset_index(drop=True)
        )
        if profile.empty:
            continue
        profiles[row.Driver] = {
            "lap_time": float(row.lap_time),
            "lap_distance": float(row.lap_distance),
            "time_points": profile["TimeSeconds"].tolist(),
            "distance_points": profile["Distance"].tolist(),
            "speed_points": profile["Speed"].ffill().fillna(0).tolist(),
        }
    return profiles


@st.cache_data(show_spinner=False)
def load_session_header(track_csv):
    frame = pd.read_csv(track_csv, nrows=1)
    if frame.empty:
        return {}
    row = frame.iloc[0]
    return {
        key: (None if pd.isna(row.get(key)) else row.get(key))
        for key in ("Year", "EventName", "SessionName", "SessionCode", "SessionPart")
        if key in frame.columns
    }


@st.cache_data(show_spinner=False, ttl=120)
def load_aux_weather(track_csv):
    path = Path(track_csv).parent / "weather.csv"
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
        for col in ("AirTemp", "TrackTemp", "Humidity", "Pressure", "WindDirection", "WindSpeed"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df
    except Exception:
        return None

@st.cache_data(show_spinner=False, ttl=300)
def load_aux_lap_summary(track_csv):
    path = Path(track_csv).parent / "lap_summary.csv"
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
        for col in ("LapNumber", "LapTimeSeconds", "Sector1TimeSeconds",
                    "Sector2TimeSeconds", "Sector3TimeSeconds",
                    "SpeedI1", "SpeedI2", "SpeedFL", "SpeedST", "TyreLife"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df
    except Exception:
        return None

@st.cache_data(show_spinner=False, ttl=120)
def load_aux_race_control(track_csv):
    path = Path(track_csv).parent / "race_control.csv"
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_reference_data(track_csv):
    track = pd.read_csv(track_csv)

    required_cols = {"Driver", "LapNumber", "Distance", "X", "Y"}
    missing = required_cols.difference(track.columns)
    if missing:
        raise ValueError(
            f"telemetry.csv is missing required columns: {', '.join(sorted(missing))}"
        )

    track = track.dropna(subset=["Driver", "LapNumber", "Distance", "X", "Y"]).copy()
    track["LapNumber"] = pd.to_numeric(track["LapNumber"], errors="coerce")
    track["Distance"] = pd.to_numeric(track["Distance"], errors="coerce")
    track["TimeSeconds"] = track["Time"].apply(parse_seconds) if "Time" in track.columns else None
    track = track.dropna(subset=["LapNumber", "Distance"])

    lap_summary = (
        track.groupby(["Driver", "LapNumber"], as_index=False)
        .agg(
            lap_distance=("Distance", "max"),
            point_count=("Distance", "size"),
            lap_time=("TimeSeconds", "max"),
            team=("Team", "last"),
        )
    )

    valid_reference_laps = lap_summary[
        (lap_summary["lap_distance"] > 1000) & (lap_summary["point_count"] > 20)
    ].copy()

    if valid_reference_laps.empty:
        raise ValueError("No usable lap telemetry found in telemetry.csv")

    # Fastest valid lap per driver becomes the personal reference.
    per_driver_reference = (
        valid_reference_laps.sort_values(
            by=["Driver", "lap_time", "lap_distance"],
            ascending=[True, True, False],
            na_position="last",
        )
        .groupby("Driver", as_index=False)
        .first()
    )

    reference_lookup = {
        row["Driver"]: {
            "lap_number": int(row["LapNumber"]),
            "lap_time": float(row["lap_time"]) if pd.notna(row["lap_time"]) else None,
            "lap_distance": float(row["lap_distance"]),
            "team": row["team"],
        }
        for _, row in per_driver_reference.iterrows()
    }

    # Use a robust lap length estimate so a single corrupt/outlier lap does
    # not truncate or over-stretch the map.
    per_driver_max = valid_reference_laps.groupby("Driver")["lap_distance"].max()
    lap_length_estimate = float(per_driver_max.median())

    candidate_laps = valid_reference_laps.copy()
    candidate_laps["distance_delta"] = (candidate_laps["lap_distance"] - lap_length_estimate).abs()
    candidate_laps = candidate_laps[
        (candidate_laps["lap_distance"] >= lap_length_estimate * 0.9)
        & (candidate_laps["lap_distance"] <= lap_length_estimate * 1.1)
        & (candidate_laps["point_count"] >= 40)
    ].sort_values(
        by=["point_count", "distance_delta", "lap_distance"],
        ascending=[False, True, False],
    )

    if candidate_laps.empty:
        candidate_laps = valid_reference_laps.assign(
            distance_delta=(valid_reference_laps["lap_distance"] - lap_length_estimate).abs()
        ).sort_values(
            by=["point_count", "distance_delta", "lap_distance"],
            ascending=[False, True, False],
        )

    track_reference_row = candidate_laps.iloc[0]
    reference_track = track[
        (track["Driver"] == track_reference_row["Driver"])
        & (track["LapNumber"] == track_reference_row["LapNumber"])
    ][["Distance", "X", "Y"]].copy()
    reference_track["Distance"] = pd.to_numeric(reference_track["Distance"], errors="coerce")
    reference_track = reference_track.dropna(subset=["Distance"])
    reference_track.loc[reference_track["Distance"] < 0, "Distance"] += lap_length_estimate
    reference_track = (
        reference_track[reference_track["Distance"].between(0, lap_length_estimate * 1.02)]
        .sort_values("Distance")
        .drop_duplicates(subset=["Distance"], keep="last")
        .reset_index(drop=True)
    )

    return reference_track, reference_lookup


def extract_timing_state(lines, reference_lookup):
    drivers = {}
    latest_event_ts = None
    driver_identity = {}
    session_meta = {}

    def merge_driver_state(target, source):
        for key, value in source.items():
            if key == "driver":
                continue
            if key == "sector_times" and value:
                target[key] = value
                continue
            if target.get(key) in (None, "", {}) and value not in (None, "", {}):
                target[key] = value

    def ensure_driver(driver_key, racing_number=None):
        identity = driver_identity.get(str(racing_number)) or driver_identity.get(str(driver_key)) or {}
        resolved_key = identity.get("Tla") or identity.get("Abbreviation") or driver_key
        raw_key = str(driver_key)

        if resolved_key != raw_key and raw_key in drivers:
            if resolved_key not in drivers:
                drivers[resolved_key] = dict(drivers[raw_key])
                drivers[resolved_key]["driver"] = resolved_key
            else:
                merge_driver_state(drivers[resolved_key], drivers[raw_key])
            drivers.pop(raw_key, None)

        if resolved_key not in drivers:
            reference = reference_lookup.get(resolved_key, {})
            drivers[resolved_key] = {
                "driver": resolved_key,
                "racing_number": racing_number,
                "position": None,
                "lap": None,
                "last_lap_time": None,
                "best_lap_time": None,
                "lap_start_ts": None,
                "latest_event_ts": None,
                "sector_times": {},
                "segment_status": {},
                "tyre": None,
                "live_distance": None,
                "live_progress": None,
                "estimated_lap_time": None,
                "reference_lap_time": reference.get("lap_time"),
                "reference_lap_number": reference.get("lap_number"),
                "team": reference.get("team"),
                "source": "timing",
                "gap_to_ahead_live": None,
                "gap_to_leader_live": None,
                "gap_to_ahead_live_seconds": None,
                "gap_to_leader_live_seconds": None,
                "display_name": identity.get("BroadcastName") or identity.get("FullName"),
            }
        elif racing_number and not drivers[resolved_key].get("racing_number"):
            drivers[resolved_key]["racing_number"] = racing_number

        return drivers[resolved_key]

    for raw_line in lines:
        raw_line = raw_line.strip()
        if not raw_line:
            continue

        msg = safe_json_loads(raw_line)
        if msg is None:
            continue

        category = None
        data = None
        event_ts = None

        if isinstance(msg, list):
            if len(msg) >= 2:
                category = msg[0]
                data = normalize_payload(msg[1])
            if len(msg) >= 3:
                event_ts = parse_event_ts(msg[2])
        elif isinstance(msg, dict):
            category = msg.get("Category") or msg.get("category")
            data = normalize_payload(msg.get("Data") or msg.get("data") or msg)
            event_ts = msg.get("Timestamp") or msg.get("timestamp")
            event_ts = parse_event_ts(event_ts)

        if category is None or not isinstance(data, dict):
            continue

        if event_ts is not None:
            latest_event_ts = max(latest_event_ts or event_ts, event_ts)

        if category == "DriverList" and isinstance(data, dict):
            for racing_number, info in data.items():
                if isinstance(info, dict):
                    existing = driver_identity.get(str(racing_number), {})
                    merged = dict(existing)
                    merged.update(info)
                    driver_identity[str(racing_number)] = merged
            continue

        if category == "SessionInfo" and isinstance(data, dict):
            start_date = data.get("StartDate")
            parsed_year = None
            if start_date:
                parsed_year = str(start_date)[:4]
            session_meta = {
                "year": parsed_year,
                "meeting_name": data.get("Meeting", {}).get("Name") if isinstance(data.get("Meeting"), dict) else None,
                "session_name": data.get("Name"),
                "session_type": data.get("Type"),
                "start_date": start_date,
                "qualifying_part": None,
                "session_status": None,
                "phase_label": None,
                "elimination_phase": None,
                "next_phase": None,
            }
            continue

        if category == "SessionData" and isinstance(data, dict):
            latest_part = None
            latest_part_ts = None
            for item in data.get("Series", []) or []:
                if not isinstance(item, dict):
                    continue
                part = item.get("QualifyingPart")
                if part is None:
                    continue
                item_ts = parse_event_ts(item.get("Utc"))
                if latest_part_ts is None or (item_ts is not None and item_ts >= latest_part_ts):
                    latest_part = part
                    latest_part_ts = item_ts

            latest_session_status = None
            latest_session_status_ts = None
            for item in data.get("StatusSeries", []) or []:
                if not isinstance(item, dict):
                    continue
                status = item.get("SessionStatus")
                if status is None:
                    continue
                item_ts = parse_event_ts(item.get("Utc"))
                if latest_session_status_ts is None or (item_ts is not None and item_ts >= latest_session_status_ts):
                    latest_session_status = status
                    latest_session_status_ts = item_ts

            if latest_part is not None:
                try:
                    session_meta["qualifying_part"] = int(latest_part)
                except Exception:
                    session_meta["qualifying_part"] = latest_part
            if latest_session_status:
                session_meta["session_status"] = latest_session_status

            part = session_meta.get("qualifying_part")
            status = str(session_meta.get("session_status") or "").strip().lower()
            if part == 1:
                if status == "finished":
                    session_meta["phase_label"] = "Q1 Complete"
                    session_meta["elimination_phase"] = "Q1"
                    session_meta["next_phase"] = "Q2"
                else:
                    session_meta["phase_label"] = "Q1"
            elif part == 2:
                if status == "finished":
                    session_meta["phase_label"] = "Q2 Complete"
                    session_meta["elimination_phase"] = "Q2"
                    session_meta["next_phase"] = "Q3"
                else:
                    session_meta["phase_label"] = "Q2"
                    session_meta["elimination_phase"] = "Q1"
            elif part == 3:
                if status == "finished":
                    session_meta["phase_label"] = "Q3 Complete"
                    session_meta["elimination_phase"] = "Q3"
                else:
                    session_meta["phase_label"] = "Q3"
                    session_meta["elimination_phase"] = "Q2"
            continue

        if category == "RaceControlMessages":
            messages = data.get("Messages", [])
            if isinstance(messages, dict):
                iterable = messages.values()
            elif isinstance(messages, list):
                iterable = messages
            else:
                iterable = []
            for item in iterable:
                if not isinstance(item, dict):
                    continue
                text = " ".join(
                    str(item.get(key) or "")
                    for key in ("Message", "Category", "Status")
                )
                upper = text.upper()
                if "Q2 WILL START" in upper or "START OF Q2 WILL BE DELAYED" in upper:
                    session_meta["phase_label"] = "Q1 Complete"
                    session_meta["elimination_phase"] = "Q1"
                    session_meta["next_phase"] = "Q2"
                elif "Q3 WILL START" in upper or "START OF Q3 WILL BE DELAYED" in upper:
                    session_meta["phase_label"] = "Q2 Complete"
                    session_meta["elimination_phase"] = "Q2"
                    session_meta["next_phase"] = "Q3"
                match = re.search(r"\b(Q1|Q2|Q3)\b", text)
                if match and session_meta.get("phase_label") is None:
                    session_meta["phase_label"] = match.group(1)
            continue

        if category == "WeatherData" and isinstance(data, dict):
            session_meta["weather"] = {
                "air_temp": data.get("AirTemp"),
                "track_temp": data.get("TrackTemp"),
                "humidity": data.get("Humidity"),
                "pressure": data.get("Pressure"),
                "wind_direction": data.get("WindDirection"),
                "wind_speed": data.get("WindSpeed"),
                "rainfall": bool(data.get("Rainfall", False)),
            }
            continue

        if category == "TrackStatus" and isinstance(data, dict):
            code = str(data.get("Status", ""))
            message = str(data.get("Message", ""))
            status_map = {
                "1": "AllClear", "2": "Yellow", "3": "SCDeployed",
                "4": "SafetyCar", "5": "Red", "6": "VSC", "7": "VSCEnding",
            }
            session_meta["track_status"] = status_map.get(code, code or "AllClear")
            session_meta["track_status_message"] = message
            continue

        if category == "TimingData":
            for racing_number, info in data.get("Lines", {}).items():
                identity = driver_identity.get(str(racing_number), {})
                driver = info.get("Tla") or identity.get("Tla") or racing_number
                state = ensure_driver(driver, racing_number=racing_number)
                state["team"] = identity.get("TeamName") or state.get("team")
                state["display_name"] = identity.get("BroadcastName") or state.get("display_name")

                if event_ts is not None:
                    state["latest_event_ts"] = event_ts

                if "Position" in info:
                    try:
                        state["position"] = int(info["Position"])
                    except Exception:
                        state["position"] = info["Position"]

                if "NumberOfLaps" in info:
                    try:
                        new_lap = int(float(info["NumberOfLaps"]))
                        old_lap = state.get("lap")

                        if old_lap is None:
                            state["lap"] = new_lap
                            state["lap_start_ts"] = event_ts
                            state["segment_status"] = {}
                        elif new_lap != old_lap:
                            state["lap"] = new_lap
                            state["lap_start_ts"] = event_ts
                            state["live_distance"] = None
                            state["live_progress"] = None
                            state["estimated_lap_time"] = None
                            state["segment_status"] = {}
                    except Exception:
                        pass

                if "LastLapTime" in info:
                    lap_time = parse_lap_time(info["LastLapTime"])
                    if lap_time is not None:
                        state["last_lap_time"] = lap_time

                if "BestLapTime" in info:
                    best_info = info["BestLapTime"]
                    best_lap_time = parse_lap_time(best_info)
                    if best_lap_time is not None:
                        state["best_lap_time"] = best_lap_time

                if "IntervalToPositionAhead" in info:
                    state["gap_to_ahead_live"] = parse_gap_text(info["IntervalToPositionAhead"])
                    state["gap_to_ahead_live_seconds"] = parse_gap_seconds(info["IntervalToPositionAhead"])

                if "GapToLeader" in info:
                    state["gap_to_leader_live"] = parse_gap_text(info["GapToLeader"])
                    state["gap_to_leader_live_seconds"] = parse_gap_seconds(info["GapToLeader"])

                sectors = info.get("Sectors")
                if isinstance(sectors, list):
                    parsed_sectors = {}
                    for idx, sector in enumerate(sectors, start=1):
                        sector_time = parse_lap_time(sector)
                        if sector_time is not None:
                            parsed_sectors[idx] = sector_time
                    if parsed_sectors:
                        state["sector_times"] = parsed_sectors
                elif isinstance(sectors, dict):
                    parsed_sectors = dict(state.get("sector_times") or {})
                    segment_status = dict(state.get("segment_status") or {})
                    for sector_key, sector_info in sectors.items():
                        try:
                            sector_idx = int(sector_key) + 1
                        except Exception:
                            try:
                                sector_idx = int(sector_key)
                            except Exception:
                                continue
                        if not isinstance(sector_info, dict):
                            continue
                        sector_time = parse_lap_time(sector_info.get("Value"))
                        if sector_time is not None:
                            parsed_sectors[sector_idx] = sector_time
                        segments = sector_info.get("Segments")
                        if isinstance(segments, dict):
                            merged_segments = dict(segment_status.get(sector_idx) or {})
                            for segment_key, segment_info in segments.items():
                                if isinstance(segment_info, dict):
                                    merged_segments[str(segment_key)] = segment_info.get("Status", 0)
                                else:
                                    merged_segments[str(segment_key)] = segment_info
                            if merged_segments:
                                segment_status[sector_idx] = merged_segments
                    if parsed_sectors:
                        state["sector_times"] = parsed_sectors
                    if segment_status:
                        state["segment_status"] = segment_status

        elif category == "TimingAppData":
            for racing_number, info in data.get("Lines", {}).items():
                matched_driver = None
                for driver_key, state in drivers.items():
                    if str(state.get("racing_number")) == str(racing_number):
                        matched_driver = driver_key
                        break

                identity = driver_identity.get(str(racing_number), {})
                driver = matched_driver or info.get("Tla") or identity.get("Tla") or racing_number
                state = ensure_driver(driver, racing_number=racing_number)
                state["team"] = identity.get("TeamName") or state.get("team")
                state["display_name"] = identity.get("BroadcastName") or state.get("display_name")

                stints = info.get("Stints", [])
                if isinstance(stints, list) and stints:
                    latest_stint = stints[-1]
                    compound = latest_stint.get("Compound")
                    if compound:
                        state["tyre"] = compound

        elif category == "CarData":
            for racing_number, info in data.get("Lines", {}).items():
                matched_driver = None
                for driver_key, state in drivers.items():
                    if str(state.get("racing_number")) == str(racing_number):
                        matched_driver = driver_key
                        break
                identity = driver_identity.get(str(racing_number), {})
                driver = matched_driver or info.get("Tla") or identity.get("Tla") or racing_number
                state = ensure_driver(driver, racing_number=racing_number)
                if info.get("Speed") is not None:
                    state["live_speed"] = float(info["Speed"])
                if info.get("Throttle") is not None:
                    state["throttle"] = float(info["Throttle"])
                if info.get("Brake") is not None:
                    state["brake"] = float(info["Brake"])
                if info.get("RPM") is not None:
                    state["rpm"] = float(info["RPM"])
                if info.get("Gear") is not None:
                    state["gear"] = int(info["Gear"])
                if info.get("DRS") is not None:
                    state["drs"] = int(info["DRS"])

        elif category == "PositionEstimate":
            for driver, info in data.get("Lines", {}).items():
                state = ensure_driver(driver, racing_number=info.get("RacingNumber"))
                state["source"] = "telemetry-replay"
                state["team"] = info.get("Team") or state.get("team")

                if event_ts is not None:
                    state["latest_event_ts"] = event_ts

                for key, field in (
                    ("Distance", "live_distance"),
                    ("Progress", "live_progress"),
                    ("Elapsed", "elapsed_lap_time"),
                    ("ReferenceLapTime", "reference_lap_time"),
                ):
                    value = info.get(key)
                    try:
                        if value is not None:
                            state[field] = float(value)
                    except Exception:
                        pass

                for key, field in (
                    ("Position", "position"),
                    ("LapNumber", "lap"),
                ):
                    value = info.get(key)
                    try:
                        if value is not None:
                            state[field] = int(value)
                    except Exception:
                        pass

                if info.get("LastLapTime") is not None:
                    last_lap = parse_lap_time(info.get("LastLapTime"))
                    if last_lap is not None:
                        state["last_lap_time"] = last_lap

                if info.get("Tyre"):
                    state["tyre"] = info.get("Tyre")

                # --- Enriched fields emitted by the enhanced replay engine ---
                # Speed / throttle / brake / gear / DRS (also in CarData, but
                # pick them up here too so replay mode works without CarData)
                for _key, _field in (
                    ("Speed", "live_speed"),
                    ("Throttle", "throttle"),
                    ("Brake", "brake"),
                    ("RPM", "rpm"),
                    ("Gear", "gear"),
                    ("DRS", "drs"),
                ):
                    _val = info.get(_key)
                    if _val is not None:
                        try:
                            state[_field] = float(_val)
                        except (TypeError, ValueError):
                            pass

                if info.get("Compound"):
                    state["tyre"] = str(info["Compound"])
                _tl = info.get("TyreLife")
                if _tl is not None:
                    try:
                        state["tyre_life"] = int(float(_tl))
                    except (TypeError, ValueError):
                        pass
                _dta = info.get("DistanceToDriverAhead")
                if _dta is not None:
                    try:
                        state["dist_to_ahead_m"] = float(_dta)
                    except (TypeError, ValueError):
                        pass

                if event_ts is not None and state.get("elapsed_lap_time") is not None:
                    state["lap_start_ts"] = event_ts - state["elapsed_lap_time"]

                progress = state.get("live_progress")
                elapsed = state.get("elapsed_lap_time")
                if progress and elapsed and progress > 0:
                    state["estimated_lap_time"] = elapsed / progress

    for raw_key in list(drivers.keys()):
        if not str(raw_key).isdigit():
            continue
        identity = driver_identity.get(str(raw_key), {})
        resolved_key = identity.get("Tla") or identity.get("Abbreviation")
        if not resolved_key or resolved_key == raw_key:
            continue
        if resolved_key not in drivers:
            drivers[resolved_key] = dict(drivers[raw_key])
            drivers[resolved_key]["driver"] = resolved_key
        else:
            merge_driver_state(drivers[resolved_key], drivers[raw_key])
        drivers.pop(raw_key, None)

    return drivers, latest_event_ts, session_meta


def compute_progress(driver_state, latest_event_ts):
    live_progress = driver_state.get("live_progress")
    if live_progress is not None:
        progress = float(live_progress)
        if progress > 0:
            return max(0.0, min(progress, 1.0))

    segment_status = driver_state.get("segment_status") or {}
    if isinstance(segment_status, dict) and segment_status:
        total_segments = 0
        completed_segments = 0
        for _, segments in sorted(segment_status.items()):
            if not isinstance(segments, dict) or not segments:
                continue
            numeric_keys = []
            for key in segments:
                try:
                    numeric_keys.append(int(key))
                except Exception:
                    pass
            if numeric_keys:
                total_segments += max(numeric_keys) + 1
            else:
                total_segments += len(segments)
            completed_segments += sum(
                1 for value in segments.values() if value not in (None, 0, "0", "")
            )
        if total_segments > 0 and completed_segments > 0:
            return max(0.0, min(completed_segments / total_segments, 1.0))

    lap_start_ts = driver_state.get("lap_start_ts")
    reference_lap_time = driver_state.get("reference_lap_time") or driver_state.get("last_lap_time")

    if lap_start_ts is None or not reference_lap_time:
        return None

    current_ts = latest_event_ts if latest_event_ts is not None else time.time()
    elapsed = current_ts - lap_start_ts

    if elapsed < 0:
        return None

    progress = elapsed / reference_lap_time
    return max(0.0, min(progress, 1.0))


def interpolate_profile_distance(profile, normalized_progress):
    if not profile:
        return None

    lap_time = profile.get("lap_time")
    time_points = profile.get("time_points") or []
    distance_points = profile.get("distance_points") or []
    if not lap_time or not time_points or not distance_points:
        return None

    target_time = max(0.0, min(1.0, normalized_progress)) * lap_time

    if target_time <= time_points[0]:
        return float(distance_points[0])
    if target_time >= time_points[-1]:
        return float(distance_points[-1])

    low = 0
    high = len(time_points) - 1
    while low <= high:
        mid = (low + high) // 2
        if time_points[mid] < target_time:
            low = mid + 1
        else:
            high = mid - 1

    idx = min(low, len(time_points) - 1)
    prev_idx = max(0, idx - 1)
    t0 = float(time_points[prev_idx])
    t1 = float(time_points[idx])
    d0 = float(distance_points[prev_idx])
    d1 = float(distance_points[idx])
    span = max(0.001, t1 - t0)
    alpha = max(0.0, min(1.0, (target_time - t0) / span))
    return d0 + ((d1 - d0) * alpha)


def interpolate_profile_speed(profile, normalized_progress):
    if not profile:
        return None

    lap_time = profile.get("lap_time")
    time_points = profile.get("time_points") or []
    speed_points = profile.get("speed_points") or []
    if not lap_time or not time_points or not speed_points:
        return None

    target_time = max(0.0, min(1.0, normalized_progress)) * lap_time

    if target_time <= time_points[0]:
        return float(speed_points[0])
    if target_time >= time_points[-1]:
        return float(speed_points[-1])

    low = 0
    high = len(time_points) - 1
    while low <= high:
        mid = (low + high) // 2
        if time_points[mid] < target_time:
            low = mid + 1
        else:
            high = mid - 1

    idx = min(low, len(time_points) - 1)
    prev_idx = max(0, idx - 1)
    t0 = float(time_points[prev_idx])
    t1 = float(time_points[idx])
    s0 = float(speed_points[prev_idx])
    s1 = float(speed_points[idx])
    span = max(0.001, t1 - t0)
    alpha = max(0.0, min(1.0, (target_time - t0) / span))
    return s0 + ((s1 - s0) * alpha)


def estimate_live_distance(driver, driver_state, latest_event_ts, reference_profiles, lap_distance):
    live_distance = driver_state.get("live_distance")
    if live_distance is not None and float(live_distance) > 0:
        return float(driver_state["live_distance"])

    progress = compute_progress(driver_state, latest_event_ts)
    if progress is None:
        return None

    profile = reference_profiles.get(driver)
    profile_distance = interpolate_profile_distance(profile, progress)
    if profile_distance is not None:
        return profile_distance

    return progress * lap_distance


def estimate_live_speed(driver, driver_state, latest_event_ts, reference_profiles):
    progress = compute_progress(driver_state, latest_event_ts)
    if progress is None:
        return None
    profile = reference_profiles.get(driver)
    speed = interpolate_profile_speed(profile, progress)
    if speed is not None:
        return speed
    return None


def estimate_classification_distance(driver_state, lap_distance):
    lap = driver_state.get("lap") or 0
    gap_leader_s = driver_state.get("gap_to_leader_live_seconds")
    pace_seconds = (
        driver_state.get("last_lap_time")
        or driver_state.get("reference_lap_time")
        or driver_state.get("estimated_lap_time")
    )

    if gap_leader_s is not None and gap_leader_s > 0 and pace_seconds and pace_seconds > 0 and lap_distance > 0:
        meters_per_second = lap_distance / pace_seconds
        trailing_distance = max(0.0, gap_leader_s * meters_per_second)
        within_lap = max(0.0, lap_distance - trailing_distance)
        return (lap * lap_distance) + within_lap

    position = driver_state.get("position")
    if position is not None:
        try:
            position = int(position)
            # Spread drivers evenly around the track based on position
            spacing = lap_distance / 20.0
            trailing = max(0, position - 1) * spacing
            within_lap = max(0.0, lap_distance - trailing)
            return (lap * lap_distance) + within_lap
        except Exception:
            return None

    return None


def distance_to_xy(track_df, distance):
    if distance is None or pd.isna(distance) or track_df.empty:
        return None, None

    idx = (track_df["Distance"] - float(distance)).abs().idxmin()
    row = track_df.loc[idx]
    return float(row["X"]), float(row["Y"])


def get_driver_color(driver):
    return DRIVER_COLORS.get(driver, "#ffffff")


def build_driver_table_rows(driver_points, lap_distance):
    # Sort key: official position takes priority when available (lower pos number = better).
    # Invert position so that P1 → large value and sorts first under reverse=True.
    # Fall back to rank_metric (lap * lap_distance + distance) for live racing where
    # official position may not yet reflect real-time order.
    def _sort_key(row):
        pos = row.get("position")
        try:
            if pos is not None:
                # official position available: P1 gets highest key value
                return (1, -int(pos), row["rank_metric"])
        except (TypeError, ValueError):
            pass
        return (0, row["rank_metric"], 0)

    sorted_points = sorted(driver_points, key=_sort_key, reverse=True)

    for idx, row in enumerate(sorted_points, start=1):
        row["Derived Position"] = idx

    for idx, row in enumerate(sorted_points):
        if idx == 0:
            row["Gap Ahead (m)"] = None
            row["Gap Ahead (s est)"] = None
            continue

        ahead = sorted_points[idx - 1]
        gap_m = max(0.0, ahead["rank_metric"] - row["rank_metric"])
        row["Gap Ahead (m)"] = gap_m

        reference_lap_time = row.get("Ref Lap")
        if reference_lap_time and lap_distance > 0:
            meters_per_second = lap_distance / reference_lap_time
            row["Gap Ahead (s est)"] = gap_m / meters_per_second if meters_per_second > 0 else None
        else:
            row["Gap Ahead (s est)"] = None

    return sorted_points


def determine_qualifying_cutoff(field_size, phase_label, elimination_phase):
    q1_survivors = 16 if field_size >= 22 else 15 if field_size >= 20 else max(field_size - 5, 0)
    phase_text = str(phase_label or "").upper()
    elimination_text = str(elimination_phase or "").upper()

    if phase_text in {"Q2", "Q1 COMPLETE"} or elimination_text == "Q1":
        return q1_survivors
    if phase_text in {"Q3", "Q2 COMPLETE", "Q3 COMPLETE"} or elimination_text in {"Q2", "Q3"}:
        return min(10, field_size)
    return None


def infer_live_qualifying_phase(states, latest_event_ts, session_meta):
    if latest_event_ts is None:
        return session_meta

    active_recent = []
    for driver, state in states.items():
        ts = state.get("latest_event_ts")
        pos = state.get("position")
        if ts is None or pos is None:
            continue
        try:
            pos = int(pos)
        except Exception:
            continue
        if latest_event_ts - ts <= 10:
            active_recent.append((driver, pos))

    active_positions = sorted({pos for _, pos in active_recent})
    active_count = len(active_positions)

    if active_count == 0:
        return session_meta

    inferred = dict(session_meta)
    status = str(session_meta.get("session_status") or "").strip().lower()

    if status == "started":
        if active_count <= 10 and max(active_positions) <= 10:
            inferred["qualifying_part"] = 3
            inferred["phase_label"] = "Q3"
            inferred["elimination_phase"] = "Q2"
            inferred["next_phase"] = None
        elif active_count <= 16 and max(active_positions) <= 16:
            inferred["qualifying_part"] = 2
            inferred["phase_label"] = "Q2"
            inferred["elimination_phase"] = "Q1"
            inferred["next_phase"] = "Q3"

    return inferred


def render_live_estimate(reference_track, driver_points, update_interval, session_label, reference_label, qualifying_payload=None, session_payload=None):
    track_payload = [
        {"x": float(row.X), "y": float(row.Y), "distance": float(row.Distance)}
        for row in reference_track.itertuples(index=False)
    ]

    driver_payload = [
        {
            "driver": row["driver"],
            "x": float(row["x"]),
            "y": float(row["y"]),
            "map_x": float(row["x"]),
            "map_y": float(row["y"]),
            "on_map": row.get("on_map", True),
            "color": row["color"],
            "position": row["position"],
            "lap": row["lap"],
            "team": row.get("Team"),
            "gap_sec": row.get("Gap Ahead (live sec)") if row.get("Gap Ahead (live sec)") is not None else row.get("Gap Ahead (s est)"),
            "gap_m": row.get("Gap Ahead (m)"),
            "speed": row.get("Speed"),
            "distance": row.get("distance"),
            "best_lap": row.get("Best Lap"),
        }
        for row in driver_points
    ]

    payload = {
        "track": track_payload,
        "drivers": driver_payload,
        "update_interval_ms": max(250, int(update_interval * 1000)),
        "session_label": session_label,
        "reference_label": reference_label,
        "qualifying": qualifying_payload,
        "session": session_payload or {},
    }

    html = f"""
    <div id="live-track-root" style="width:100%;height:650px;background:#FFFFFF;border-radius:6px;overflow:hidden;position:relative;color:#0A0A10;font-family:'Barlow',system-ui,sans-serif;box-shadow:0 0 0 1px rgba(225,6,0,0.10),0 4px 24px rgba(0,0,0,0.08);"></div>
    <script>
    const payload = {safe_json(payload)};
    const root = document.getElementById("live-track-root");
    const storageKey = "live_dash_positions_v3";
    function htmlEsc(s) {{ if (s == null) return ''; return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;'); }}
    function safeColor(c) {{ if (typeof c !== 'string') return '#888898'; return /^#[0-9a-fA-F]{{3,6}}$/.test(c) ? c : '#888898'; }}
    const width = root.clientWidth || 1200;
    const height = 2060;
    const mapHeight = 560;
    const leaderboardWidth = 320;
    const mapWidth = Math.max(320, width - leaderboardWidth);
    const pad = 40;
    const lapDistance = Math.max(...payload.track.map(p => p.distance || 0), 1);

    const sess = payload.session || {{}};
    const wx = sess.weather || null;
    const trackStatus = sess.track_status || 'AllClear';
    const statusColors = {{ AllClear:'#27ae60', Yellow:'#f39c12', SCDeployed:'#e67e22', SafetyCar:'#e67e22', Red:'#e74c3c', VSC:'#f1c40f', VSCEnding:'#f39c12' }};
    const statusLabels = {{ AllClear:'Track Clear', Yellow:'Yellow Flag', SCDeployed:'Safety Car', SafetyCar:'Safety Car', Red:'🔴 RED FLAG', VSC:'Virtual Safety Car', VSCEnding:'VSC Ending' }};
    const statusBg = statusColors[trackStatus] || '#555';
    const statusLabel = statusLabels[trackStatus] || trackStatus;
    const showBanner = trackStatus !== 'AllClear';
    const wxHtml = wx ? `<div style="display:flex;gap:18px;font-size:13px;color:#6B6B78;align-items:center;flex-wrap:wrap;padding:6px 0 0 0;">
      ${{wx.track_temp != null ? `<span>🌡 Track <b style="color:#0A0A10">${{parseFloat(wx.track_temp).toFixed(1)}}°C</b>` : ''}}
      ${{wx.air_temp != null ? ` Air <b style="color:#0A0A10">${{parseFloat(wx.air_temp).toFixed(1)}}°C</b></span>` : '</span>'}}
      ${{wx.humidity != null ? `<span>💧 <b style="color:#0A0A10">${{parseFloat(wx.humidity).toFixed(0)}}%</b></span>` : ''}}
      ${{wx.wind_speed != null ? `<span>💨 <b style="color:#0A0A10">${{parseFloat(wx.wind_speed).toFixed(1)}} m/s</b></span>` : ''}}
      ${{wx.rainfall ? `<span style="color:#0050CC;font-weight:700;">🌧 Rain</span>` : ''}}
    </div>` : '';

    root.innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between;padding:0 20px;height:56px;background:#FFFFFF;border-bottom:1px solid rgba(0,0,0,0.08);flex-shrink:0;box-shadow:0 1px 8px rgba(0,0,0,0.05);">
        <div style="display:flex;align-items:center;gap:14px;">
          <div style="width:3px;height:26px;background:#e10600;border-radius:1px;box-shadow:0 0 8px rgba(225,6,0,0.35);"></div>
          <div>
            <div style="font-size:9px;letter-spacing:0.2em;color:#e10600;font-weight:700;font-family:'Barlow Condensed',sans-serif;text-transform:uppercase;margin-bottom:1px;">F1 LIVE</div>
            <div style="font-size:18px;font-weight:900;letter-spacing:-0.01em;font-family:'Barlow',sans-serif;color:#0A0A10;">${{htmlEsc(payload.session_label)}}</div>
          </div>
        </div>
        <div style="font-size:12px;color:#6B6B78;font-family:'Barlow Condensed',sans-serif;font-weight:600;letter-spacing:0.06em;text-align:right;">${{wxHtml ? wxHtml : ''}}</div>
      </div>
      ${{showBanner ? `<div style="padding:5px 20px;background:${{statusBg}};font-size:12px;font-weight:800;letter-spacing:0.14em;text-align:center;font-family:'Barlow Condensed',sans-serif;">${{statusLabel}}</div>` : ''}}
      <div style="display:grid;grid-template-columns:1fr 320px;height:${{mapHeight}}px;">
        <div id="svg-wrap" style="overflow:hidden;position:relative;"></div>
        <div style="display:flex;flex-direction:column;border-left:1px solid rgba(0,0,0,0.08);background:#FFFFFF;overflow:hidden;box-shadow:-2px 0 12px rgba(0,0,0,0.04);">
          <div style="padding:8px 14px 7px 14px;font-size:8px;font-weight:700;letter-spacing:0.22em;color:#e10600;text-transform:uppercase;border-bottom:1px solid rgba(0,0,0,0.08);font-family:'Barlow Condensed',sans-serif;flex-shrink:0;background:linear-gradient(90deg,rgba(225,6,0,0.05) 0%,transparent 100%);">LIVE CLASSIFICATION</div>
          <div id="leaderboard" style="flex:1;overflow-y:auto;"></div>
        </div>
      </div>
      <div id="quali-section" style="padding:0;display:${{payload.qualifying ? 'block' : 'none'}};">
        <div style="padding:8px 14px;font-size:9px;font-weight:700;letter-spacing:0.18em;color:#888896;text-transform:uppercase;border-top:1px solid #2D2D3D;border-bottom:1px solid #2D2D3D;font-family:'Barlow Condensed',sans-serif;">
          <span id="quali-title"></span>
        </div>
        <div id="quali-board" style="display:grid;grid-template-columns:1fr 1fr;gap:0;"></div>
      </div>
    `;

    const svgWrap = document.getElementById("svg-wrap");
    const boardEl = document.getElementById("leaderboard");
    const boardTitleEl = {{ set textContent(v) {{}} }}; // no title element in live estimate layout — suppress null crash
    const qualiTitleEl = document.getElementById("quali-title");
    const qualiBoardEl = document.getElementById("quali-board");

    const xs = payload.track.map(p => p.x);
    const ys = payload.track.map(p => p.y);
    const minX = xs.length > 0 ? Math.min(...xs) : 0;
    const maxX = xs.length > 0 ? Math.max(...xs) : 1;
    const minY = ys.length > 0 ? Math.min(...ys) : 0;
    const maxY = ys.length > 0 ? Math.max(...ys) : 1;
    const trackWidth = Math.max(1, maxX - minX);
    const trackHeight = Math.max(1, maxY - minY);
    const scaleX = (mapWidth - pad * 2) / trackWidth;
    const scaleY = (mapHeight - pad * 2) / trackHeight;
    const scale = Math.min(scaleX, scaleY);
    const offsetX = (mapWidth - trackWidth * scale) / 2;
    const offsetY = (mapHeight - trackHeight * scale) / 2;

    function normalizeDistance(distance) {{
      if (distance == null || !isFinite(distance)) return 0;
      let wrapped = distance % lapDistance;
      if (wrapped < 0) wrapped += lapDistance;
      return wrapped;
    }}

    function project(point) {{
      const x = offsetX + (point.x - minX) * scale;
      const y = mapHeight - (offsetY + (point.y - minY) * scale);
      return {{ x, y }};
    }}

    function pointAtDistance(distance) {{
      const target = normalizeDistance(distance);
      let best = payload.track[0];
      let bestDelta = Math.abs((best.distance || 0) - target);
      for (const point of payload.track) {{
        const delta = Math.abs((point.distance || 0) - target);
        if (delta < bestDelta) {{
          best = point;
          bestDelta = delta;
        }}
      }}
      return project(best);
    }}

    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", `0 0 ${{width}} ${{mapHeight}}`);
    svg.setAttribute("width", "100%");
    svg.setAttribute("height", "100%");
    svg.setAttribute("style", "overflow: visible;");
    svgWrap.appendChild(svg);

    const trackPath = document.createElementNS(svgNS, "polyline");
    const trackPoints = payload.track.map(project).map(p => `${{p.x}},${{p.y}}`).join(" ");
    trackPath.setAttribute("points", trackPoints);
    trackPath.setAttribute("fill", "none");
    trackPath.setAttribute("stroke", "#CCCCDD");
    trackPath.setAttribute("stroke-width", "5");
    trackPath.setAttribute("stroke-linecap", "round");
    trackPath.setAttribute("stroke-linejoin", "round");
    svg.appendChild(trackPath);

    let previous = {{}};
    try {{
      previous = JSON.parse(localStorage.getItem(storageKey) || "{{}}");
    }} catch (e) {{
      previous = {{}};
    }}

    const nextState = {{}};

    function addDriver(driver) {{
      const g = document.createElementNS(svgNS, "g");
      // Use Python-supplied circuit coordinates when available (avoids distance re-lookup clustering)
      const projected = (driver.map_x != null && driver.map_y != null)
        ? project({{ x: driver.map_x, y: driver.map_y }})
        : pointAtDistance(driver.distance || 0);
      const priorState = previous[driver.driver] || {{
        x: projected.x,
        y: projected.y,
        distance: normalizeDistance(driver.distance || 0)
      }};
      nextState[driver.driver] = {{
        x: projected.x,
        y: projected.y,
        distance: normalizeDistance(driver.distance || 0)
      }};

      const halo = document.createElementNS(svgNS, "circle");
      halo.setAttribute("r", "16");
      halo.setAttribute("fill", driver.color);
      halo.setAttribute("opacity", "0.15");
      g.appendChild(halo);

      const circle = document.createElementNS(svgNS, "circle");
      circle.setAttribute("r", "9");
      circle.setAttribute("fill", driver.color);
      circle.setAttribute("stroke", "rgba(0,0,0,0.18)");
      circle.setAttribute("stroke-width", "1.5");
      g.appendChild(circle);

      const labelBg = document.createElementNS(svgNS, "rect");
      labelBg.setAttribute("x", "-14"); labelBg.setAttribute("y", "-30");
      labelBg.setAttribute("width", "28"); labelBg.setAttribute("height", "14");
      labelBg.setAttribute("rx", "3"); labelBg.setAttribute("fill", "rgba(255,255,255,0.92)");
      labelBg.setAttribute("stroke", safeColor(driver.color)); labelBg.setAttribute("stroke-width", "1");
      labelBg.setAttribute("stroke-opacity", "0.6");
      g.appendChild(labelBg);

      const label = document.createElementNS(svgNS, "text");
      label.textContent = driver.driver;
      label.setAttribute("fill", "#0A0A10");
      label.setAttribute("font-size", "8");
      label.setAttribute("font-family", "'JetBrains Mono', monospace");
      label.setAttribute("font-weight", "700");
      label.setAttribute("text-anchor", "middle");
      label.setAttribute("dominant-baseline", "middle");
      g.appendChild(label);

      const pos = document.createElementNS(svgNS, "text");
      pos.textContent = driver.position ? `P${{driver.position}}` : "";
      pos.setAttribute("fill", "#6B6B78");
      pos.setAttribute("font-size", "10");
      pos.setAttribute("font-family", "system-ui, sans-serif");
      pos.setAttribute("text-anchor", "middle");
      g.appendChild(pos);

      svg.appendChild(g);

      return {{
        g,
        halo,
        circle,
        label,
        pos,
        driver,
        from: priorState,
        current: {{
          x: projected.x,
          y: projected.y,
          distance: normalizeDistance(driver.distance || 0)
        }},
      }};
    }}

    const nodes = payload.drivers.filter(d => d.on_map !== false).map(addDriver);
    const started = performance.now();
    const duration = Math.max(300, payload.update_interval_ms - 60);

    function draw(node, point) {{
      node.g.setAttribute("transform", `translate(${{point.x}}, ${{point.y}})`);
      node.label.setAttribute("x", "0");
      node.label.setAttribute("y", "-23");
      node.pos.setAttribute("x", "0");
      node.pos.setAttribute("y", "22");
    }}

    function futureDistance(driver) {{
      const baseDistance = normalizeDistance(driver.distance || 0);
      const speedKph = driver.speed;
      if (speedKph == null || !isFinite(speedKph) || speedKph <= 1) return baseDistance;
      const metersPerSecond = speedKph / 3.6;
      const projectedAdvance = metersPerSecond * (payload.update_interval_ms / 1000);
      return normalizeDistance(baseDistance + projectedAdvance);
    }}

    function tick(now) {{
      const t = Math.min(1, (now - started) / duration);
      const eased = t < 0.5
        ? 4 * t * t * t
        : 1 - Math.pow(-2 * t + 2, 3) / 2;

      nodes.forEach(node => {{
        const targetDistance = futureDistance(node.driver);
        const targetPoint = pointAtDistance(targetDistance);
        const x = node.from.x + (targetPoint.x - node.from.x) * eased;
        const y = node.from.y + (targetPoint.y - node.from.y) * eased;
        draw(node, {{ x, y }});
        node.current = {{
          x,
          y,
          distance: targetDistance
        }};
      }});

      if (t < 1) {{
        requestAnimationFrame(tick);
      }} else {{
        const persisted = {{}};
        nodes.forEach(node => {{
          persisted[node.driver.driver] = node.current;
        }});
        localStorage.setItem(storageKey, JSON.stringify(persisted));
      }}
    }}

    function formatGapSeconds(value) {{
      if (value == null || !isFinite(value)) return "--";
      return `${{value.toFixed(2)}}s`;
    }}

    function formatGapMeters(value) {{
      if (value == null || !isFinite(value)) return "--";
      return `${{value.toFixed(1)}}m`;
    }}

    function formatLapTime(value) {{
      if (value == null || !isFinite(value)) return "--";
      const mins = Math.floor(value / 60);
      const rem = value - mins * 60;
      return `${{mins}}:${{rem.toFixed(3).padStart(6, '0')}}`;
    }}

    function getProvisionalOut() {{
      if (!payload.qualifying) return new Set();
      const phase = payload.qualifying.phase_label;
      const eliminationPhase = payload.qualifying.elimination_phase;
      if (!eliminationPhase && !["Q1", "Q2"].includes(phase)) return new Set();
      return new Set(payload.qualifying.provisional_out || []);
    }}

    function renderQualifyingTimesBoard() {{
      if (!payload.qualifying) return;
      const phase = payload.qualifying.phase_label || "Qualifying";
      const nextPhase = payload.qualifying.next_phase;
      qualiTitleEl.textContent = nextPhase ? `${{phase}}  |  Next: ${{nextPhase}}` : `${{phase}} Times`;
      const rows = payload.qualifying.timings || [];
      qualiBoardEl.innerHTML = "";
      const eliminatedSet = getProvisionalOut();
      rows.forEach((item, idx) => {{
        const eliminated = eliminatedSet.has(item.driver);
        const row = document.createElement("div");
        row.style.cssText = `display:grid;grid-template-columns:34px 56px 1fr 110px 90px;gap:10px;align-items:center;padding:8px 12px;background:#F8F8FB;border:1px solid rgba(0,0,0,0.07);border-radius:8px;opacity:${{eliminated ? "0.45" : "1"}};`;
        row.innerHTML = `
          <div style="font-weight:800;color:#0A0A10;">P${{idx + 1}}</div>
          <div style="font-weight:800;color:${{safeColor(item.color)}};">${{htmlEsc(item.driver)}}</div>
          <div style="color:#6B6B78;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${{htmlEsc(item.team || "")}}</div>
          <div style="color:#0A0A10;font-family:ui-monospace,monospace;">${{formatLapTime(item.best_lap)}}</div>
          <div style="color:${{eliminated ? "#e10600" : "#6B6B78"}};font-weight:700;">${{eliminated ? "OUT" : htmlEsc(phase)}}</div>
        `;
        qualiBoardEl.appendChild(row);
      }});
    }}

    function renderBoard() {{
      const eliminatedSet = getProvisionalOut();
      if (payload.qualifying && payload.qualifying.phase_label) {{
        const nextPhase = payload.qualifying.next_phase;
        boardTitleEl.textContent = nextPhase
          ? `Live Classification  |  ${{payload.qualifying.phase_label}}  |  Next: ${{nextPhase}}`
          : `Live Classification  |  ${{payload.qualifying.phase_label}}`;
      }} else {{
        boardTitleEl.textContent = "Live Classification";
      }}
      boardEl.innerHTML = "";
      payload.drivers.forEach((driver, idx) => {{
        const eliminated = eliminatedSet.has(driver.driver);
        const row = document.createElement("div");
        const le_tyreCols = {{ SOFT:'#E10600', MEDIUM:'#F1C40F', HARD:'#ECEFF1', INTERMEDIATE:'#27AE60', WET:'#2980B9', TEST_UNKNOWN:'#555' }};
        const le_cpd = (driver.compound || '').toUpperCase();
        const le_cpdColor = le_tyreCols[le_cpd] || '#555566';
        const le_cpdLetter = le_cpd ? le_cpd[0] : '';
        const le_lifeStr = driver.tyre_life != null ? `${{driver.tyre_life}}` : '';
        const le_isLeader = idx === 0;
        const le_leaderLap = payload.drivers[0]?.lap || 0;
        const le_lapsBehind = Math.max(0, le_leaderLap - (driver.lap || 0));
        const le_isLapped = !le_isLeader && le_lapsBehind >= 1;
        const le_isRetired = !le_isLeader && le_lapsBehind >= 5;
        const le_posColor = le_isLeader ? 'linear-gradient(135deg,#e10600,#B80000)' : (le_isRetired ? '#EBEBF0' : '#F4F4F8');
        const le_posText = le_isLeader ? '#fff' : (le_isRetired ? '#AAAABC' : '#6B6B78');
        let le_gapStr, le_gapColor;
        if (le_isLeader) {{
          le_gapStr = 'LEADER'; le_gapColor = '#e10600';
        }} else if (le_isRetired) {{
          le_gapStr = 'OUT'; le_gapColor = '#AAAABC';
        }} else if (le_isLapped) {{
          le_gapStr = `+${{le_lapsBehind}} LAP${{le_lapsBehind > 1 ? 'S' : ''}}`; le_gapColor = '#8888A0';
        }} else if (driver.gap_sec != null && driver.gap_sec < 300) {{
          le_gapStr = `+${{driver.gap_sec.toFixed(3)}}`; le_gapColor = '#0A0A10';
        }} else {{
          le_gapStr = '--'; le_gapColor = '#AAAABC';
        }}
        const le_rowOpacity = le_isRetired ? '0.45' : (eliminated ? '0.5' : '1');
        row.style.cssText = `display:grid;grid-template-columns:28px 38px 20px 1fr 70px 26px;align-items:stretch;height:29px;border-bottom:1px solid rgba(0,0,0,0.06);opacity:${{le_rowOpacity}};`;
        row.innerHTML = `
          <div style="background:${{le_posColor}};display:flex;align-items:center;justify-content:center;font-family:'IBM Plex Mono',monospace;font-size:10px;font-weight:700;color:${{le_posText}};box-shadow:${{le_isLeader ? '2px 0 8px rgba(225,6,0,0.25)' : 'none'}};">${{driver.position || idx+1}}</div>
          <div style="display:flex;align-items:center;padding:0 0 0 8px;font-family:'Barlow Condensed',sans-serif;font-size:13px;font-weight:800;color:${{safeColor(driver.color)}};letter-spacing:0.04em;">${{htmlEsc(driver.driver)}}</div>
          <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;gap:1px;">
            ${{le_cpdLetter ? `<span style="width:8px;height:8px;border-radius:50%;background:${{le_cpdColor}};display:block;"></span><span style="font-size:7px;color:${{le_cpdColor}};font-family:'IBM Plex Mono',monospace;">${{le_lifeStr}}</span>` : ''}}
          </div>
          <div style="display:flex;align-items:center;padding:0 8px;font-size:11px;color:#6B6B78;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-family:'Barlow Condensed',sans-serif;">${{htmlEsc(driver.team || "")}}</div>
          <div style="display:flex;align-items:center;justify-content:flex-end;padding-right:8px;font-family:'IBM Plex Mono',monospace;font-size:${{le_isLapped || le_isLeader ? '10' : '11'}}px;font-weight:${{le_isLeader ? '700' : '500'}};color:${{le_gapColor}};letter-spacing:-0.02em;white-space:nowrap;">${{le_gapStr}}</div>
          <div style="display:flex;align-items:center;justify-content:center;font-size:9px;color:#8888A0;font-family:'IBM Plex Mono',monospace;">${{driver.lap||0}}</div>
        `;
        boardEl.appendChild(row);
      }});
      renderQualifyingTimesBoard();
    }}

    renderBoard();
    requestAnimationFrame(tick);
    </script>
    """

    st.iframe(html, height=650)


def render_replay_player(reference_track, replay_samples, replay_meta, playback_rate, start_nonce):
    track_payload = [
        {"x": float(row.X), "y": float(row.Y)}
        for row in reference_track.itertuples(index=False)
    ]

    lap_length = float(reference_track["Distance"].max())
    session_info = replay_meta.get("session_info", {})
    grid_override = STATIC_GRID_OVERRIDES.get(
        (
            str(session_info.get("Year")),
            str(session_info.get("EventName")),
            str(session_info.get("SessionName")),
        ),
        {},
    )
    session_label = " ".join(
        str(part)
        for part in (
            session_info.get("Year"),
            session_info.get("EventName"),
            session_info.get("SessionName"),
            replay_meta.get("selected_part") if replay_meta.get("selected_part") not in (None, "", "All") else None,
        )
        if part not in (None, "", "nan")
    )

    drivers_payload = {
        driver: {
            "color": get_driver_color(driver),
            "classification": {
                **(replay_meta.get("classification", {}).get(driver, {}) or {}),
                "starting_grid_position": (
                    (replay_meta.get("classification", {}).get(driver, {}) or {}).get("grid_position")
                    or grid_override.get(driver)
                ),
            },
            "samples": samples,
        }
        for driver, samples in replay_samples.items()
    }

    # Total laps = winner's final lap (last sample per driver is chronologically latest)
    total_laps = 0
    for _s in replay_samples.values():
        if _s:
            _lp = _s[-1].get("lap")
            if _lp and _lp > total_laps:
                total_laps = _lp

    payload = {
        "track": track_payload,
        "drivers": drivers_payload,
        "duration_seconds": replay_meta["duration_seconds"],
        "playback_rate": playback_rate,
        "lap_length": lap_length,
        "session_label": session_label or "Replay Session",
        "start_nonce": start_nonce,
        "total_laps": total_laps,
        "qualifying_phase": replay_meta.get("selected_part", "All"),
        "is_qualifying_session": str(session_info.get("SessionName", "")).lower() == "qualifying",
        "flag_events": replay_meta.get("flag_events", []),
        "rc_events": replay_meta.get("rc_events", []),
    }

    html = f"""
    <style>html,body{{margin:0;padding:0;height:100%;overflow:hidden;background:#FFFFFF;}}</style>
    <div id="replay-root" style="width:100%;height:100%;min-height:560px;background:linear-gradient(180deg,#FFFFFF 0%,#FFF5F6 100%);border-radius:8px;overflow:hidden;position:relative;color:#0A0A10;font-family:'Inter',system-ui,sans-serif;box-shadow:0 0 0 1px rgba(225,6,0,0.12),0 4px 24px rgba(225,6,0,0.08);"></div>
    <script>
    const payload = {safe_json(payload)};
    const root = document.getElementById("replay-root");
    const width = root.clientWidth || 1240;
    const height = 1320;
    // Map fills the iframe: total = header(56) + progress(4) + grid(mapHeight). No dead space.
    const mapHeight = Math.max(440, (root.clientHeight || 700) - 60);
    const leaderboardWidth = 300;
    const mapWidth = Math.max(320, width - leaderboardWidth);
    const pad = 24;
    const storageKey = "live_dash_replay_clock_v3";
    function htmlEsc(s) {{ if (s == null) return ''; return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;'); }}
    function safeColor(c) {{ if (typeof c !== 'string') return '#ffffff'; return /^#[0-9a-fA-F]{{3,6}}$/.test(c) ? c : '#ffffff'; }}

    root.innerHTML = `
      <style>
        @import url('https://fonts.googleapis.com/css2?family=Titillium+Web:wght@700;900&family=Inter:wght@500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
        @keyframes pulseGold {{ 0%,100%{{r:12;stroke-opacity:.8}} 50%{{r:16;stroke-opacity:.3}} }}
        @keyframes markerIn {{ 0%{{opacity:0;transform:scale(0)}} 60%{{transform:scale(1.15)}} 100%{{opacity:1;transform:scale(1)}} }}
        .pulse-ring.active {{ animation: pulseGold 1.5s ease-in-out infinite; stroke-opacity:.8; }}
        ::-webkit-scrollbar{{width:3px}} ::-webkit-scrollbar-track{{background:rgba(0,0,0,0.04)}} ::-webkit-scrollbar-thumb{{background:#e10600;border-radius:2px}}
        @keyframes checkerSlide {{ from {{ background-position: 0 0, 11px 11px; }} to {{ background-position: 22px 0, 33px 11px; }} }}
        @keyframes rcIn {{ 0%{{opacity:0;transform:translateY(-8px)}} 100%{{opacity:1;transform:translateY(0)}} }}
        .checker-fill {{
          background-image:
            linear-gradient(45deg,#15151c 25%,transparent 25%,transparent 75%,#15151c 75%),
            linear-gradient(45deg,#15151c 25%,#ffffff 25%,#ffffff 75%,#15151c 75%);
          background-size:22px 22px; background-position:0 0,11px 11px;
          background-color:#ffffff;
          animation: checkerSlide 0.9s linear infinite;
        }}
      </style>
      <div style="display:flex;align-items:center;justify-content:space-between;padding:0 20px;height:56px;
        background:linear-gradient(90deg,#FFFFFF 0%,#FFF8F8 60%,#FFFFFF 100%);
        border-bottom:2px solid rgba(225,6,0,0.15);flex-shrink:0;
        box-shadow:0 2px 12px rgba(225,6,0,0.06);">
        <div style="display:flex;align-items:center;gap:14px;">
          <div style="width:3px;height:32px;
            background:linear-gradient(180deg,#e10600 0%,#B80000 100%);border-radius:2px;
            box-shadow:0 0 12px rgba(225,6,0,0.4);"></div>
          <div>
            <div style="font-size:8px;letter-spacing:0.28em;color:#e10600;font-weight:700;
              font-family:'Inter',sans-serif;text-transform:uppercase;">F1 TELEMETRY REPLAY</div>
            <div id="session-label" style="font-size:18px;font-weight:700;letter-spacing:-0.01em;line-height:1.1;
              font-family:'Titillium Web',sans-serif;color:#0A0A10;">${{htmlEsc(payload.session_label)}}</div>
          </div>
          <button id="replay-btn" onclick="toggleReplay()" title="Play / Pause" style="
            width:36px;height:36px;border-radius:8px;border:1px solid rgba(225,6,0,0.2);
            background:rgba(225,6,0,0.06);color:#e10600;font-size:15px;
            cursor:pointer;display:flex;align-items:center;justify-content:center;
            transition:background 150ms ease,border-color 150ms ease;flex-shrink:0;outline:none;margin-left:4px;"
            onmouseenter="this.style.background='rgba(225,6,0,0.14)';this.style.borderColor='rgba(225,6,0,0.5)'"
            onmouseleave="this.style.background='rgba(225,6,0,0.06)';this.style.borderColor='rgba(225,6,0,0.2)'">▶</button>
          <button onclick="skipForward(60)" title="Skip +60s" style="
            width:36px;height:36px;border-radius:8px;border:1px solid rgba(225,6,0,0.2);
            background:rgba(225,6,0,0.06);color:#e10600;font-size:13px;
            cursor:pointer;display:flex;align-items:center;justify-content:center;
            transition:background 150ms ease,border-color 150ms ease;flex-shrink:0;outline:none;"
            onmouseenter="this.style.background='rgba(225,6,0,0.14)';this.style.borderColor='rgba(225,6,0,0.5)'"
            onmouseleave="this.style.background='rgba(225,6,0,0.06)';this.style.borderColor='rgba(225,6,0,0.2)'">⏭</button>
          <div id="speed-btns" style="display:flex;gap:4px;">
            ${{[1,2,5,10].map(s => `<button onclick="setSpeed(${{s}})" data-speed="${{s}}" style="
              height:28px;padding:0 9px;border-radius:5px;border:1px solid rgba(225,6,0,0.18);
              background:${{s === payload.playback_rate ? 'rgba(225,6,0,0.12)' : 'transparent'}};
              color:${{s === payload.playback_rate ? '#e10600' : '#8888A0'}};font-size:10px;font-weight:700;
              font-family:'JetBrains Mono',monospace;letter-spacing:0.04em;
              cursor:pointer;transition:all 150ms ease;flex-shrink:0;outline:none;"
              onmouseenter="if(this.dataset.active!='1'){{this.style.background='rgba(225,6,0,0.08)';this.style.color='#e10600';}}"
              onmouseleave="refreshSpeedBtns()">${{s}}x</button>`).join('')}}
          </div>
        </div>
        <div style="display:flex;align-items:center;gap:14px;">
          <div id="lap-counter" style="display:flex;align-items:baseline;gap:5px;
            padding:5px 12px;border-radius:7px;border:1px solid rgba(225,6,0,0.18);
            background:linear-gradient(90deg,rgba(225,6,0,0.10) 0%,rgba(225,6,0,0.03) 100%);
            box-shadow:0 1px 6px rgba(225,6,0,0.08);">
            <span style="font-size:8px;font-weight:700;letter-spacing:0.22em;color:#e10600;
              font-family:'Inter',sans-serif;text-transform:uppercase;">LAP</span>
            <span id="lap-now" style="font-family:'Titillium Web',sans-serif;font-size:17px;
              font-weight:900;color:#0A0A10;line-height:1;">--</span>
            <span id="lap-total" style="font-family:'JetBrains Mono',monospace;font-size:11px;
              font-weight:500;color:#9e9e9e;"></span>
          </div>
          <div id="session-clock" style="font-family:'JetBrains Mono',monospace;
            font-size:13px;font-weight:500;color:#6B6B78;letter-spacing:0.08em;"></div>
        </div>
      </div>
      <div style="height:4px;background:rgba(225,6,0,0.08);position:relative;flex-shrink:0;cursor:pointer;"
        id="progress-bar-wrap" onclick="seekTo(event)">
        <div id="progress-bar" style="height:100%;width:0%;background:linear-gradient(90deg,#e10600,#FF4060);transition:width 0.2s linear;pointer-events:none;"></div>
      </div>
      <div id="flag-banner" style="display:none;position:absolute;top:64px;left:0;right:0;z-index:20;
        padding:7px 20px;font-size:11px;font-weight:700;letter-spacing:0.2em;text-align:center;
        font-family:'Inter',sans-serif;backdrop-filter:blur(8px);"></div>
      <div id="rc-banner" style="display:none;position:absolute;top:72px;left:50%;transform:translateX(-50%);
        z-index:30;max-width:72%;min-width:280px;border-radius:9px;overflow:hidden;
        background:rgba(255,255,255,0.97);backdrop-filter:blur(10px);
        box-shadow:0 8px 30px rgba(0,0,0,0.16);border:1px solid rgba(0,0,0,0.06);
        font-family:'Inter',sans-serif;animation:rcIn 0.25s ease both;display:none;">
        <div style="display:flex;align-items:stretch;">
          <div id="rc-bar" style="width:5px;flex-shrink:0;background:#e10600;"></div>
          <div style="padding:8px 14px;display:flex;align-items:center;gap:10px;min-width:0;">
            <span id="rc-icon" style="font-size:14px;flex-shrink:0;"></span>
            <span id="rc-msg" style="font-size:11.5px;font-weight:600;color:#1a1a1a;
              letter-spacing:0.01em;line-height:1.35;"></span>
            <span id="rc-driver" style="display:none;flex-shrink:0;font-family:'Titillium Web',sans-serif;
              font-weight:900;font-size:11px;color:#fff;background:#e10600;padding:2px 7px;
              border-radius:4px;letter-spacing:0.04em;"></span>
            <span id="rc-lap" style="flex-shrink:0;font-family:'JetBrains Mono',monospace;font-size:9px;
              color:#9e9e9e;letter-spacing:0.06em;"></span>
          </div>
        </div>
      </div>
      <div style="display:grid;grid-template-columns:1fr 300px;height:${{mapHeight}}px;">
        <div id="svg-wrap" style="overflow:hidden;position:relative;
          background:
            radial-gradient(ellipse 96% 82% at 50% 48%, #f2f2f3 0%, #e9e9eb 48%, #dedee1 80%, #d6d6da 100%),
            radial-gradient(ellipse 55% 34% at 50% 0%, rgba(225,6,0,0.05) 0%, transparent 72%);
          box-shadow: inset 0 0 140px rgba(0,0,0,0.07), inset 0 0 0 1px rgba(0,0,0,0.025);
          transition:background 1.2s ease;"></div>
        <div style="display:flex;flex-direction:column;border-left:1px solid rgba(225,6,0,0.12);
          background:linear-gradient(180deg,#FFFFFF 0%,#FFF8F8 100%);overflow:hidden;">
          <div style="padding:9px 14px;font-size:8px;font-weight:700;letter-spacing:0.24em;
            color:#e10600;text-transform:uppercase;border-bottom:1px solid rgba(225,6,0,0.12);
            font-family:'Inter',sans-serif;flex-shrink:0;
            background:linear-gradient(90deg,rgba(225,6,0,0.06) 0%,transparent 100%);">LIVE CLASSIFICATION</div>
          <div id="leaderboard" style="flex:1;overflow-y:auto;"></div>
        </div>
      </div>
    `;

    const clockEl = document.getElementById("session-clock");
    const replayBtnEl = document.getElementById("replay-btn");
    const flagBannerEl = document.getElementById("flag-banner");

    let lastNow = performance.now();
    let simTime = 0;
    let isRunning = false;
    let playbackRate = payload.playback_rate;
    try {{
      const stored = JSON.parse(sessionStorage.getItem(storageKey) || "null");
      if (stored && stored.nonce === payload.start_nonce) {{
        simTime = stored.simTime || 0;
        isRunning = Boolean(stored.running);
        if (stored.playbackRate) playbackRate = stored.playbackRate;
      }} else if (payload.start_nonce > 0) {{
        simTime = 0;
        isRunning = true;
      }}
    }} catch (e) {{}}

    function updateReplayBtn() {{
      if (!replayBtnEl) return;
      replayBtnEl.textContent = isRunning ? '⏸' : '▶';
    }}

    function refreshSpeedBtns() {{
      document.querySelectorAll('#speed-btns button').forEach(btn => {{
        const s = parseFloat(btn.dataset.speed);
        const active = Math.abs(s - playbackRate) < 0.01;
        btn.dataset.active = active ? '1' : '0';
        btn.style.background = active ? 'rgba(225,6,0,0.12)' : 'transparent';
        btn.style.color = active ? '#e10600' : '#8888A0';
      }});
    }}

    function setSpeed(s) {{
      playbackRate = s;
      refreshSpeedBtns();
    }}

    function skipForward(secs) {{
      simTime = Math.min(payload.duration_seconds, simTime + secs);
      lastNow = performance.now();
    }}

    function seekTo(evt) {{
      const wrap = document.getElementById('progress-bar-wrap');
      if (!wrap) return;
      const rect = wrap.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (evt.clientX - rect.left) / rect.width));
      simTime = frac * payload.duration_seconds;
      lastNow = performance.now();
    }}

    function toggleReplay() {{
      if (simTime >= payload.duration_seconds) {{ simTime = 0; lastNow = performance.now(); }}
      isRunning = !isRunning;
      lastNow = performance.now();
      updateReplayBtn();
    }}
    updateReplayBtn();
    refreshSpeedBtns();
    const boardEl = document.getElementById("leaderboard");
    const boardTitleEl = {{ set textContent(v) {{}} }}; // removed in new layout, suppress errors
    const svgWrap = document.getElementById("svg-wrap");

    // Orientation: rotate a portrait circuit -90° so it fills the landscape map pane
    // (kills the big horizontal dead-space). Applied uniformly to track + car dots.
    const _txs = payload.track.map(p => p.x);
    const _tys = payload.track.map(p => p.y);
    const _trkW = Math.max(1e-6, Math.max(..._txs) - Math.min(..._txs));
    const _trkH = Math.max(1e-6, Math.max(..._tys) - Math.min(..._tys));
    const ROT = (_trkH / _trkW) > 1.15 && mapWidth > mapHeight;
    const ex = p => ROT ? p.y : p.x;
    const ey = p => ROT ? -p.x : p.y;

    const xs = payload.track.map(ex);
    const ys = payload.track.map(ey);
    const minX = xs.length > 0 ? Math.min(...xs) : 0;
    const maxX = xs.length > 0 ? Math.max(...xs) : 1;
    const minY = ys.length > 0 ? Math.min(...ys) : 0;
    const maxY = ys.length > 0 ? Math.max(...ys) : 1;
    const trackWidth = Math.max(1, maxX - minX);
    const trackHeight = Math.max(1, maxY - minY);
    const scaleX = (mapWidth - pad * 2) / trackWidth;
    const scaleY = (mapHeight - pad * 2) / trackHeight;
    const scale = Math.min(scaleX, scaleY);
    const offsetX = (mapWidth - trackWidth * scale) / 2;
    const offsetY = (mapHeight - trackHeight * scale) / 2;

    function project(point) {{
      return {{
        x: offsetX + (ex(point) - minX) * scale,
        y: mapHeight - (offsetY + (ey(point) - minY) * scale)
      }};
    }}

    function formatClock(totalSeconds) {{
      const secs = Math.max(0, Math.floor(totalSeconds));
      const h = Math.floor(secs / 3600);
      const m = Math.floor((secs % 3600) / 60);
      const s = secs % 60;
      return `${{String(h).padStart(2, '0')}}:${{String(m).padStart(2, '0')}}:${{String(s).padStart(2, '0')}}`;
    }}

    function formatGapSeconds(value) {{
      if (value == null || !isFinite(value)) return "--";
      return `${{value.toFixed(2)}}s`;
    }}

    function formatGapMeters(value) {{
      if (value == null || !isFinite(value)) return "--";
      return `${{value.toFixed(1)}}m`;
    }}

    function parseSessionTime(value) {{
      if (value == null || value === "" || value === "None") return null;
      const text = String(value).trim().replace("0 days ", "");
      const parts = text.split(":");
      if (parts.length === 3) {{
        return (parseFloat(parts[0]) * 3600) + (parseFloat(parts[1]) * 60) + parseFloat(parts[2]);
      }}
      if (parts.length === 2) {{
        return (parseFloat(parts[0]) * 60) + parseFloat(parts[1]);
      }}
      const num = parseFloat(text);
      return Number.isFinite(num) ? num : null;
    }}

    function formatSessionTime(value) {{
      const secs = parseSessionTime(value);
      if (secs == null) return "--";
      const mins = Math.floor(secs / 60);
      const rem = secs - mins * 60;
      return `${{mins}}:${{rem.toFixed(3).padStart(6, '0')}}`;
    }}

    // ── Flag / Safety Car logic ─────────────────────────────────────────────
    const FLAG_TRACK_COLOR = {{ Clear:'#D0D0E0', Yellow:'#C8A000', Red:'#e10600', SafetyCar:'#CC6600', VSC:'#A08800', VSCEnding:'#887800', SCEnding:'#AA5500', Checkered:'#1a1a1a' }};
    const FLAG_AMBIENT = {{
      Clear:    'radial-gradient(ellipse 80% 70% at 50% 50%, rgba(225,6,0,0.05) 0%, rgba(225,6,0,0.01) 55%, transparent 75%)',
      Checkered:'radial-gradient(ellipse 92% 82% at 50% 50%, rgba(20,20,28,0.02) 0%, rgba(20,20,28,0.07) 55%, rgba(20,20,28,0.16) 100%)',
      Yellow:   'radial-gradient(ellipse 85% 75% at 50% 50%, rgba(255,215,0,0.18) 0%, rgba(255,160,0,0.07) 45%, transparent 72%)',
      Red:      'radial-gradient(ellipse 90% 80% at 50% 50%, rgba(225,6,0,0.22) 0%, rgba(180,0,20,0.10) 45%, transparent 70%)',
      SafetyCar:'radial-gradient(ellipse 82% 72% at 50% 50%, rgba(255,140,0,0.18) 0%, rgba(220,100,0,0.07) 50%, transparent 74%)',
      SCEnding: 'radial-gradient(ellipse 80% 70% at 50% 50%, rgba(255,140,0,0.10) 0%, rgba(200,90,0,0.04) 55%, transparent 74%)',
      VSC:      'radial-gradient(ellipse 82% 72% at 50% 50%, rgba(241,196,15,0.14) 0%, rgba(220,180,0,0.06) 50%, transparent 74%)',
      VSCEnding:'radial-gradient(ellipse 80% 70% at 50% 50%, rgba(241,196,15,0.08) 0%, rgba(200,170,0,0.03) 55%, transparent 74%)',
    }};
    const FLAG_BANNER_BG = {{
      Yellow:'linear-gradient(90deg,rgba(255,215,0,0.18),rgba(255,215,0,0.09))',
      Red:'linear-gradient(90deg,rgba(225,6,0,0.35),rgba(225,6,0,0.18))',
      SafetyCar:'linear-gradient(90deg,rgba(255,140,0,0.22),rgba(255,140,0,0.11))',
      VSC:'linear-gradient(90deg,rgba(255,215,0,0.14),rgba(255,215,0,0.07))',
      VSCEnding:'linear-gradient(90deg,rgba(255,215,0,0.09),transparent)',
      SCEnding:'linear-gradient(90deg,rgba(255,140,0,0.09),transparent)',
      Clear:'transparent'
    }};
    const FLAG_BANNER_LABEL = {{
      Yellow:    '▲  YELLOW FLAG',
      Red:       '■  RED FLAG — SESSION SUSPENDED',
      SafetyCar: '▶  SAFETY CAR DEPLOYED',
      SCEnding:  '▷  SAFETY CAR ENDING',
      VSC:       '△  VIRTUAL SAFETY CAR',
      VSCEnding: '△  VIRTUAL SAFETY CAR ENDING',
    }};
    const FLAG_TEXT_COLOR = {{ Yellow:'#FFD700', Red:'#e10600', SafetyCar:'#FF8C00', VSC:'#FFD700', VSCEnding:'#FFD700', SCEnding:'#FF8C00', Clear:'#6B6B78' }};
    const _flagEvents = (payload.flag_events || []).slice().sort((a, b) => a.t - b.t);
    let _lastFlagState = '';

    function getCurrentFlagState(t) {{
      let state = 'Clear';
      for (const ev of _flagEvents) {{
        if (ev.t <= t) state = ev.state;
        else break;
      }}
      return state;
    }}

    function applyFlagState(state) {{
      if (state === _lastFlagState) return;
      _lastFlagState = state;
      // Glow the circuit (track line + ambient) per flag — banner detail is
      // owned by the race-control ticker (renderRcBanner).
      trackPath.setAttribute('stroke', FLAG_TRACK_COLOR[state] || '#D0D0E0');
      svgWrap.style.background = FLAG_AMBIENT[state] || FLAG_AMBIENT.Clear;
    }}

    // ── Race control ticker: every event with detail + driver name ───────────
    const _rcEvents = (payload.rc_events || []).slice().sort((a, b) => a.t - b.t);
    let _rcLastKey = '';
    function rcStyle(ev) {{
      const flag = (ev.flag || '').toUpperCase();
      const cat  = (ev.cat || '');
      const msg  = (ev.msg || '').toUpperCase();
      if (flag === 'CHEQUERED') return {{ color:'#1a1a1a', icon:'🏁' }};
      if (flag === 'RED')       return {{ color:'#e10600', icon:'■' }};
      if (flag === 'YELLOW' || flag === 'DOUBLE YELLOW') return {{ color:'#C8A000', icon:'▲' }};
      if (flag === 'GREEN' || flag === 'CLEAR') return {{ color:'#1A8A2A', icon:'●' }};
      if (flag === 'BLUE')      return {{ color:'#0067ff', icon:'◆' }};
      if (cat === 'SafetyCar')  return {{ color:'#E07000', icon:'▶' }};
      if (msg.includes('PENALTY') || msg.includes('INVESTIGAT') || msg.includes('DELETED') || msg.includes('NOTED') || msg.includes('WARNING')) return {{ color:'#e10600', icon:'⚠' }};
      if (msg.includes('DRS'))  return {{ color:'#0067ff', icon:'◇' }};
      return {{ color:'#9e9e9e', icon:'•' }};
    }}
    function renderRcBanner(t, raceOver, leader) {{
      const banner = document.getElementById('rc-banner');
      if (!banner) return;
      let ev = null;
      if (raceOver) {{
        ev = {{ t:'F', cat:'Flag', flag:'CHEQUERED', status:'', msg:'CHEQUERED FLAG',
                driver:(leader && leader.driver) || '', lap: payload.total_laps || null }};
      }} else {{
        const WIN = 8;  // sim-seconds an event stays on screen
        for (let i = _rcEvents.length - 1; i >= 0; i--) {{
          const e = _rcEvents[i];
          if (e.t <= t) {{ if ((t - e.t) <= WIN) ev = e; break; }}
        }}
      }}
      if (!ev) {{ banner.style.display = 'none'; _rcLastKey = ''; return; }}
      const key = ev.t + '|' + (ev.msg || '');
      if (key === _rcLastKey) return;
      _rcLastKey = key;
      const s = rcStyle(ev);
      const barEl = document.getElementById('rc-bar');
      const iconEl = document.getElementById('rc-icon');
      const drvEl = document.getElementById('rc-driver');
      const lapEl = document.getElementById('rc-lap');
      barEl.className = (ev.flag || '').toUpperCase() === 'CHEQUERED' ? 'checker-fill' : '';
      barEl.style.background = (ev.flag || '').toUpperCase() === 'CHEQUERED' ? '' : s.color;
      iconEl.textContent = s.icon;
      iconEl.style.color = s.color;
      document.getElementById('rc-msg').textContent = ev.msg || '';
      if (ev.driver) {{
        drvEl.textContent = ev.driver;
        drvEl.style.display = 'inline-block';
        drvEl.style.background = s.color;
        drvEl.style.color = (s.color === '#C8A000') ? '#1a1a1a' : '#ffffff';
      }} else {{ drvEl.style.display = 'none'; }}
      lapEl.textContent = ev.lap ? ('L' + ev.lap) : '';
      banner.style.display = 'block';
      banner.style.animation = 'none'; void banner.offsetWidth;
      banner.style.animation = 'rcIn 0.25s ease both';
    }}

    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", `0 0 ${{mapWidth}} ${{mapHeight}}`);
    svg.setAttribute("width", "100%");
    svg.setAttribute("height", "100%");
    svg.setAttribute("style", "overflow: visible;");
    svgWrap.appendChild(svg);

    // Inject SVG defs for glow filter
    const svgDefs = document.createElementNS("http://www.w3.org/2000/svg","defs");
    svgDefs.innerHTML = '<filter id="drv-glow" x="-60%" y="-60%" width="220%" height="220%"><feGaussianBlur stdDeviation="3" result="blur"/></filter>';
    svg.insertBefore(svgDefs, svg.firstChild);

    const trackPath = document.createElementNS(svgNS, "polyline");
    trackPath.setAttribute("points", payload.track.map(project).map(p => `${{p.x}},${{p.y}}`).join(" "));
    trackPath.setAttribute("fill", "none");
    trackPath.setAttribute("stroke", "#D0D0E0");
    trackPath.setAttribute("stroke-width", "5");
    trackPath.setAttribute("stroke-linecap", "round");
    trackPath.setAttribute("stroke-linejoin", "round");
    // Glow copy behind track line
    const glowTrack = document.createElementNS(svgNS, "polyline");
    glowTrack.setAttribute("points", payload.track.map(project).map(p => `${{p.x}},${{p.y}}`).join(" "));
    glowTrack.setAttribute("fill", "none");
    glowTrack.setAttribute("stroke", "#e10600");
    glowTrack.setAttribute("stroke-width", "12");
    glowTrack.setAttribute("stroke-opacity", "0.10");
    glowTrack.setAttribute("stroke-linecap", "round");
    glowTrack.setAttribute("stroke-linejoin", "round");
    svg.appendChild(glowTrack);
    svg.appendChild(trackPath);

    const nodes = Object.entries(payload.drivers).map(([driver, info]) => {{
      const g = document.createElementNS(svgNS, "g");

      // Pulse ring for leader
      const pulseRing = document.createElementNS("http://www.w3.org/2000/svg","circle");
      pulseRing.setAttribute("r","13"); pulseRing.setAttribute("fill","none");
      pulseRing.setAttribute("stroke","#C89B3C"); pulseRing.setAttribute("stroke-width","2");
      pulseRing.setAttribute("stroke-opacity","0"); pulseRing.setAttribute("class","pulse-ring");
      // Glow shadow
      const shadow = document.createElementNS("http://www.w3.org/2000/svg","circle");
      shadow.setAttribute("r","10"); shadow.setAttribute("fill",safeColor(info.color));
      shadow.setAttribute("fill-opacity","0.25"); shadow.setAttribute("filter","url(#drv-glow)");
      // Main circle
      const circle = document.createElementNS("http://www.w3.org/2000/svg","circle");
      circle.setAttribute("r","7"); circle.setAttribute("fill",safeColor(info.color));
      circle.setAttribute("stroke","rgba(255,255,255,0.9)"); circle.setAttribute("stroke-width","1.5");
      // Label bg
      const labelBg = document.createElementNS("http://www.w3.org/2000/svg","rect");
      labelBg.setAttribute("x","-14"); labelBg.setAttribute("y","-27");
      labelBg.setAttribute("width","28"); labelBg.setAttribute("height","14");
      labelBg.setAttribute("rx","3"); labelBg.setAttribute("fill","rgba(255,255,255,0.92)");
      labelBg.setAttribute("stroke",safeColor(info.color)); labelBg.setAttribute("stroke-width","1");
      labelBg.setAttribute("stroke-opacity","0.7");
      // Label text
      const label = document.createElementNS("http://www.w3.org/2000/svg","text");
      label.setAttribute("text-anchor","middle"); label.setAttribute("dominant-baseline","middle");
      label.setAttribute("fill","#0A0A10"); label.setAttribute("font-size","8");
      label.setAttribute("font-weight","700"); label.setAttribute("font-family","JetBrains Mono,monospace");
      label.setAttribute("y","-20"); label.setAttribute("pointer-events","none");
      label.textContent = driver.substring(0,3).toUpperCase();
      g.appendChild(pulseRing); g.appendChild(shadow); g.appendChild(circle);
      g.appendChild(labelBg); g.appendChild(label);

      svg.appendChild(g);
      return {{
        driver,
        color: info.color,
        classification: info.classification || {{}},
        samples: info.samples,
        g,
        label
      }};
    }});

    function totalMetric(sample) {{
      return ((sample.lap || 0) * payload.lap_length) + (sample.distance || 0);
    }}

    function placeNode(node, sample) {{
      const p = project(sample);
      node.g.setAttribute("transform", `translate(${{p.x}},${{p.y}})`);
      node.label.setAttribute("x", "0");
      node.label.setAttribute("y", "-20");
    }}

    function getInterpolatedSample(samples, t) {{
      if (!samples.length) return null;
      if (t <= samples[0].t) return samples[0];
      if (t >= samples[samples.length - 1].t) return samples[samples.length - 1];

      let low = 0;
      let high = samples.length - 1;
      while (low <= high) {{
        const mid = Math.floor((low + high) / 2);
        if (samples[mid].t < t) low = mid + 1;
        else high = mid - 1;
      }}

      const next = samples[low];
      const prev = samples[Math.max(0, low - 1)];
      const span = Math.max(0.001, next.t - prev.t);
      const alpha = Math.max(0, Math.min(1, (t - prev.t) / span));
      return {{
        t,
        x: prev.x + (next.x - prev.x) * alpha,
        y: prev.y + (next.y - prev.y) * alpha,
        lap: alpha < 0.5 ? prev.lap : next.lap,
        distance: prev.distance + ((next.distance ?? prev.distance) - prev.distance) * alpha,
        speed: (prev.speed ?? 0) + (((next.speed ?? prev.speed) ?? 0) - (prev.speed ?? 0)) * alpha,
        gap_ahead_m: alpha < 0.5 ? prev.gap_ahead_m : next.gap_ahead_m,
        session_part: alpha < 0.5 ? prev.session_part : next.session_part,
        lapStartT: alpha < 0.5 ? (prev.lapStartT ?? prev.t) : (next.lapStartT ?? next.t),
        compound: alpha < 0.5 ? prev.compound : next.compound,
        tyre_life: alpha < 0.5 ? prev.tyre_life : next.tyre_life,
      }};
    }}

    function timeAtMetric(samples, targetMetric) {{
      if (!samples.length) return null;
      const firstMetric = totalMetric(samples[0]);
      const lastMetric = totalMetric(samples[samples.length - 1]);
      if (targetMetric < firstMetric || targetMetric > lastMetric) return null;

      let low = 0;
      let high = samples.length - 1;
      while (low <= high) {{
        const mid = Math.floor((low + high) / 2);
        if (totalMetric(samples[mid]) < targetMetric) low = mid + 1;
        else high = mid - 1;
      }}

      const next = samples[Math.min(low, samples.length - 1)];
      const prev = samples[Math.max(0, low - 1)];
      const prevMetric = totalMetric(prev);
      const nextMetric = totalMetric(next);
      const span = Math.max(0.001, nextMetric - prevMetric);
      const alpha = Math.max(0, Math.min(1, (targetMetric - prevMetric) / span));
      return prev.t + (next.t - prev.t) * alpha;
    }}

    function renderLeaderboard(current) {{
      const board = document.getElementById("leaderboard");
      if (!board) return;
      const leaderLap = current[0]?.lap || 0;
      const TYRE_C = {{ SOFT:'#e10600', MEDIUM:'#ffd700', HARD:'#1a1a1a', INTERMEDIATE:'#00a550', WET:'#0067ff' }};

      board.innerHTML = current.map((item, idx) => {{
        const pos = idx + 1;
        const isLeader = idx === 0;
        const lapsBehind = Math.max(0, leaderLap - (item.lap || 0));
        const isLapped   = !isLeader && lapsBehind >= 1;
        const isRetired  = !isLeader && lapsBehind >= 5;

        // Position badge gradient
        const posBg = pos === 1 ? 'linear-gradient(90deg,#C89B3C,#FFD700)'
                    : pos === 2 ? 'linear-gradient(90deg,#C0C0C8,#E8E8F0)'
                    : pos === 3 ? 'linear-gradient(90deg,#CD7F32,#E88B3C)'
                    : 'transparent';
        const posTextColor = pos <= 3 ? '#08080A' : '#6B6B78';
        const posFontSize  = pos <= 3 ? '14px' : '13px';

        // Gap
        let gapStr = '—', gapColor = '#6B6B78';
        if (isLeader)  {{ gapStr = 'LEADER'; gapColor = '#e10600'; }}
        else if (isRetired) {{ gapStr = 'OUT';  gapColor = '#AAAABC'; }}
        else if (isLapped)  {{ gapStr = `+${{lapsBehind}} LAP${{lapsBehind > 1 ? 'S' : ''}}`; gapColor = '#8888A0'; }}
        else if (item.gap_sec != null && item.gap_sec < 300) {{
          gapStr = '+' + item.gap_sec.toFixed(3); gapColor = '#0A0A10';
        }}

        // Tyre
        const cmp = (item.compound || '').toUpperCase();
        const tyreColor = TYRE_C[cmp] || '#C8C8D8';
        const tyreAge   = item.tyre_life != null ? item.tyre_life : '';
        const teamColor = safeColor(item.color);
        const rowBg     = isLeader ? 'linear-gradient(90deg, rgba(225,6,0,0.10) 0%, rgba(225,6,0,0.02) 55%, transparent 100%)'
                        : (idx % 2 === 0 ? 'rgba(225,6,0,0.025)' : 'transparent');
        const leftBar   = isLeader ? '3px solid #e10600' : '3px solid transparent';

        return `<div style="
          display:grid;grid-template-columns:30px 3px 1fr auto 34px;
          align-items:center;gap:0;height:30px;padding:0 8px 0 0;
          background:${{rowBg}};border-bottom:1px solid rgba(0,0,0,0.05);
          border-left:${{leftBar}};
          cursor:default;transition:background 150ms ease;"
          onmouseenter="this.style.background='rgba(225,6,0,0.09)'"
          onmouseleave="this.style.background='${{rowBg}}'">
          <div style="width:30px;height:100%;display:flex;align-items:center;justify-content:center;
            font-family:'Titillium Web',sans-serif;font-size:${{posFontSize}};font-weight:900;
            background:${{posBg}};color:${{posTextColor}};flex-shrink:0;
            ${{pos<=3?'border-right:1px solid rgba(0,0,0,0.08);':''}}">
            ${{pos}}
          </div>
          <div style="width:3px;height:100%;background:${{teamColor}};opacity:0.9;flex-shrink:0;"></div>
          <div style="padding:0 6px;overflow:hidden;min-width:0;">
            <div style="font-family:'Titillium Web',sans-serif;font-size:13px;font-weight:700;
              color:#0A0A10;letter-spacing:0.03em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">
              ${{htmlEsc(item.driver)}}
            </div>
            <div style="display:flex;align-items:center;gap:4px;font-family:'Inter',sans-serif;
              font-size:9px;color:#6B6B78;line-height:1;">
              <span style="display:inline-block;width:7px;height:7px;border-radius:50%;
                background:${{tyreColor}};flex-shrink:0;border:1px solid rgba(0,0,0,0.15);"></span>
              ${{cmp.substring(0,1) || '?'}}${{tyreAge !== '' ? `<span style='color:#8888A0;'>${{tyreAge}}</span>` : ''}}
            </div>
          </div>
          <div style="font-family:'JetBrains Mono',monospace;font-size:10px;font-weight:500;
            color:${{gapColor}};text-align:right;white-space:nowrap;padding-right:4px;">
            ${{htmlEsc(gapStr)}}
          </div>
          <div style="font-family:'JetBrains Mono',monospace;font-size:9px;color:#AAAABC;
            text-align:center;flex-shrink:0;">
            L${{item.lap||'—'}}
          </div>
        </div>`;
      }}).join('');
    }}

    function renderFrame(now) {{
      const elapsed = Math.max(0, (now - lastNow) / 1000);
      lastNow = now;
      if (isRunning) {{
        simTime = Math.min(payload.duration_seconds, simTime + elapsed * playbackRate);
      }}
      clockEl.textContent = `Session ${{formatClock(simTime)}}  |  ${{playbackRate.toFixed(1)}}x`;
      const pct = payload.duration_seconds > 0 ? (simTime / payload.duration_seconds) * 100 : 0;
      const pb = document.getElementById('progress-bar');
      if (pb) pb.style.width = pct.toFixed(2) + '%';
      const _raceOver = payload.duration_seconds > 0 && simTime >= payload.duration_seconds;
      applyFlagState(_raceOver ? 'Checkered' : getCurrentFlagState(simTime));

      const current = [];
      nodes.forEach(node => {{
        const sample = getInterpolatedSample(node.samples, simTime);
        if (!sample) return;
        placeNode(node, sample);
        current.push({{
          driver: node.driver,
          color: node.color,
          classification: node.classification || {{}},
          team: node.classification.team,
          lap: sample.lap ?? 0,
          distance: sample.distance ?? 0,
          speed: sample.speed ?? null,
          gap_m: sample.gap_ahead_m ?? null,
          metric: totalMetric(sample),
          lapStartT: sample.lapStartT ?? simTime,
          samples: node.samples,
          session_part: sample.session_part,
          compound: sample.compound ?? null,
          tyre_life: sample.tyre_life ?? null,
        }});
      }});

      // Sort by: most laps completed first; on same lap, whoever started that
      // lap earlier is further ahead (they will finish it sooner).
      current.sort((a, b) => {{
        if ((b.lap || 0) !== (a.lap || 0)) return (b.lap || 0) - (a.lap || 0);

        const metricDelta = (b.metric || 0) - (a.metric || 0);
        if (Math.abs(metricDelta) > 0.5) return metricDelta;

        const posA = a.classification?.official_position ?? Number.POSITIVE_INFINITY;
        const posB = b.classification?.official_position ?? Number.POSITIVE_INFINITY;
        if (posA !== posB) return posA - posB;

        return (a.lapStartT || 0) - (b.lapStartT || 0);
      }});
      current.forEach((item, idx) => {{
        if (idx === 0) {{
          item.gap_sec = 0;
          item.gap_m = 0;
        }} else {{
          const ahead = current[idx - 1];
          const aheadTimeAtMetric = timeAtMetric(ahead.samples, item.metric);
          item.gap_sec = aheadTimeAtMetric == null ? null : Math.max(0, simTime - aheadTimeAtMetric);
          if (item.gap_m == null) {{
            item.gap_m = Math.max(0, ahead.metric - item.metric);
          }}
        }}
        // Update pulse ring — active for P1 only
        const node_ = nodes.find(n => n.driver === item.driver);
        if (node_) {{
          const ring_ = node_.g.querySelector('.pulse-ring');
          if (ring_) {{ if (idx === 0) ring_.classList.add('active'); else ring_.classList.remove('active'); }}
        }}
      }});

      const hasGridOrder = current.some(item => item.classification?.starting_grid_position != null);
      const metricSpread = current.length
        ? Math.max(...current.map(item => item.metric || 0)) - Math.min(...current.map(item => item.metric || 0))
        : 0;
      const gridStartPhase = hasGridOrder && current.every(item => (item.lap || 0) <= 1) && metricSpread < 120;
      if (gridStartPhase) {{
        current.sort((a, b) => {{
          const posA = Number(a.classification?.starting_grid_position ?? Number.POSITIVE_INFINITY);
          const posB = Number(b.classification?.starting_grid_position ?? Number.POSITIVE_INFINITY);
          if (posA !== posB) return posA - posB;
          return (a.metric || 0) - (b.metric || 0);
        }});
      }}

      renderLeaderboard(current);

      // Race lap counter (leader's current lap / total)
      const lapNowEl = document.getElementById('lap-now');
      const lapTotEl = document.getElementById('lap-total');
      if (lapNowEl) {{
        const leadLap = Math.max(0, current[0]?.lap || 0);
        const tot = payload.total_laps || 0;
        lapNowEl.textContent = leadLap > 0 ? leadLap : '--';
        if (lapTotEl) lapTotEl.textContent = tot > 0 ? ('/ ' + tot) : '';
      }}

      // Race-control ticker (all events, with detail + driver) + checkered flag
      renderRcBanner(simTime, _raceOver, current[0]);

      if (_raceOver) {{
        isRunning = false;
        updateReplayBtn();
      }}
      sessionStorage.setItem(
        storageKey,
        JSON.stringify({{
          nonce: payload.start_nonce,
          simTime,
          running: isRunning,
          playbackRate,
        }})
      );
      requestAnimationFrame(renderFrame);
    }}

    requestAnimationFrame(renderFrame);
    </script>
    """

    st.iframe(html, height=840)


def render_openf1_live(reference_track, fallback_session_label):
    track_payload = [
        {"x": float(row.X), "y": float(row.Y)}
        for row in reference_track.itertuples(index=False)
    ]

    payload = {
        "reference_track": track_payload,
        "fallback_session_label": fallback_session_label,
        "api_key": OPENF1_API_KEY,
    }

    html = f"""
    <div id="openf1-root" style="width:100%;height:2400px;background:#0e1117;border-radius:18px;overflow:hidden;position:relative;color:#fff;font-family:system-ui,sans-serif;"></div>
    <script>
    const payload = {safe_json(payload)};
    const root = document.getElementById("openf1-root");
    const width = root.clientWidth || 1200;
    const mapHeight = 660;
    const pad = 40;
    const apiBase = "https://api.openf1.org/v1";
    const storageKey = "openf1_live_positions_v1";
    function htmlEsc(s) {{ if (s == null) return ''; return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;'); }}
    function safeColor(c) {{ if (typeof c !== 'string') return '#ffffff'; return /^#[0-9a-fA-F]{{3,6}}$/.test(c) ? c : '#ffffff'; }}

    root.innerHTML = `
      <div style="padding:20px 28px 0 28px;">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:16px;flex-wrap:wrap;">
          <div>
            <div style="font-size:15px;color:#a7b2bf;margin-bottom:2px;">OpenF1 Live</div>
            <div id="session-label" style="font-size:32px;font-weight:800;line-height:1.1;">${{htmlEsc(payload.fallback_session_label)}}</div>
          </div>
          <div style="text-align:right;">
            <div id="status" style="font-size:14px;font-weight:600;color:#d9e1e8;">Connecting...</div>
            <div id="weather-strip" style="margin-top:4px;font-size:13px;color:#a7b2bf;"></div>
          </div>
        </div>
      </div>
      <div id="rc-banner" style="display:none;margin:8px 24px 0 24px;padding:10px 18px;border-radius:10px;font-size:15px;font-weight:800;letter-spacing:0.06em;text-align:center;"></div>
      <div id="svg-wrap" style="height:${{mapHeight}}px;padding:6px 24px 0 24px;"></div>
      <div style="padding:14px 24px 14px 24px;">
        <div id="board-title" style="font-size:16px;font-weight:700;margin-bottom:8px;">Live Classification</div>
        <div id="leaderboard" style="display:grid;grid-template-columns:1fr 1fr;gap:8px 16px;"></div>
      </div>
      <div style="padding:0 24px 14px 24px;">
        <div style="font-size:16px;font-weight:700;margin-bottom:8px;">Car Telemetry</div>
        <div id="car-data" style="display:grid;grid-template-columns:1fr 1fr;gap:8px 16px;"></div>
      </div>
      <div style="padding:0 24px 20px 24px;">
        <div style="font-size:16px;font-weight:700;margin-bottom:8px;">Latest Lap Times</div>
        <div id="lap-times" style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:6px 12px;"></div>
      </div>
    `;

    const sessionLabelEl = document.getElementById("session-label");
    const statusEl = document.getElementById("status");
    const weatherStripEl = document.getElementById("weather-strip");
    const rcBannerEl = document.getElementById("rc-banner");
    const boardEl = document.getElementById("leaderboard");
    const boardTitleEl = document.getElementById("board-title");
    const carDataEl = document.getElementById("car-data");
    const lapTimesEl = document.getElementById("lap-times");
    const svgWrap = document.getElementById("svg-wrap");
    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", `0 0 ${{width}} ${{mapHeight}}`);
    svg.setAttribute("width", "100%");
    svg.setAttribute("height", "100%");
    svgWrap.appendChild(svg);

    const state = {{
      drivers: new Map(),
      trail: [],
      sinceIso: new Date(Date.now() - 15000).toISOString(),
      carSinceIso: new Date(Date.now() - 5000).toISOString(),
      rcSinceIso: new Date(Date.now() - 120000).toISOString(),
      useFallbackTrack: true,
      sessionName: payload.fallback_session_label,
      weather: null,
      raceControlMessages: [],
    }};

    function fmt2(v) {{ return v == null || !isFinite(v) ? "--" : v.toFixed(2) + "s"; }}
    function fmtM(v) {{ return v == null || !isFinite(v) ? "--" : v.toFixed(1) + "m"; }}
    function fmtLap(v) {{
      if (v == null || !isFinite(v)) return "--";
      const m = Math.floor(v / 60), r = v - m * 60;
      return `${{m}}:${{r.toFixed(3).padStart(6,'0')}}`;
    }}

    function projectFactory(points) {{
      const xs = points.map(p => p.x), ys = points.map(p => p.y);
      const minX = xs.length > 0 ? Math.min(...xs) : 0, maxX = xs.length > 0 ? Math.max(...xs) : 1;
      const minY = ys.length > 0 ? Math.min(...ys) : 0, maxY = ys.length > 0 ? Math.max(...ys) : 1;
      const scX = (width - pad*2) / Math.max(1, maxX-minX);
      const scY = (mapHeight - pad*2) / Math.max(1, maxY-minY);
      const sc = Math.min(scX, scY);
      return p => ({{ x: pad + (p.x-minX)*sc, y: mapHeight-(pad+(p.y-minY)*sc) }});
    }}

    let currentProject = projectFactory(payload.reference_track);

    function buildTrackPoints() {{
      if (state.trail.length >= 300) {{ state.useFallbackTrack = false; return state.trail; }}
      state.useFallbackTrack = true; return payload.reference_track;
    }}

    function upsertDriver(dn, patch) {{
      state.drivers.set(dn, {{ ...(state.drivers.get(dn) || {{}}), ...patch }});
    }}

    async function fetchJson(url) {{
      const headers = {{}};
      if (payload.api_key) headers["Authorization"] = `Bearer ${{payload.api_key}}`;
      const res = await fetch(url, {{ cache: "no-store", headers }});
      if (!res.ok) {{
        const err = new Error(`HTTP ${{res.status}}`);
        err.status = res.status;
        try {{ err.body = await res.text(); }} catch(e) {{}}
        throw err;
      }}
      return res.json();
    }}

    async function fetchSessionMeta() {{
      try {{
        const data = await fetchJson(`${{apiBase}}/sessions?session_key=latest`);
        if (Array.isArray(data) && data.length) {{
          const s = data[data.length - 1];
          const label = [s.year, s.meeting_name, s.session_name].filter(Boolean).join(" ");
          if (label) {{ state.sessionName = label; sessionLabelEl.textContent = label; }}
        }}
      }} catch(e) {{}}
    }}

    async function fetchDrivers() {{
      try {{
        const data = await fetchJson(`${{apiBase}}/drivers?session_key=latest`);
        data.forEach(d => upsertDriver(d.driver_number, {{
          driver_number: d.driver_number,
          driver: d.name_acronym,
          team: d.team_name,
          color: safeColor(d.team_colour ? `#${{d.team_colour}}` : null),
          first_name: d.first_name,
          last_name: d.last_name,
          headshot_url: d.headshot_url,
        }}));
      }} catch(e) {{ console.warn("fetchDrivers failed", e.message); }}
    }}

    async function fetchPositions() {{
      const data = await fetchJson(`${{apiBase}}/position?session_key=latest`);
      const latest = new Map();
      data.forEach(d => latest.set(d.driver_number, d));
      latest.forEach((d, dn) => upsertDriver(dn, {{ position: d.position }}));
    }}

    async function fetchIntervals() {{
      try {{
        const data = await fetchJson(`${{apiBase}}/intervals?session_key=latest`);
        const latest = new Map();
        data.forEach(d => latest.set(d.driver_number, d));
        latest.forEach((d, dn) => {{
          const g = d.interval != null ? Number(d.interval) : null;
          const gl = d.gap_to_leader != null ? Number(d.gap_to_leader) : null;
          upsertDriver(dn, {{ gap_sec: Number.isFinite(g) ? g : null, gap_leader: Number.isFinite(gl) ? gl : null }});
        }});
      }} catch(e) {{}}
    }}

    async function fetchLocations() {{
      const since = encodeURIComponent(state.sinceIso);
      const data = await fetchJson(`${{apiBase}}/location?session_key=latest&date>${{since}}`);
      if (!Array.isArray(data) || !data.length) return;
      let latest = state.sinceIso;
      const byDriver = new Map();
      data.forEach(d => {{
        if (d.date && d.date > latest) latest = d.date;
        byDriver.set(d.driver_number, d);
        if (Number.isFinite(d.x) && Number.isFinite(d.y)) state.trail.push({{ x: d.x, y: d.y }});
      }});
      state.trail = state.trail.slice(-5000);
      state.sinceIso = latest;
      byDriver.forEach((d, dn) => upsertDriver(dn, {{ x: d.x, y: d.y, z: d.z, date: d.date }}));
    }}

    async function fetchCarData() {{
      try {{
        const since = encodeURIComponent(state.carSinceIso);
        const data = await fetchJson(`${{apiBase}}/car_data?session_key=latest&date>${{since}}`);
        if (!Array.isArray(data) || !data.length) return;
        let latest = state.carSinceIso;
        const byDriver = new Map();
        data.forEach(d => {{
          if (d.date && d.date > latest) latest = d.date;
          byDriver.set(d.driver_number, d);
        }});
        state.carSinceIso = latest;
        byDriver.forEach((d, dn) => upsertDriver(dn, {{
          speed: d.speed,
          throttle: d.throttle,
          brake: d.brake,
          rpm: d.rpm,
          gear: d.n_gear,
          drs: d.drs,
        }}));
      }} catch(e) {{}}
    }}

    async function fetchWeather() {{
      try {{
        const data = await fetchJson(`${{apiBase}}/weather?session_key=latest`);
        if (Array.isArray(data) && data.length) {{
          state.weather = data[data.length - 1];
          renderWeather();
        }}
      }} catch(e) {{}}
    }}

    async function fetchRaceControl() {{
      try {{
        const since = encodeURIComponent(state.rcSinceIso);
        const data = await fetchJson(`${{apiBase}}/race_control?session_key=latest&date>${{since}}`);
        if (!Array.isArray(data) || !data.length) return;
        let latest = state.rcSinceIso;
        data.forEach(d => {{ if (d.date && d.date > latest) latest = d.date; }});
        state.rcSinceIso = latest;
        state.raceControlMessages.push(...data);
        state.raceControlMessages = state.raceControlMessages.slice(-50);
        renderRaceControl();
      }} catch(e) {{}}
    }}

    async function fetchStints() {{
      try {{
        const data = await fetchJson(`${{apiBase}}/stints?session_key=latest`);
        const byDriver = new Map();
        data.forEach(d => {{ if (!byDriver.has(d.driver_number) || d.stint_number > (byDriver.get(d.driver_number).stint_number||0)) byDriver.set(d.driver_number, d); }});
        byDriver.forEach((d, dn) => upsertDriver(dn, {{ compound: d.compound, tyre_age: d.tyre_age_at_start }}, ));
      }} catch(e) {{}}
    }}

    async function fetchLaps() {{
      try {{
        const data = await fetchJson(`${{apiBase}}/laps?session_key=latest`);
        const byDriver = new Map();
        data.forEach(d => {{ if (d.lap_duration != null) {{ if (!byDriver.has(d.driver_number) || d.lap_number > (byDriver.get(d.driver_number).lap_number||0)) byDriver.set(d.driver_number, d); }} }});
        byDriver.forEach((d, dn) => upsertDriver(dn, {{ last_lap: d.lap_duration, lap_number: d.lap_number, s1: d.duration_sector_1, s2: d.duration_sector_2, s3: d.duration_sector_3, is_pit_out: d.is_pit_out_lap }}));
      }} catch(e) {{}}
    }}

    function renderWeather() {{
      const w = state.weather;
      if (!w) return;
      const parts = [];
      if (w.track_temperature != null) parts.push(`🌡 Track <b style="color:#fff">${{parseFloat(w.track_temperature).toFixed(1)}}°C</b> Air <b style="color:#fff">${{parseFloat(w.air_temperature).toFixed(1)}}°C</b>`);
      if (w.humidity != null) parts.push(`💧 <b style="color:#fff">${{parseFloat(w.humidity).toFixed(0)}}%</b>`);
      if (w.wind_speed != null) parts.push(`💨 <b style="color:#fff">${{parseFloat(w.wind_speed).toFixed(1)}}m/s</b>`);
      if (w.rainfall) parts.push(`<span style="color:#74b9ff;font-weight:700;">🌧 Rain</span>`);
      weatherStripEl.innerHTML = parts.join('  ·  ');
    }}

    const RC_FLAG_COLORS = {{ 'RED': '#e74c3c', 'SAFETY CAR': '#e67e22', 'VIRTUAL SAFETY CAR': '#f1c40f', 'YELLOW': '#f39c12', 'DOUBLE YELLOW': '#e67e22', 'CLEAR': '#27ae60' }};
    function renderRaceControl() {{
      const msgs = state.raceControlMessages;
      if (!msgs.length) {{ rcBannerEl.style.display='none'; return; }}
      const significant = [...msgs].reverse().find(m => m.flag && m.flag !== 'GREEN' && m.flag !== 'CHEQUERED') || msgs[msgs.length-1];
      if (!significant) {{ rcBannerEl.style.display='none'; return; }}
      const flag = (significant.flag || '').toUpperCase();
      const color = RC_FLAG_COLORS[flag] || '#555';
      const label = flag || significant.category || '';
      const msg = significant.message || '';
      rcBannerEl.style.display = 'block';
      rcBannerEl.style.background = color;
      rcBannerEl.textContent = label ? `${{label}}${{msg ? '  —  ' + msg : ''}}` : msg;
    }}

    function renderBoard() {{
      const drivers = Array.from(state.drivers.values()).sort((a,b) => (a.position||999)-(b.position||999));
      boardTitleEl.textContent = `Live Classification  (${{drivers.filter(d=>Number.isFinite(d.x)&&Number.isFinite(d.y)).length}} on track)`;
      boardEl.innerHTML = "";
      drivers.forEach((item, idx) => {{
        const row = document.createElement("div");
        const tyreColor = {{ 'SOFT':'#e74c3c', 'MEDIUM':'#f1c40f', 'HARD':'#ecf0f1', 'INTER':'#2ecc71', 'WET':'#3498db' }}[item.compound?.toUpperCase()] || '#888';
        const drsActive = (item.drs ?? 0) >= 10;
        row.style.cssText = "display:grid;grid-template-columns:28px 46px 1fr 74px 80px 44px 28px 36px;gap:8px;align-items:center;padding:6px 10px;background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.06);border-radius:10px;font-size:13px;";
        row.innerHTML = `
          <div style="font-weight:800;color:#fff;">P${{item.position||idx+1}}</div>
          <div style="font-weight:800;color:${{safeColor(item.color)}};">${{htmlEsc(item.driver||String(item.driver_number))}}</div>
          <div style="color:#b7c2cf;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:12px;">${{htmlEsc(item.team||"")}}</div>
          <div style="color:#fff;font-family:ui-monospace,monospace;">${{fmt2(item.gap_sec)}}</div>
          <div style="color:#d8dee9;font-family:ui-monospace,monospace;">${{fmtLap(item.last_lap)}}</div>
          <div style="display:flex;align-items:center;gap:3px;">
            ${{item.compound ? `<span style="width:10px;height:10px;border-radius:50%;background:${{tyreColor}};display:inline-block;"></span><span style="font-size:10px;color:#aaa;">${{htmlEsc(item.compound[0])}}</span>` : '<span style="color:#555;font-size:11px;">--</span>'}}
          </div>
          <div style="color:${{drsActive?'#2ecc71':'#555'}};font-size:11px;font-weight:700;">${{drsActive?'DRS':''}}</div>
          <div style="color:#a7b2bf;font-family:ui-monospace,monospace;font-size:11px;">L${{item.lap_number||0}}</div>
        `;
        boardEl.appendChild(row);
      }});
    }}

    function renderCarData() {{
      const drivers = Array.from(state.drivers.values())
        .filter(d => d.speed != null || d.throttle != null)
        .sort((a,b) => (a.position||999)-(b.position||999));
      carDataEl.innerHTML = "";
      drivers.forEach(item => {{
        const th = Math.round(item.throttle ?? 0);
        const br = Math.round(item.brake ?? 0);
        const spd = Math.round(item.speed ?? 0);
        const rpm = Math.round(item.rpm ?? 0);
        const gear = item.gear ?? '-';
        const drsOn = (item.drs ?? 0) >= 10;
        const row = document.createElement("div");
        row.style.cssText = "padding:7px 10px;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.05);border-radius:9px;";
        row.innerHTML = `
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:5px;">
            <span style="font-weight:800;color:${{safeColor(item.color)}};font-size:14px;">${{htmlEsc(item.driver||String(item.driver_number))}}</span>
            <span style="font-family:ui-monospace,monospace;font-size:13px;color:#fff;">${{spd}} km/h</span>
            <span style="font-family:ui-monospace,monospace;font-size:12px;color:#a7b2bf;">G${{gear}}</span>
            <span style="font-family:ui-monospace,monospace;font-size:11px;color:#a7b2bf;">${{rpm}} rpm</span>
            ${{drsOn ? '<span style="color:#2ecc71;font-size:11px;font-weight:700;">DRS</span>' : ''}}
          </div>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:4px;">
            <div>
              <div style="font-size:10px;color:#a7b2bf;margin-bottom:2px;">THROTTLE ${{th}}%</div>
              <div style="background:#1a1a2e;border-radius:3px;height:6px;overflow:hidden;">
                <div style="height:100%;width:${{th}}%;background:linear-gradient(90deg,#27ae60,${{th>80?'#2ecc71':'#27ae60'}});transition:width 0.4s;"></div>
              </div>
            </div>
            <div>
              <div style="font-size:10px;color:#a7b2bf;margin-bottom:2px;">BRAKE ${{br}}%</div>
              <div style="background:#1a1a2e;border-radius:3px;height:6px;overflow:hidden;">
                <div style="height:100%;width:${{br}}%;background:linear-gradient(90deg,#c0392b,${{br>60?'#e74c3c':'#c0392b'}});transition:width 0.4s;"></div>
              </div>
            </div>
          </div>
        `;
        carDataEl.appendChild(row);
      }});
    }}

    function renderLapTimes() {{
      const drivers = Array.from(state.drivers.values())
        .filter(d => d.last_lap != null)
        .sort((a,b) => (a.last_lap||999)-(b.last_lap||999));
      lapTimesEl.innerHTML = "";
      drivers.forEach((item, idx) => {{
        const row = document.createElement("div");
        row.style.cssText = "padding:5px 9px;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.05);border-radius:8px;display:flex;justify-content:space-between;align-items:center;";
        const s1c = item.s1 != null ? `<span style="color:#a7b2bf;font-size:11px;">S1 ${{item.s1.toFixed(3)}}</span>` : '';
        const s2c = item.s2 != null ? `<span style="color:#a7b2bf;font-size:11px;">S2 ${{item.s2.toFixed(3)}}</span>` : '';
        const s3c = item.s3 != null ? `<span style="color:#a7b2bf;font-size:11px;">S3 ${{item.s3.toFixed(3)}}</span>` : '';
        row.innerHTML = `
          <span style="font-weight:700;color:${{safeColor(item.color)}};min-width:36px;">${{htmlEsc(item.driver||String(item.driver_number))}}</span>
          <span style="font-family:ui-monospace,monospace;font-size:13px;color:${{idx===0?'#a29bfe':'#fff'}};">${{fmtLap(item.last_lap)}}</span>
          <span style="display:flex;gap:6px;">${{s1c}}${{s2c}}${{s3c}}</span>
        `;
        lapTimesEl.appendChild(row);
      }});
    }}

    function renderMap() {{
      svg.innerHTML = "";
      const trackPoints = buildTrackPoints();
      currentProject = projectFactory(trackPoints);

      const tp = document.createElementNS(svgNS, "polyline");
      tp.setAttribute("points", trackPoints.map(currentProject).map(p=>`${{p.x}},${{p.y}}`).join(" "));
      tp.setAttribute("fill","none"); tp.setAttribute("stroke","#95a5a6"); tp.setAttribute("stroke-width","5");
      tp.setAttribute("stroke-linecap","round"); tp.setAttribute("stroke-linejoin","round");
      svg.appendChild(tp);

      const onTrack = Array.from(state.drivers.values())
        .filter(d => Number.isFinite(d.x) && Number.isFinite(d.y))
        .sort((a,b) => (a.position||999)-(b.position||999));

      onTrack.forEach(item => {{
        const projected = currentProject(item);
        const g = document.createElementNS(svgNS, "g");
        const halo = document.createElementNS(svgNS, "circle");
        halo.setAttribute("r","16"); halo.setAttribute("fill", safeColor(item.color)); halo.setAttribute("opacity","0.18");
        g.appendChild(halo);
        const circle = document.createElementNS(svgNS, "circle");
        circle.setAttribute("r","9"); circle.setAttribute("fill", safeColor(item.color));
        circle.setAttribute("stroke","#ffffff"); circle.setAttribute("stroke-width","1.5");
        g.appendChild(circle);
        const label = document.createElementNS(svgNS, "text");
        label.textContent = (item.driver || String(item.driver_number)).substring(0,3);
        label.setAttribute("fill","#ffffff"); label.setAttribute("font-size","15");
        label.setAttribute("font-family","system-ui, sans-serif"); label.setAttribute("font-weight","700");
        label.setAttribute("text-anchor","middle"); label.setAttribute("x","0"); label.setAttribute("y","-20");
        g.appendChild(label);
        if (item.speed != null) {{
          const spd = document.createElementNS(svgNS, "text");
          spd.textContent = `${{Math.round(item.speed)}}`;
          spd.setAttribute("fill","#a7b2bf"); spd.setAttribute("font-size","10");
          spd.setAttribute("text-anchor","middle"); spd.setAttribute("x","0"); spd.setAttribute("y","22");
          g.appendChild(spd);
        }}
        g.setAttribute("transform",`translate(${{projected.x}},${{projected.y}})`);
        svg.appendChild(g);
      }});

      const all = Array.from(state.drivers.values()).sort((a,b)=>(a.position||999)-(b.position||999));
      for (let i=1; i<all.length; i++) {{
        const item=all[i], ahead=all[i-1];
        if (Number.isFinite(item.x)&&Number.isFinite(item.y)&&Number.isFinite(ahead.x)&&Number.isFinite(ahead.y)) {{
          const dx=ahead.x-item.x, dy=ahead.y-item.y;
          item.gap_m = Math.sqrt(dx*dx+dy*dy);
        }}
      }}
      renderBoard();
      renderCarData();
      renderLapTimes();

      const nextPos = {{}};
      onTrack.forEach(item => {{ nextPos[item.driver_number] = currentProject(item); }});
      localStorage.setItem(storageKey, JSON.stringify(nextPos));
    }}

    let tickCount = 0;
    async function tick() {{
      try {{
        statusEl.textContent = "Updating...";
        await fetchLocations();
        await fetchCarData();
        await Promise.allSettled([fetchPositions(), fetchIntervals()]);
        if (tickCount % 5 === 0) await Promise.allSettled([fetchStints(), fetchLaps(), fetchWeather(), fetchRaceControl()]);
        tickCount++;
        renderMap();
        statusEl.textContent = state.useFallbackTrack ? "Reference track · OpenF1 live" : "OpenF1 GPS track · live";
      }} catch (err) {{
        if (err.status === 401) {{
          statusEl.textContent = "OpenF1 live requires API key. Set OPENF1_API_KEY env var.";
        }} else {{
          statusEl.textContent = `OpenF1 error: ${{err.message}}`;
        }}
      }}
      setTimeout(tick, 2000);
    }}

    Promise.allSettled([fetchSessionMeta(), fetchDrivers(), fetchPositions(), fetchIntervals(), fetchLocations(), fetchStints(), fetchLaps(), fetchWeather(), fetchRaceControl()]).then(() => {{
      renderMap();
      tick();
    }});
    </script>
    """

    st.iframe(html, height=2400)


TYRE_COLORS = {
    "SOFT": "#e10600", "MEDIUM": "#ffd700", "HARD": "#1a1a1a",
    "INTERMEDIATE": "#00a550", "WET": "#0067ff", "UNKNOWN": "#ccccdd",
}

def _plotly_dark_layout(fig, height=500, title=None):
    """F1 premium light aesthetic — white surface, red accents, precision grid."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FAFAFA",
        font=dict(family="'Inter', system-ui, sans-serif", color="#6B6B78", size=11),
        title=dict(
            text=f"<b>{title}</b>" if title else None,
            font=dict(size=12, color="#0A0A10", family="'Inter', sans-serif"),
            x=0.01, xanchor="left",
        ) if title else None,
        margin=dict(l=44, r=12, t=36 if title else 12, b=36),
        legend=dict(
            bgcolor="rgba(255,255,255,0.95)",
            bordercolor="rgba(0,0,0,0.08)",
            borderwidth=1,
            font=dict(size=11, color="#4A4A58", family="'Inter', sans-serif"),
        ),
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor="#e10600",
            font=dict(size=12, color="#0A0A10", family="'JetBrains Mono', monospace"),
        ),
    )
    fig.update_xaxes(
        gridcolor="rgba(0,0,0,0.06)",
        gridwidth=1,
        zerolinecolor="rgba(0,0,0,0.10)",
        tickfont=dict(size=10, color="#6B6B78", family="'Inter', sans-serif"),
        title_font=dict(size=10, color="#6B6B78", family="'Inter', sans-serif"),
        showline=True, linecolor="rgba(0,0,0,0.08)",
    )
    fig.update_yaxes(
        gridcolor="rgba(0,0,0,0.06)",
        gridwidth=1,
        zerolinecolor="rgba(0,0,0,0.10)",
        tickfont=dict(size=10, color="#6B6B78", family="'Inter', sans-serif"),
        title_font=dict(size=10, color="#6B6B78", family="'Inter', sans-serif"),
        showline=True, linecolor="rgba(0,0,0,0.08)",
    )
    return fig


def render_telemetry_tab(track_csv, driver_colors):
    st.markdown('<div class="f1-section"><span class="f1-section-label">DRIVER TELEMETRY</span></div>', unsafe_allow_html=True)
    try:
        raw = pd.read_csv(track_csv, low_memory=False)
        raw_cols = set(raw.columns)
        has_telemetry_channels = {"Speed", "Throttle", "Brake", "nGear", "RPM", "Distance"}.issubset(raw_cols)
    except Exception:
        raw = None
        has_telemetry_channels = False

    if not has_telemetry_channels or raw is None:
        st.info("Detailed telemetry channels (Speed, Throttle, Brake, Gear) not found in telemetry.csv. "
                "Re-run `build_session_csv.py` to include them.")
        return

    drivers_available = sorted(raw["Driver"].dropna().unique()) if "Driver" in raw.columns else []
    if not drivers_available:
        st.info("No driver data found.")
        return

    col1, col2, col3 = st.columns(3)
    with col1:
        sel_drivers = st.multiselect("Drivers", drivers_available,
                                     default=drivers_available[:2] if len(drivers_available) >= 2 else drivers_available,
                                     max_selections=4)
    with col2:
        laps_available = [l for l in sorted(raw["LapNumber"].dropna().unique().astype(int)) if l > 0] if "LapNumber" in raw.columns else []
        sel_lap = st.selectbox("Lap", laps_available, index=0) if laps_available else None
    with col3:
        smooth = st.slider("Smoothing (pts)", 1, 30, 5)

    if not sel_drivers or sel_lap is None:
        return

    lap_data = raw[(raw["LapNumber"] == sel_lap) & (raw["Driver"].isin(sel_drivers))].copy()
    if lap_data.empty:
        st.warning("No data for that lap/driver combination.")
        return

    for c in ("Speed", "Throttle", "Brake", "nGear", "RPM", "DRS", "Distance"):
        if c in lap_data.columns:
            lap_data[c] = pd.to_numeric(lap_data[c], errors="coerce")

    rows = 5
    titles = ["Speed (km/h)", "Throttle (%)", "Brake (%)", "Gear", "RPM"]
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, subplot_titles=titles,
                        row_heights=[0.32, 0.14, 0.14, 0.14, 0.26], vertical_spacing=0.04)

    for drv in sel_drivers:
        d = lap_data[lap_data["Driver"] == drv].sort_values("Distance")
        if d.empty:
            continue
        color = driver_colors.get(drv, "#aaaaaa")
        x = d["Distance"]

        def sma(s): return s.rolling(smooth, min_periods=1, center=True).mean()

        if "Speed" in d.columns:
            fig.add_trace(go.Scatter(x=x, y=sma(d["Speed"]), name=drv, line=dict(color=color, width=2), legendgroup=drv), row=1, col=1)
        if "Throttle" in d.columns:
            fig.add_trace(go.Scatter(x=x, y=sma(d["Throttle"]), name=drv, line=dict(color=color, width=1.5), legendgroup=drv, showlegend=False), row=2, col=1)
        if "Brake" in d.columns:
            brake_vals = pd.to_numeric(d["Brake"], errors="coerce").fillna(0)
            brake_vals = brake_vals.apply(lambda v: 100.0 if v == 1 or v is True else (v if v > 1 else v * 100))
            fig.add_trace(go.Scatter(x=x, y=sma(brake_vals), name=drv, line=dict(color=color, width=1.5), legendgroup=drv, showlegend=False), row=3, col=1)
        if "nGear" in d.columns:
            fig.add_trace(go.Scatter(x=x, y=d["nGear"], name=drv, line=dict(color=color, width=1.5, shape="hv"), legendgroup=drv, showlegend=False), row=4, col=1)
        if "RPM" in d.columns:
            fig.add_trace(go.Scatter(x=x, y=sma(d["RPM"]), name=drv, line=dict(color=color, width=1.5), legendgroup=drv, showlegend=False), row=5, col=1)

    fig.update_yaxes(title_text="km/h", row=1, col=1)
    fig.update_yaxes(title_text="%", range=[0, 105], row=2, col=1)
    fig.update_yaxes(title_text="%", range=[0, 105], row=3, col=1)
    fig.update_yaxes(title_text="Gear", dtick=1, row=4, col=1)
    fig.update_xaxes(title_text="Distance (m)", row=5, col=1)
    _plotly_dark_layout(fig, height=900)
    st.plotly_chart(fig, use_container_width=True)


def render_lap_times_tab(track_csv, driver_colors):
    st.markdown('<div class="f1-section"><span class="f1-section-label">LAP TIME ANALYSIS</span></div>', unsafe_allow_html=True)
    lap_sum = load_aux_lap_summary(track_csv)

    if lap_sum is None:
        st.info("No `lap_summary.csv` found. Re-run `build_session_csv.py` to generate it.")
        try:
            raw = pd.read_csv(track_csv, low_memory=False,
                              usecols=lambda c: c in {"Driver", "LapNumber", "LapTimeSeconds",
                                                       "PitInTime", "PitOutTime", "Compound", "Team"})
            lap_sum = (raw.groupby(["Driver", "LapNumber"], as_index=False)
                       .agg(LapTimeSeconds=("LapTimeSeconds", "max")))
        except Exception:
            return

    if lap_sum is None or lap_sum.empty:
        return

    drivers = sorted(lap_sum["Driver"].dropna().unique()) if "Driver" in lap_sum.columns else []
    sel = st.multiselect("Drivers", drivers, default=drivers[:5], key="lap_drv_sel")
    if not sel:
        sel = drivers

    df = lap_sum[lap_sum["Driver"].isin(sel)].copy()
    if df.empty:
        return

    st.markdown('<div class="f1-section" style="margin-top:8px;"><span class="f1-section-label">Lap Time Evolution</span></div>', unsafe_allow_html=True)
    fig = go.Figure()
    has_pit = "PitInTime" in df.columns
    for drv in sel:
        d = df[df["Driver"] == drv].sort_values("LapNumber")
        if d.empty:
            continue
        color = driver_colors.get(drv, "#aaaaaa")
        mask_normal = d["LapTimeSeconds"].notna()
        fig.add_trace(go.Scatter(
            x=d.loc[mask_normal, "LapNumber"], y=d.loc[mask_normal, "LapTimeSeconds"],
            mode="lines+markers", name=drv,
            line=dict(color=color, width=2), marker=dict(size=5),
        ))
        if has_pit:
            pit_laps = d[d["PitInTime"].notna() & d["LapTimeSeconds"].notna()]
            if not pit_laps.empty:
                fig.add_trace(go.Scatter(
                    x=pit_laps["LapNumber"], y=pit_laps["LapTimeSeconds"],
                    mode="markers", name=f"{drv} pit",
                    marker=dict(color=color, size=12, symbol="triangle-up"),
                    showlegend=False,
                ))
    fig.update_yaxes(title_text="Lap time (s)")
    fig.update_xaxes(title_text="Lap")
    _plotly_dark_layout(fig, height=400)
    st.plotly_chart(fig, use_container_width=True)

    s_cols = [c for c in ("Sector1TimeSeconds", "Sector2TimeSeconds", "Sector3TimeSeconds") if c in df.columns]
    if s_cols:
        st.markdown('<div class="f1-section" style="margin-top:8px;"><span class="f1-section-label">Best Sector Times</span></div>', unsafe_allow_html=True)
        best = (df[df["Driver"].isin(sel)]
                .groupby("Driver")[s_cols + (["LapTimeSeconds"] if "LapTimeSeconds" in df.columns else [])]
                .min()
                .reset_index()
                .rename(columns={"Sector1TimeSeconds": "S1 (s)", "Sector2TimeSeconds": "S2 (s)",
                                 "Sector3TimeSeconds": "S3 (s)", "LapTimeSeconds": "Best Lap (s)"}))
        best = best.sort_values("Best Lap (s)" if "Best Lap (s)" in best.columns else best.columns[1])
        _num = [c for c in best.columns if best[c].dtype == float]
        def _hl_fastest(s):
            return ['color:#e10600;font-weight:700' if v == s.min() else '' for v in s]
        st.dataframe(
            best.style.format({c: "{:.3f}" for c in _num}).apply(_hl_fastest, subset=_num),
            use_container_width=True, hide_index=True)

    spd_cols = [c for c in ("SpeedI1", "SpeedI2", "SpeedFL", "SpeedST") if c in df.columns]
    if spd_cols:
        st.markdown('<div class="f1-section" style="margin-top:8px;"><span class="f1-section-label">Speed Trap Peaks</span></div>', unsafe_allow_html=True)
        spd_best = (df[df["Driver"].isin(sel)]
                    .groupby("Driver")[spd_cols].max().reset_index()
                    .sort_values(spd_cols[0], ascending=False))
        st.dataframe(spd_best.style.format({c: "{:.1f}" for c in spd_cols}),
                     use_container_width=True, hide_index=True)

    if "LapTimeSeconds" in df.columns:
        st.markdown('<div class="f1-section" style="margin-top:8px;"><span class="f1-section-label">Lap Delta to Fastest</span></div>', unsafe_allow_html=True)
        fastest_per_lap = df.groupby("LapNumber")["LapTimeSeconds"].min()
        df2 = df.copy()
        df2["Delta"] = df2.apply(
            lambda r: r["LapTimeSeconds"] - fastest_per_lap.get(r["LapNumber"], r["LapTimeSeconds"]), axis=1)
        fig2 = go.Figure()
        for drv in sel:
            d = df2[df2["Driver"] == drv].sort_values("LapNumber")
            color = driver_colors.get(drv, "#aaaaaa")
            fig2.add_trace(go.Bar(x=d["LapNumber"], y=d["Delta"], name=drv,
                                  marker_color=color, opacity=0.75))
        fig2.update_layout(barmode="group")
        fig2.update_yaxes(title_text="Delta (s)")
        fig2.update_xaxes(title_text="Lap")
        _plotly_dark_layout(fig2, height=350)
        st.plotly_chart(fig2, use_container_width=True)


def render_tyre_strategy_tab(track_csv, driver_colors):
    st.markdown('<div class="f1-section"><span class="f1-section-label">TYRE STRATEGY</span></div>', unsafe_allow_html=True)
    lap_sum = load_aux_lap_summary(track_csv)

    if lap_sum is None:
        try:
            raw = pd.read_csv(track_csv, low_memory=False,
                              usecols=lambda c: c in {"Driver", "LapNumber", "Compound",
                                                       "TyreLife", "PitInTime", "PitOutTime",
                                                       "OfficialPosition"})
            lap_sum = (raw.groupby(["Driver", "LapNumber"], as_index=False)
                       .agg(Compound=("Compound", "last"),
                            TyreLife=("TyreLife", "last"),
                            PitInTime=("PitInTime", "last"),
                            OfficialPosition=("OfficialPosition", "last")))
        except Exception:
            st.info("No tyre data available. Re-run `build_session_csv.py`.")
            return

    if lap_sum is None or lap_sum.empty or "Compound" not in lap_sum.columns:
        st.info("No compound data found in lap summary.")
        return

    lap_sum["LapNumber"] = pd.to_numeric(lap_sum["LapNumber"], errors="coerce")
    lap_sum = lap_sum.dropna(subset=["LapNumber", "Driver"]).copy()

    # ── Compound inference ──────────────────────────────────────────────────
    # Some datasets (FastF1) omit compound data for the first stint when the
    # tyre source stream isn't available.  Strategy: for each driver, find the
    # first lap where a known compound appears with TyreLife ≤ 2 (fresh rubber
    # after a pit) — all NaN laps BEFORE that point were on a different compound.
    # We label them "SOFT" (the most common missing compound in modern F1 races).
    # Any remaining NaN rows are forward-filled then backward-filled so that
    # mid-stint gaps also inherit the right compound.
    lap_sum = lap_sum.sort_values(["Driver", "LapNumber"])
    if "TyreLife" in lap_sum.columns:
        lap_sum["TyreLife"] = pd.to_numeric(lap_sum["TyreLife"], errors="coerce")

    def _fill_compound(grp):
        grp = grp.copy().sort_values("LapNumber")
        # Find the first lap where compound is known and tyre is (nearly) fresh
        tyre_life = grp.get("TyreLife") if "TyreLife" in grp.columns else None
        known = grp["Compound"].notna()
        if tyre_life is not None:
            fresh_known = known & (tyre_life <= 3)
        else:
            fresh_known = known
        if fresh_known.any():
            first_fresh_lap = grp.loc[fresh_known, "LapNumber"].min()
            # Laps before first fresh-known stint: fill as SOFT
            pre_mask = grp["LapNumber"] < first_fresh_lap
            grp.loc[pre_mask & ~known, "Compound"] = "SOFT"
        # Forward-fill within stints, then backward-fill any leading NaN
        grp["Compound"] = grp["Compound"].ffill().bfill()
        return grp

    # Use an explicit loop to avoid groupby.apply column-exclusion issues
    _chunks = []
    for _drv, _grp in lap_sum.groupby("Driver", sort=False):
        _chunks.append(_fill_compound(_grp))
    if not _chunks:
        st.info("No driver lap data available for tyre strategy.")
        return
    lap_sum = pd.concat(_chunks, ignore_index=True)
    # ────────────────────────────────────────────────────────────────────────

    if "OfficialPosition" in lap_sum.columns:
        pos_map = (lap_sum.groupby("Driver")["OfficialPosition"]
                   .apply(lambda s: pd.to_numeric(s, errors="coerce").min()))
        driver_order = pos_map.sort_values().index.tolist()
    else:
        driver_order = sorted(lap_sum["Driver"].unique())

    fig = go.Figure()
    # Always show the full tyre legend (not just compounds used this session).
    # Anchor the legend-only traces to a real driver category with no bar (x=None)
    # so they don't disturb the categorical y-axis or the stint bars.
    _legend_anchor = driver_order[0] if driver_order else 0
    for _cmp in ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"):
        fig.add_trace(go.Bar(
            x=[None], y=[_legend_anchor], orientation="h",
            marker_color=TYRE_COLORS[_cmp],
            name=_cmp, legendgroup=_cmp, showlegend=True, hoverinfo="skip",
        ))
    for i, drv in enumerate(driver_order):
        d = lap_sum[lap_sum["Driver"] == drv].sort_values("LapNumber").copy()
        if d.empty:
            continue
        # NaN-safe stint grouping: fill UNKNOWN so consecutive NaN rows merge
        d["_cmp_filled"] = d["Compound"].fillna("UNKNOWN")
        d["StintID"] = (d["_cmp_filled"] != d["_cmp_filled"].shift()).cumsum()
        for _, stint in d.groupby("StintID"):
            compound = str(stint["_cmp_filled"].iloc[0]).upper()
            color = TYRE_COLORS.get(compound, TYRE_COLORS["UNKNOWN"])
            lap_start = int(stint["LapNumber"].min())
            lap_end = int(stint["LapNumber"].max())
            age = stint["TyreLife"].max() if "TyreLife" in stint.columns and stint["TyreLife"].notna().any() else ""
            label = f"{compound[0]} L{lap_start}-{lap_end}" + (f" ({int(age)} laps)" if age != "" else "")
            fig.add_trace(go.Bar(
                x=[lap_end - lap_start + 1],
                y=[drv],
                base=[lap_start - 1],
                orientation="h",
                marker_color=color,
                name=compound,
                legendgroup=compound,
                showlegend=False,
                hovertemplate=f"{drv} · {label}<extra></extra>",
                text=label if (lap_end - lap_start) >= 2 else "",
                textposition="inside",
                insidetextanchor="middle",
            ))

    fig.update_layout(barmode="stack")
    fig.update_xaxes(title_text="Lap")
    fig.update_yaxes(title_text="Driver", autorange="reversed")
    _plotly_dark_layout(fig, height=max(300, len(driver_order) * 32 + 80), title="Stint Map")
    st.plotly_chart(fig, use_container_width=True)

    if "PitInTime" in lap_sum.columns:
        pit_df = lap_sum[lap_sum["PitInTime"].notna()].copy()
        if not pit_df.empty:
            st.markdown("#### Pit Stop Laps")
            fig2 = go.Figure()
            for drv in driver_order:
                d = pit_df[pit_df["Driver"] == drv]
                if d.empty:
                    continue
                color = driver_colors.get(drv, "#aaaaaa")
                fig2.add_trace(go.Scatter(
                    x=d["LapNumber"], y=[drv] * len(d),
                    mode="markers+text",
                    marker=dict(color=color, size=14, symbol="diamond"),
                    text=d["LapNumber"].astype(int).astype(str),
                    textposition="top center",
                    name=drv,
                ))
            fig2.update_xaxes(title_text="Lap")
            _plotly_dark_layout(fig2, height=max(250, len(driver_order) * 28 + 80), title="Pit Stop Laps")
            st.plotly_chart(fig2, use_container_width=True)


def render_weather_tab(track_csv, live_weather_meta=None):
    st.markdown('<div class="f1-section"><span class="f1-section-label">WEATHER DATA</span></div>', unsafe_allow_html=True)
    weather_df = load_aux_weather(track_csv)

    if live_weather_meta:
        w = live_weather_meta
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Track Temp", f"{float(w['track_temp']):.1f} °C" if w.get("track_temp") is not None else "—")
        c1.metric("Air Temp", f"{float(w['air_temp']):.1f} °C" if w.get("air_temp") is not None else "—")
        c2.metric("Humidity", f"{float(w['humidity']):.0f} %" if w.get("humidity") is not None else "—")
        c3.metric("Wind Speed", f"{float(w['wind_speed']):.1f} m/s" if w.get("wind_speed") is not None else "—")
        c4.metric("Rainfall", "Yes" if w.get("rainfall") else "No")
        st.divider()

    if weather_df is None:
        st.info("No `weather.csv` found. Re-run `build_session_csv.py` to capture weather data.")
        return

    time_col = None
    for candidate in ("Time", "SessionTime", "TimeSeconds"):
        if candidate in weather_df.columns:
            time_col = candidate
            break

    if time_col:
        weather_df["_seconds"] = weather_df[time_col].apply(parse_seconds)
        x = weather_df["_seconds"]
        x_label = "Session time (s)"
    else:
        x = weather_df.index
        x_label = "Sample"

    if "TrackTemp" in weather_df.columns or "AirTemp" in weather_df.columns:
        fig = go.Figure()
        if "TrackTemp" in weather_df.columns:
            fig.add_trace(go.Scatter(x=x, y=weather_df["TrackTemp"], name="Track Temp",
                                     line=dict(color="#e10600", width=2.5),
                                     fill="tozeroy", fillcolor="rgba(225,6,0,0.06)"))
        if "AirTemp" in weather_df.columns:
            fig.add_trace(go.Scatter(x=x, y=weather_df["AirTemp"], name="Air Temp",
                                     line=dict(color="#0050CC", width=2),
                                     fill="tozeroy", fillcolor="rgba(0,80,204,0.05)"))
        fig.update_yaxes(title_text="°C")
        fig.update_xaxes(title_text=x_label)
        _plotly_dark_layout(fig, height=300, title="Temperature")
        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        if "Humidity" in weather_df.columns:
            fig2 = go.Figure(go.Scatter(x=x, y=weather_df["Humidity"], name="Humidity",
                                         line=dict(color="#6B6B78", width=2), fill="tozeroy",
                                         fillcolor="rgba(107,107,120,0.08)"))
            fig2.update_yaxes(title_text="%", range=[0, 105])
            fig2.update_xaxes(title_text=x_label)
            _plotly_dark_layout(fig2, height=250, title="Humidity")
            st.plotly_chart(fig2, use_container_width=True)
    with col2:
        if "WindSpeed" in weather_df.columns:
            fig3 = go.Figure(go.Scatter(x=x, y=weather_df["WindSpeed"], name="Wind Speed",
                                         line=dict(color="#c9a227", width=2),
                                         fill="tozeroy", fillcolor="rgba(184,134,11,0.07)"))
            fig3.update_yaxes(title_text="m/s")
            fig3.update_xaxes(title_text=x_label)
            _plotly_dark_layout(fig3, height=250, title="Wind Speed")
            st.plotly_chart(fig3, use_container_width=True)

    if "Rainfall" in weather_df.columns:
        fig4 = go.Figure(go.Bar(x=x, y=pd.to_numeric(weather_df["Rainfall"], errors="coerce").fillna(0),
                                 name="Rainfall", marker_color="#0050CC", opacity=0.75))
        fig4.update_yaxes(title_text="Rain (1=Yes)", range=[0, 1.2], dtick=1)
        fig4.update_xaxes(title_text=x_label)
        _plotly_dark_layout(fig4, height=200, title="Rainfall")
        st.plotly_chart(fig4, use_container_width=True)


def render_race_control_tab(track_csv, live_rc_messages=None):
    st.markdown('<div class="f1-section"><span class="f1-section-label">RACE CONTROL</span></div>', unsafe_allow_html=True)
    FLAG_COLORS = {
        "RED": "#e74c3c", "YELLOW": "#f39c12", "DOUBLE YELLOW": "#e67e22",
        "GREEN": "#27ae60", "BLUE": "#3498db", "BLACK": "#2c3e50",
        "CHEQUERED": "#ecf0f1", "SAFETY CAR": "#e67e22", "VIRTUAL SAFETY CAR": "#f1c40f",
        "CLEAR": "#27ae60",
    }

    rc_df = load_aux_race_control(track_csv)

    if live_rc_messages:
        st.markdown("**Live Messages**")
        for msg in reversed(live_rc_messages[-20:]):
            flag = str(msg.get("flag", "") or msg.get("Flag", "")).upper()
            color = FLAG_COLORS.get(flag, "#555")
            text = msg.get("message", msg.get("Message", ""))
            cat = msg.get("category", msg.get("Category", ""))
            st.markdown(
                f'<div style="padding:6px 12px;margin:3px 0;border-left:4px solid {color};'
                f'background:rgba(255,255,255,0.04);border-radius:4px;font-size:13px;">'
                f'<span style="color:{color};font-weight:700;">{flag or cat}</span>'
                f'{" — " + text if text else ""}</div>',
                unsafe_allow_html=True,
            )
        st.divider()

    if rc_df is None:
        st.info("No `race_control.csv` found. Re-run `build_session_csv.py` to capture race control messages.")
        return

    cats = sorted(rc_df["Category"].dropna().unique()) if "Category" in rc_df.columns else []
    flags = sorted(rc_df["Flag"].dropna().unique()) if "Flag" in rc_df.columns else []
    col1, col2 = st.columns(2)
    with col1:
        sel_cats = st.multiselect("Category", cats, default=cats, key="rc_cat")
    with col2:
        sel_flags = st.multiselect("Flag", flags, default=flags, key="rc_flag")

    filtered = rc_df.copy()
    if sel_cats and "Category" in filtered.columns:
        filtered = filtered[filtered["Category"].isin(sel_cats)]
    if sel_flags and "Flag" in filtered.columns:
        filtered = filtered[filtered["Flag"].isin(sel_flags)]

    if filtered.empty:
        st.info("No messages match the current filters.")
        return

    FLAG_CSS = {
        "RED": "rc-red", "YELLOW": "rc-yellow", "DOUBLE YELLOW": "rc-yellow",
        "GREEN": "rc-green", "CLEAR": "rc-green", "CHEQUERED": "rc-green",
        "BLUE": "rc-blue",
    }
    CAT_CSS = {"SafetyCar": "rc-sc"}
    PILL_STYLE = {
        "RED":            ("#e10600","#fff"),
        "YELLOW":         ("#FFD700","#000"),
        "DOUBLE YELLOW":  ("#FFD700","#000"),
        "GREEN":          ("#39B54A","#fff"),
        "BLUE":           ("#0067FF","#fff"),
        "CHEQUERED":      ("#F0F0F5","#000"),
        "CLEAR":          ("#39B54A","#fff"),
        "SAFETY CAR":     ("#FF8C00","#000"),
    }
    for _, row in filtered.iloc[::-1].iterrows():
        flag = str(row.get("Flag", "") or "").upper().strip()
        cat  = str(row.get("Category", "") or "").strip()
        css  = FLAG_CSS.get(flag, "") or CAT_CSS.get(cat, "")
        time_val = str(row.get("Time", "")).split(".")[0]
        msg_text = str(row.get("Message", ""))
        sector   = row.get("Sector", "")
        sec_str  = f" · Sector {int(sector)}" if pd.notna(sector) and str(sector).strip() not in ("", "nan") else ""
        pill_bg, pill_fg = PILL_STYLE.get(flag, ("#2A2A36","#9999A8"))
        flag_pill = f'<span style="padding:1px 7px;border-radius:2px;background:{pill_bg};color:{pill_fg};font-size:8px;font-weight:700;letter-spacing:0.1em;font-family:Inter,sans-serif;margin-right:6px;">{flag}</span>' if flag and flag not in ("NAN","NONE","") else ""
        st.markdown(f'''<div class="rc-message {css}" style="margin:3px 0;">
  <div style="font-family:JetBrains Mono,monospace;font-size:10px;color:#6B6B78;margin-bottom:3px;">{time_val}{sec_str}</div>
  <div style="font-family:Inter,sans-serif;font-size:12px;color:#0A0A10;">{flag_pill}{msg_text}</div>
</div>''', unsafe_allow_html=True)


_data_load_error = None
try:
    reference_track, reference_lookup = load_reference_data(TRACK_CSV)
    reference_profiles = load_reference_profiles(TRACK_CSV)
    session_header = load_session_header(TRACK_CSV)
    lap_distance = float(reference_track["Distance"].max())
except Exception as _exc:
    _data_load_error = str(_exc)
    reference_track = pd.DataFrame(columns=["Distance", "X", "Y"])
    reference_lookup = {}
    reference_profiles = {}
    session_header = {}
    lap_distance = 1.0

if _data_load_error:
    st.error(f"Could not load **{TRACK_CSV}**: {_data_load_error}")
    st.info(
        "Generate reference telemetry first:\n\n"
        "```\npython build_session_csv.py --year YEAR --event EVENT --session SESSION\n```"
        "\n\nExample:\n```\npython build_session_csv.py --year 2026 --event Monaco --session R\n```"
    )
    st.stop()

# Auto-detect: if the CSV has GPS + timestamp columns, default to replay mode
def _detect_default_mode():
    env = SESSION_MODE.lower()
    if env in ("replay", "openf1"):
        return env
    try:
        import pandas as _pd
        _s = _pd.read_csv(TRACK_CSV, nrows=3)
        if {"Date", "X", "Y", "Driver", "LapNumber"}.issubset(_s.columns):
            return "replay"
    except Exception:
        pass
    return "auto"

_default_mode = _detect_default_mode()
_mode_opts   = ["replay", "auto", "openf1"]
_mode_labels = {"auto": "🔴 Live Capture", "replay": "▶ Replay", "openf1": "📡 OpenF1 Live"}
_chosen_mode = st.sidebar.selectbox(
    "Session mode",
    _mode_opts,
    index=_mode_opts.index(st.session_state.get("app_mode", _default_mode)),
    format_func=lambda m: _mode_labels[m],
    key="app_mode",
)
is_replay_mode = _chosen_mode == "replay"
is_openf1_mode = _chosen_mode == "openf1"

# ── Sidebar ─────────────────────────────────────────────────────────────────
if is_replay_mode:
    replay_samples, replay_meta = load_replay_session(TRACK_CSV, sample_ms=200)
    is_qualifying_replay = str(replay_meta.get("session_info", {}).get("SessionName", "")).lower() == "qualifying"
    replay_phase = "All"
    if is_qualifying_replay:
        replay_phase = st.sidebar.selectbox("Replay phase", ["All", "Q1", "Q2", "Q3"], index=0)
        replay_samples, replay_meta = filter_replay_session(replay_samples, replay_meta, replay_phase)
    playback_rate = 1.0
    display_mode = "Replay"
    replay_info = replay_meta.get("session_info", {})
    session_summary = " | ".join(
        str(p) for p in (replay_info.get("Year"), replay_info.get("EventName"), replay_info.get("SessionName"))
        if p not in (None, "", "nan")
    )
    title_slot.title(session_summary or "Replay Driver Map")
elif is_openf1_mode:
    display_mode = "OpenF1 Live"
    title_slot.title("OpenF1 Live Driver Map")
else:
    refresh_rate = st.sidebar.slider("Live update interval (s)", 0.25, 5.0, 1.0, 0.25)
    display_mode = SESSION_MODE.replace("-", " ").title() if SESSION_MODE.lower() != "auto" else "Live Capture"

st.sidebar.subheader(f"Mode: {display_mode}")

sh = session_header
if any(sh.get(k) for k in ("Year", "EventName", "SessionName")):
    with st.sidebar.expander("Session Info", expanded=True):
        if sh.get("Year"):
            st.markdown(f"**Year:** {sh['Year']}")
        if sh.get("EventName"):
            st.markdown(f"**Event:** {sh['EventName']}")
        if sh.get("SessionName"):
            st.markdown(f"**Session:** {sh['SessionName']}")

with st.sidebar.expander("Tyre Compounds", expanded=False):
    for compound, color in TYRE_COLORS.items():
        st.markdown(
            f'<span style="display:inline-block;width:12px;height:12px;border-radius:50%;'
            f'background:{color};margin-right:6px;vertical-align:middle;"></span>{compound}',
            unsafe_allow_html=True,
        )

# ── Weather Banner ────────────────────────────────────────────────────────────
try:
    _bw_df = load_aux_weather(TRACK_CSV)
    if _bw_df is not None and not _bw_df.empty:
        _bw = _bw_df.iloc[-1]
        _at_raw  = float(_bw.get("AirTemp",  22)) if pd.notna(_bw.get("AirTemp"))      else 22.0
        _tt_raw  = float(_bw.get("TrackTemp",30)) if pd.notna(_bw.get("TrackTemp"))    else 30.0
        _hum_raw = float(_bw.get("Humidity", 55)) if pd.notna(_bw.get("Humidity"))     else 55.0
        _ws_raw  = float(_bw.get("WindSpeed", 0)) if pd.notna(_bw.get("WindSpeed"))    else 0.0
        _wd_raw  = int(_bw.get("WindDirection", 0)) if pd.notna(_bw.get("WindDirection")) else 0
        _rain    = bool(float(_bw.get("Rainfall", 0)) > 0) if pd.notna(_bw.get("Rainfall")) else False
        # Temperature: interpolate colour blue(cold)→red(hot) over 10°C–50°C range
        _t_pct   = max(0.0, min(1.0, (_at_raw - 10) / 40))
        _t_r, _t_b = int(_t_pct * 232), int(103 * (1 - _t_pct))
        _temp_color = f"rgb({_t_r},90,{_t_b})"
        _rain_icon  = '<span style="color:#0067FF;display:inline-block;animation:rainDrop 1s ease-in-out infinite;">🌧</span>' if _rain else '<span style="color:#39B54A;">☀</span>'
        st.markdown(f"""<div style="
          display:flex;align-items:center;gap:28px;
          padding:7px 20px;
          background:#FFFFFF;
          border-bottom:1px solid rgba(0,0,0,0.08);
          font-family:'JetBrains Mono',monospace;font-size:12px;
          position:sticky;top:0;z-index:100;
          box-shadow:0 1px 8px rgba(0,0,0,0.05);
        ">
          <span style="font-family:'Inter',sans-serif;font-size:9px;font-weight:600;
            letter-spacing:0.2em;color:#6B6B78;text-transform:uppercase;
            padding-right:12px;border-right:1px solid rgba(0,0,0,0.08);">WEATHER</span>
          {_rain_icon}
          <span style="color:#6B6B78;">AIR</span>&nbsp;<span style="color:{_temp_color};font-weight:600;">{_at_raw:.1f}°C</span>
          <span style="color:#6B6B78;">TRK</span>&nbsp;<span style="color:#e10600;font-weight:600;">{_tt_raw:.1f}°C</span>
          <span style="color:#6B6B78;">HUM</span>&nbsp;<span style="color:#0A0A10;">{_hum_raw:.0f}%</span>
          <span style="color:#6B6B78;">WIND</span>&nbsp;<span style="color:#0A0A10;">{_ws_raw:.1f} m/s</span>
          <span style="color:#6B6B78;">DIR</span>&nbsp;<span style="color:#0A0A10;display:inline-block;transform:rotate({_wd_raw}deg);transition:transform 1s;">↑</span>
        </div>""", unsafe_allow_html=True)
except Exception:
    pass

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab_map, tab_telemetry, tab_laps, tab_tyres, tab_weather, tab_rc = st.tabs([
    "Track Map", "Telemetry", "Lap Times", "Tyre Strategy", "Weather", "Race Control"
])

# ── Tab 1: Track Map ─────────────────────────────────────────────────────────
with tab_map:
    if is_replay_mode:
        if is_qualifying_replay:
            st.sidebar.caption(f"Session: {session_summary}")
        st.sidebar.caption("Replay uses original telemetry timestamps. Press ▶ to begin.")

        _active_speed = st.session_state.get("replay_speed", 1.0)
        render_replay_player(
            reference_track,
            replay_samples,
            replay_meta,
            _active_speed,
            st.session_state.get("replay_start_nonce", 0),
        )
    elif is_openf1_mode:
        live_session_label = " ".join(
            str(p) for p in (session_header.get("Year"), session_header.get("EventName"),
                              session_header.get("SessionName"), "OpenF1 Live")
            if p not in (None, "", "nan")
        )
        st.sidebar.caption(f"Reference: {live_session_label}")
        st.sidebar.caption("OpenF1 real-time access may require a paid subscription.")
        render_openf1_live(reference_track, live_session_label)
    else:
        st.sidebar.caption(f"Input file: {LIVE_FILE}")
        st.sidebar.caption("Live capture mode estimates movement from timing updates.")

        @st.fragment(run_every=refresh_rate)
        def render_live_capture_fragment():
            lines = read_live_timing_file(LIVE_FILE)
            states, latest_event_ts, live_session_meta = extract_timing_state(lines, reference_lookup)
            live_session_meta = infer_live_qualifying_phase(states, latest_event_ts, live_session_meta)

            live_title = " ".join(
                str(p) for p in (
                    str(live_session_meta.get("start_date"))[:4] if live_session_meta.get("start_date") else None,
                    live_session_meta.get("meeting_name"),
                    live_session_meta.get("session_name") or live_session_meta.get("session_type"),
                )
                if p not in (None, "", "nan")
            )
            title_slot.title(live_title or "Live Driver Map")

            live_year = str(live_session_meta.get("start_date"))[:4] if live_session_meta.get("start_date") else None
            live_session_label = " ".join(
                str(p) for p in (
                    live_year or session_header.get("Year"),
                    live_session_meta.get("meeting_name") or session_header.get("EventName"),
                    live_session_meta.get("session_name") or live_session_meta.get("session_type") or session_header.get("SessionName"),
                    "Live Estimate",
                )
                if p not in (None, "", "nan")
            )

            is_live_qualifying = (
                str(live_session_meta.get("session_name") or session_header.get("SessionName") or "").lower() == "qualifying"
            )
            qualifying_phase_label = live_session_meta.get("phase_label") if is_live_qualifying else None
            driver_points = []
            qualifying_timings = []

            for driver, state in sorted(states.items()):
                progress = compute_progress(state, latest_event_ts)

                # A driver is "actively on track" when progress is known and < 0.98.
                # For a finished or stale race (progress=None or ≥0.98), we still
                # include them in the leaderboard but skip the track dot — their
                # estimated position would just be a meaningless cluster at start/finish.
                on_map = progress is not None and progress < 0.98

                if not on_map:
                    rank_metric = estimate_classification_distance(state, lap_distance)
                    if rank_metric is None:
                        continue
                    live_distance = rank_metric % lap_distance
                    live_speed = None
                    estimated_lap_time = state.get("estimated_lap_time")
                    reference_lap_time = state.get("reference_lap_time")
                    delta_vs_reference = None
                    progress_label = "Final classification"
                    x, y = 0.0, 0.0  # placeholder — dot hidden via on_map=False
                else:
                    live_distance = estimate_live_distance(driver, state, latest_event_ts, reference_profiles, lap_distance)
                    live_speed = state.get("live_speed") or estimate_live_speed(driver, state, latest_event_ts, reference_profiles)
                    estimated_lap_time = state.get("estimated_lap_time")
                    if estimated_lap_time is None and progress > 0 and state.get("lap_start_ts") is not None:
                        elapsed = max(time.time(), latest_event_ts or 0) - state["lap_start_ts"]
                        if elapsed > 0:
                            estimated_lap_time = elapsed / progress
                    reference_lap_time = state.get("reference_lap_time")
                    delta_vs_reference = None
                    if estimated_lap_time is not None and reference_lap_time is not None:
                        delta_vs_reference = estimated_lap_time - reference_lap_time
                    rank_metric = ((state.get("lap") or 0) * lap_distance) + float(live_distance or 0)
                    progress_label = f"{progress * 100:.1f}%"
                    x, y = distance_to_xy(reference_track, live_distance)
                    if x is None or y is None:
                        on_map = False
                        x, y = 0.0, 0.0

                driver_points.append({
                    "driver": driver, "Driver": driver,
                    "position": state.get("position"), "Position": state.get("position"),
                    "lap": state.get("lap"), "Lap": state.get("lap"),
                    "Last Lap": state.get("last_lap_time"), "Best Lap": state.get("best_lap_time"),
                    "Gap Ahead (live)": state.get("gap_to_ahead_live"),
                    "Gap Leader (live)": state.get("gap_to_leader_live"),
                    "Gap Ahead (live sec)": state.get("gap_to_ahead_live_seconds"),
                    "Ref Lap": reference_lap_time, "Est Lap": estimated_lap_time,
                    "Delta vs Ref": delta_vs_reference, "Progress": progress_label,
                    "Tyre": state.get("tyre"), "TyreLife": state.get("tyre_life"),
                    "DistToAhead": state.get("dist_to_ahead_m"), "Source": state.get("source"),
                    "Team": state.get("team"),
                    "Speed": live_speed,
                    "Throttle": state.get("throttle"),
                    "Brake": state.get("brake"),
                    "RPM": state.get("rpm"),
                    "Gear": state.get("gear"),
                    "DRS": state.get("drs"),
                    "distance": float(live_distance), "x": x, "y": y,
                    "on_map": on_map,
                    "color": get_driver_color(driver), "rank_metric": rank_metric,
                })
                if is_live_qualifying and state.get("best_lap_time") is not None:
                    qualifying_timings.append({
                        "driver": driver, "team": state.get("team"),
                        "best_lap": state.get("best_lap_time"), "color": get_driver_color(driver),
                    })

            driver_points = build_driver_table_rows(driver_points, lap_distance)
            for row in driver_points:
                row["Position"] = row["position"] or row["Derived Position"]

            reference_session_label = " ".join(
                str(p) for p in (session_header.get("Year"), session_header.get("EventName"), session_header.get("SessionName"))
                if p not in (None, "", "nan")
            )
            qualifying_payload = None
            if is_live_qualifying and qualifying_timings:
                qualifying_timings = sorted(qualifying_timings, key=lambda r: (r["best_lap"], r["driver"]))
                elimination_phase = live_session_meta.get("elimination_phase")
                cutoff = determine_qualifying_cutoff(len(qualifying_timings), qualifying_phase_label, elimination_phase)
                provisional_out = []
                if cutoff is not None and len(qualifying_timings) > cutoff:
                    provisional_out = [r["driver"] for r in qualifying_timings[cutoff:]]
                qualifying_payload = {
                    "phase_label": qualifying_phase_label or "Qualifying",
                    "elimination_phase": elimination_phase,
                    "next_phase": live_session_meta.get("next_phase"),
                    "timings": qualifying_timings,
                    "provisional_out": provisional_out,
                }
            session_payload = {
                "weather": live_session_meta.get("weather"),
                "track_status": live_session_meta.get("track_status", "AllClear"),
                "track_status_message": live_session_meta.get("track_status_message", ""),
            }
            render_live_estimate(
                reference_track, driver_points, refresh_rate, live_session_label,
                reference_session_label or "stored reference session",
                qualifying_payload, session_payload=session_payload,
            )
            if not driver_points:
                st.info("Waiting for live timing data — make sure `capture_live.py` is running.")

        render_live_capture_fragment()

# ── Tab 2: Telemetry ─────────────────────────────────────────────────────────
with tab_telemetry:
    render_telemetry_tab(TRACK_CSV, DRIVER_COLORS)

# ── Tab 3: Lap Times ─────────────────────────────────────────────────────────
with tab_laps:
    render_lap_times_tab(TRACK_CSV, DRIVER_COLORS)

# ── Tab 4: Tyre Strategy ─────────────────────────────────────────────────────
with tab_tyres:
    render_tyre_strategy_tab(TRACK_CSV, DRIVER_COLORS)

# ── Tab 5: Weather ───────────────────────────────────────────────────────────
with tab_weather:
    _live_weather = None
    if not is_replay_mode and not is_openf1_mode:
        try:
            _lines = read_live_timing_file(LIVE_FILE)
            _, _, _meta = extract_timing_state(_lines, reference_lookup)
            _live_weather = _meta.get("weather")
        except Exception:
            pass
    render_weather_tab(TRACK_CSV, _live_weather)

# ── Tab 6: Race Control ──────────────────────────────────────────────────────
with tab_rc:
    render_race_control_tab(TRACK_CSV)
