# 🏎️ F1 Live Telemetry Dashboard

A broadcast-grade Formula 1 telemetry dashboard built on **FastF1**, **Streamlit**, and **Plotly** — with an animated track map, a live timing tower, and six analysis tabs, all wrapped in a premium **white + red** F1 design system.

Three feed modes (historical replay, live capture, OpenF1) drive the same UI, so you can study a finished Grand Prix or follow a session as it happens.

---

## ✨ Highlights

- **Animated track map** — cars move on an SVG circuit that scales to fill the viewport, with a live classification tower (gold/silver/bronze position badges, leader highlight, tyre dots, live gaps).
- **Premium design system** — a single set of CSS/Plotly design tokens (colours, gradients, shadows, type scale) drives every page. White surfaces, an `#e10600` F1 red accent used sparingly, subtle gradients and motion.
- **Six analysis tabs** — Track Map, Telemetry, Lap Times, Tyre Strategy, Weather, Race Control.
- **Three feed modes** — Replay, Live Capture, OpenF1 — selectable from the sidebar.

---

## 🎨 Design system

All styling derives from tokens defined once in `live_dashboard.py` (the global `<style>` block and the `_plotly_dark_layout` helper). Nothing hardcodes colours independently.

| Token group | Values |
|-------------|--------|
| **Red** | `--f1-red #e10600`, `--f1-red-light #ff1801` |
| **Surfaces** | `--bg-primary #ffffff`, `--bg-secondary #f8f8f8`, `--border-light #e8e8e8` |
| **Text** | `--text-primary #1a1a1a`, `--text-muted #666666` |
| **Podium** | `--gold #c9a227`, `--silver #9e9e9e`, `--bronze #cd7f32` |
| **Tyres** | S `#e10600` · M `#ffd700` · H `#1a1a1a` · I `#00a550` · W `#0067ff` |
| **Gradients** | `--grad-header`, `--grad-red`, `--grad-card`, `--grad-track-bg`, `--grad-leader` |
| **Shadows** | `--shadow-card`, `--shadow-panel` |
| **Type** | Inter (UI), Titillium Web (display), JetBrains Mono (data) |

---

## 🚀 Quick start

```bash
# 1. Create a virtual environment
python3.12 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Build a session (writes telemetry.csv + auxiliary CSVs)
python build_session_csv.py --year 2025 --event Miami --session R --output telemetry.csv

# 4. Launch the dashboard
streamlit run live_dashboard.py
```

> **Note:** Session data (`telemetry.csv`, `weather.csv`, etc.) is **not** committed — it is regenerated with `build_session_csv.py`. A full race `telemetry.csv` can be several hundred MB; use `--drivers VER,NOR,LEC` for a fast, lightweight sample.

---

## 1️⃣ Build session data

Fetch a session from FastF1. This writes `telemetry.csv` **plus** auxiliary files (`weather.csv`, `lap_summary.csv`, `race_control.csv`, `circuit.csv`).

```bash
python build_session_csv.py --year 2025 --event Miami --session R --output telemetry.csv
```

**Session codes:** `R` Race · `Q` Qualifying · `S` Sprint · `SQ` Sprint Shootout · `FP1`/`FP2`/`FP3` Practice

**Options:**
```bash
--drivers VER,NOR     # only include specific drivers (much faster / smaller)
--no-aux              # skip writing auxiliary files
```

| File | Contents |
|------|----------|
| `telemetry.csv` | Per-sample: Date, X, Y, Speed, Throttle, Brake, RPM, Gear, DRS, Distance, Compound, TyreLife, sector times, position, gaps |
| `weather.csv` | AirTemp, TrackTemp, Humidity, Pressure, WindSpeed, WindDirection, Rainfall |
| `lap_summary.csv` | One row per driver per lap — LapTime, sector times, speed traps, compound, pit times |
| `race_control.csv` | Safety car, flags, messages with timestamps |
| `circuit.csv` | Corner positions, marshal sectors, DRS zones |

---

## 2️⃣ Choose a feed mode

Mode is picked automatically from the data, and can be overridden in the sidebar (or via `SESSION_MODE`).

### Mode A — Replay (default for a built session)
Replays historical telemetry as a live stream — speed, throttle, brake, gear, DRS, tyres, weather, race control.

```bash
streamlit run live_dashboard.py
# or explicitly:
SESSION_MODE=replay streamlit run live_dashboard.py
```

Optional standalone streamer (writes a live-timing file):
```bash
LIVE_FILE=/tmp/live_timing_dash.txt python replay_live.py --speed 50 --loop --output /tmp/live_timing_dash.txt
```
Replay options: `--speed N` (50 = 50× real-time, 1 = real-time) · `--loop` · `--no-weather` · `--no-rc`

### Mode B — Live Capture
Connects to FastF1 live timing during an active session.
```bash
SESSION_MODE=live-capture LIVE_FILE=/tmp/live_timing_dash.txt python capture_live.py --output /tmp/live_timing_dash.txt
SESSION_MODE=live-capture LIVE_FILE=/tmp/live_timing_dash.txt streamlit run live_dashboard.py
```

### Mode C — OpenF1 Live
Polls the OpenF1 REST API directly for GPS, car telemetry, and timing.
```bash
SESSION_MODE=openf1 streamlit run live_dashboard.py
# with a paid key for real-time data:
OPENF1_API_KEY=your_key SESSION_MODE=openf1 streamlit run live_dashboard.py
```

---

## 📊 Dashboard tabs

| Tab | What you see |
|-----|--------------|
| 🗺️ **Track Map** | Animated car positions on an SVG circuit, live classification tower (gaps/speed/lap, gold-silver-bronze badges, tyre dots), qualifying cutoff board, weather strip, safety-car flags |
| 📈 **Telemetry** | Multi-driver speed / throttle / brake / gear / RPM traces vs distance — smoothable, lap-selectable |
| ⏱️ **Lap Times** | Lap-time evolution, best sector times (fastest in red), speed-trap peaks, lap delta-to-fastest |
| 🔴 **Tyre Strategy** | Compound-coloured stint bars, pit-stop scatter, tyre usage |
| 🌤️ **Weather** | Track/air temp, humidity, wind, rainfall charts from session weather |
| 📻 **Race Control** | Colour-coded message feed (red flag, SC, VSC, yellow, blue) with category/flag filters |

---

## ⚙️ Configuration

| Env var | Purpose | Default |
|---------|---------|---------|
| `SESSION_MODE` | `replay` · `live-capture` · `openf1` · `auto` | `auto` |
| `TRACK_CSV` | Path to the telemetry CSV the dashboard reads | `telemetry.csv` |
| `LIVE_FILE` | Live-timing file path (capture/replay-stream modes) | — |
| `OPENF1_API_KEY` | OpenF1 paid key for real-time data | — |

The Streamlit theme lives in `.streamlit/config.toml`.

---

## 📦 Project layout

```
live_dashboard.py      # The app — UI, design system, all six tabs, three map renderers
build_session_csv.py   # Fetch a FastF1 session → telemetry.csv + auxiliary CSVs
replay_live.py         # Standalone replay streamer → live-timing file
capture_live.py        # Live FastF1 timing capture → live-timing file
requirements.txt       # fastf1, numpy, pandas, plotly, streamlit
.streamlit/config.toml # Streamlit theme + server config
```

---

## 📝 Notes

- All tabs **degrade gracefully** — missing data shows a helpful message instead of crashing.
- The Telemetry tab needs `Speed`, `Throttle`, `Brake`, `nGear`, `RPM` columns (present in CSVs built by `build_session_csv.py`).
- The Tyre, Weather, and Race Control tabs use the auxiliary CSVs written alongside `telemetry.csv`.
- For visible motion in replay, use `--speed 30`–`80`; very high values finish too fast to watch. Add `--loop` for continuous animation.
