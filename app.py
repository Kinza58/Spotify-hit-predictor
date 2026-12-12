import json
import math

import joblib
import pandas as pd
import sklearn
import streamlit as st

st.set_page_config(page_title="Spotify Hit Predictor", page_icon="🎵", layout="wide")

# ───────────────────────────── Styling ─────────────────────────────
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;800&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif; }
.stApp { background: radial-gradient(1200px 600px at 10% -10%, #123324 0%, rgba(11,15,14,0) 60%),
                     radial-gradient(900px 500px at 110% 0%, #0f2a3a 0%, rgba(11,15,14,0) 55%), #0b0f0e; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 2rem; max-width: 1200px; }
.stApp, .stApp p, .stApp label, .stApp span, .stApp div { color: #e8efe9; }

.hero h1 { font-size: 2.6rem; font-weight: 800; margin: 0; letter-spacing: -0.02em;
           background: linear-gradient(90deg, #1DB954, #7CF5B1 60%, #9ad7ff); -webkit-background-clip: text;
           -webkit-text-fill-color: transparent; }
.hero p { color: #9fb3a8 !important; margin: .3rem 0 1.2rem 0; font-size: 1.02rem; }

.card { background: rgba(255,255,255,0.045); border: 1px solid rgba(255,255,255,0.09); border-radius: 20px;
        padding: 1.3rem 1.4rem; backdrop-filter: blur(8px); }
.card h3 { margin: 0 0 .6rem 0; font-size: .85rem; letter-spacing: .12em; text-transform: uppercase; color: #8fa89a !important; font-weight: 600; }

.badge { display: inline-block; padding: .35rem .9rem; border-radius: 999px; font-weight: 700; font-size: .95rem; }
.badge.hit { background: rgba(29,185,84,.18); color: #52f08c !important; border: 1px solid rgba(29,185,84,.5); }
.badge.miss { background: rgba(245,165,36,.15); color: #ffc15a !important; border: 1px solid rgba(245,165,36,.45); }

.lever { display: flex; justify-content: space-between; padding: .45rem .2rem; border-bottom: 1px solid rgba(255,255,255,.06); font-size: .95rem; }
.lever:last-child { border-bottom: none; }
.up { color: #52f08c !important; font-weight: 700; }
.muted { color: #8fa89a !important; font-size: .82rem; }

.stTabs [data-baseweb="tab-list"] { gap: .4rem; }
.stTabs [data-baseweb="tab"] { background: rgba(255,255,255,.05); border-radius: 12px; padding: .5rem 1rem; }
.stTabs [aria-selected="true"] { background: rgba(29,185,84,.2) !important; }
.stButton > button { border-radius: 999px; border: 1px solid rgba(255,255,255,.15); background: rgba(255,255,255,.05);
                     font-weight: 600; transition: all .15s; width: 100%; }
.stButton > button:hover { border-color: #1DB954; background: rgba(29,185,84,.15); transform: translateY(-1px); }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ───────────────────────────── Model load ─────────────────────────────
@st.cache_resource
def load_artifact():
    return joblib.load("spotify_hit_model.joblib")


try:
    art = load_artifact()
except Exception as e:
    need = "?"
    try:
        need = json.load(open("model_info.json"))["sklearn_version"]
    except Exception:
        pass
    st.error("Could not load the model: the scikit-learn version does not match.")
    st.write(f"Version in this environment: **{sklearn.__version__}**  |  Model was trained with: **{need}**")
    st.code(f"pip install scikit-learn=={need}" if need != "?" else "pip install -r requirements.txt")
    st.caption(f"Technical error: {e}")
    st.stop()

model, threshold, features, genres = art["model"], art["threshold"], art["features"], art["genres"]
KEYS = ["C", "C♯/D♭", "D", "D♯/E♭", "E", "F", "F♯/G♭", "G", "G♯/A♭", "A", "A♯/B♭", "B"]


def g(name, fallback=None):
    return name if name in genres else (fallback or genres[0])


# ───────────────────────────── State & presets ─────────────────────────────
DEFAULTS = dict(genre=g("pop"), danceability=0.60, energy=0.65, valence=0.50, speechiness=0.05,
                acousticness=0.25, instrumentalness=0.0, liveness=0.15, loudness=-7.0, tempo=120.0,
                duration_min=3.5, time_signature=4, key_name="C", mode_name="Major", explicit="No")

PRESETS = {
    "🎤 Pop Banger": dict(genre=g("pop"), danceability=0.75, energy=0.80, valence=0.70, speechiness=0.05,
                          acousticness=0.10, instrumentalness=0.0, liveness=0.12, loudness=-5.0, tempo=120.0,
                          duration_min=3.2, key_name="C♯/D♭", mode_name="Major", explicit="No"),
    "🎻 Sad Acoustic": dict(genre=g("acoustic"), danceability=0.45, energy=0.30, valence=0.20, speechiness=0.04,
                            acousticness=0.80, instrumentalness=0.0, liveness=0.10, loudness=-11.0, tempo=90.0,
                            duration_min=3.8, key_name="A", mode_name="Minor", explicit="No"),
    "🔊 Club EDM": dict(genre=g("edm"), danceability=0.80, energy=0.90, valence=0.45, speechiness=0.06,
                        acousticness=0.03, instrumentalness=0.30, liveness=0.15, loudness=-4.0, tempo=128.0,
                        duration_min=4.0, key_name="F", mode_name="Minor", explicit="No"),
    "🎧 Hip-Hop": dict(genre=g("hip-hop"), danceability=0.85, energy=0.65, valence=0.50, speechiness=0.25,
                       acousticness=0.15, instrumentalness=0.0, liveness=0.12, loudness=-6.0, tempo=95.0,
                       duration_min=3.0, key_name="G", mode_name="Minor", explicit="Yes"),
}

for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def apply_preset(name):
    for k, v in PRESETS[name].items():
        st.session_state[k] = v


def reset_all():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


# ───────────────────────────── Helpers ─────────────────────────────
def make_row(s):
    return {
        "duration_min": s["duration_min"], "danceability": s["danceability"], "energy": s["energy"],
        "loudness": s["loudness"], "speechiness": s["speechiness"], "acousticness": s["acousticness"],
        "instrumentalness": s["instrumentalness"], "liveness": s["liveness"], "valence": s["valence"],
        "tempo": s["tempo"], "track_genre": s["genre"],
        "key": str(KEYS.index(s["key_name"])), "mode": "1" if s["mode_name"] == "Major" else "0",
        "time_signature": str(s["time_signature"]), "explicit": "1" if s["explicit"] == "Yes" else "0",
    }


def predict(rows):
    return model.predict_proba(pd.DataFrame(rows)[features])[:, 1]


def gauge_svg(p, thr, is_hit):
    color = "#1DB954" if is_hit else "#f5a524"
    arc = math.pi * 80
    tx1, ty1 = 100 - 68 * math.cos(math.pi * thr), 100 - 68 * math.sin(math.pi * thr)
    tx2, ty2 = 100 - 92 * math.cos(math.pi * thr), 100 - 92 * math.sin(math.pi * thr)
    return (
        '<svg viewBox="0 0 200 125" width="100%" style="max-width:360px;display:block;margin:auto">'
        '<path d="M 20 100 A 80 80 0 0 1 180 100" fill="none" stroke="rgba(255,255,255,0.10)" stroke-width="14" stroke-linecap="round"/>'
        f'<path d="M 20 100 A 80 80 0 0 1 180 100" fill="none" stroke="{color}" stroke-width="14" stroke-linecap="round" '
        f'stroke-dasharray="{p * arc:.1f} {arc:.1f}"/>'
        f'<line x1="{tx1:.1f}" y1="{ty1:.1f}" x2="{tx2:.1f}" y2="{ty2:.1f}" stroke="#ffffff" stroke-width="2.5" stroke-linecap="round"/>'
        f'<text x="100" y="92" text-anchor="middle" font-size="34" font-weight="800" fill="#ffffff">{p * 100:.0f}%</text>'
        '<text x="100" y="112" text-anchor="middle" font-size="9" fill="#8fa89a">HIT PROBABILITY</text>'
        '</svg>'
    )


def radar_svg(values):
    labels = list(values.keys())
    n = len(labels)
    cx, cy, R = 130, 120, 78

    def pt(i, r):
        a = -math.pi / 2 + i * 2 * math.pi / n
        return cx + r * math.cos(a), cy + r * math.sin(a)

    rings = ""
    for f in (0.33, 0.66, 1.0):
        pts = " ".join(f"{pt(i, R * f)[0]:.1f},{pt(i, R * f)[1]:.1f}" for i in range(n))
        rings += f'<polygon points="{pts}" fill="none" stroke="rgba(255,255,255,0.10)"/>'
    axes = "".join(f'<line x1="{cx}" y1="{cy}" x2="{pt(i, R)[0]:.1f}" y2="{pt(i, R)[1]:.1f}" stroke="rgba(255,255,255,0.08)"/>'
                   for i in range(n))
    poly = " ".join(f"{pt(i, R * max(0.02, min(v, 1)))[0]:.1f},{pt(i, R * max(0.02, min(v, 1)))[1]:.1f}"
                    for i, v in enumerate(values.values()))
    texts = ""
    for i, lab in enumerate(labels):
        x, y = pt(i, R + 22)
        texts += f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="middle" dominant-baseline="middle" font-size="10" fill="#9fb3a8">{lab}</text>'
    return (
        '<svg viewBox="0 0 260 245" width="100%" style="max-width:320px;display:block;margin:auto">'
        f'{rings}{axes}<polygon points="{poly}" fill="rgba(29,185,84,0.28)" stroke="#1DB954" stroke-width="2"/>{texts}</svg>'
    )


def genre_label(x):
    return x.replace("-", " ").title()


# ───────────────────────────── Header ─────────────────────────────
st.markdown('<div class="hero"><h1>🎵 Spotify Hit Predictor</h1>'
            '<p>Move the sliders and the result updates <b>live</b>. See whether your song could be a hit.</p></div>',
            unsafe_allow_html=True)

st.markdown('<span class="muted">QUICK PRESETS</span>', unsafe_allow_html=True)
pc = st.columns(len(PRESETS) + 1)
for col, name in zip(pc, PRESETS):
    col.button(name, on_click=apply_preset, args=(name,), key=f"p_{name}")
pc[-1].button("↺ Reset", on_click=reset_all, key="reset")

st.write("")
left, right = st.columns([1.15, 1], gap="large")

# ───────────────────────────── Inputs ─────────────────────────────
with left:
    t1, t2, t3 = st.tabs(["🎚️ Sound", "🥁 Rhythm & Key", "🎼 Genre"])
    with t1:
        a, b = st.columns(2)
        a.slider("💃 Danceability", 0.0, 1.0, key="danceability", step=0.01)
        b.slider("⚡ Energy", 0.0, 1.0, key="energy", step=0.01)
        a.slider("😊 Valence (positivity)", 0.0, 1.0, key="valence", step=0.01)
        b.slider("🎸 Acousticness", 0.0, 1.0, key="acousticness", step=0.01)
        a.slider("🗣️ Speechiness", 0.0, 1.0, key="speechiness", step=0.01)
        b.slider("🎹 Instrumentalness", 0.0, 1.0, key="instrumentalness", step=0.01)
        a.slider("🎤 Liveness", 0.0, 1.0, key="liveness", step=0.01)
        b.slider("🔈 Loudness (dB)", -40.0, 5.0, key="loudness", step=0.5)
    with t2:
        a, b, c = st.columns(3)
        a.number_input("Tempo (BPM)", 40.0, 250.0, key="tempo", step=1.0)
        b.number_input("Duration (min)", 0.5, 10.0, key="duration_min", step=0.1)
        c.selectbox("Time signature", [3, 4, 5, 1], key="time_signature")
        a, b, c = st.columns(3)
        a.selectbox("Key", KEYS, key="key_name")
        b.selectbox("Mode", ["Major", "Minor"], key="mode_name")
        c.selectbox("Explicit?", ["No", "Yes"], key="explicit")
    with t3:
        st.selectbox("Genre", genres, key="genre", format_func=genre_label)
        st.caption("Genre has a strong effect on the prediction, since some genres have more hits than others.")

# ───────────────────────────── Prediction ─────────────────────────────
S = {k: st.session_state[k] for k in DEFAULTS}
base = make_row(S)
prob = float(predict([base])[0])
is_hit = prob >= threshold

# What-if levers (har feature ko ± nudge karke dekhte hain)
NUDGES = {"danceability": ("Danceability", 0.15, 0.0, 1.0), "energy": ("Energy", 0.15, 0.0, 1.0),
          "valence": ("Valence", 0.15, 0.0, 1.0), "acousticness": ("Acousticness", 0.15, 0.0, 1.0),
          "speechiness": ("Speechiness", 0.10, 0.0, 1.0), "instrumentalness": ("Instrumentalness", 0.15, 0.0, 1.0),
          "liveness": ("Liveness", 0.15, 0.0, 1.0), "loudness": ("Loudness", 3.0, -40.0, 5.0),
          "tempo": ("Tempo", 15.0, 40.0, 250.0)}
variants, meta = [], []
for key, (label, d, lo, hi) in NUDGES.items():
    for sign in (+1, -1):
        new = min(max(S[key] + sign * d, lo), hi)
        if new == S[key]:
            continue
        r = dict(base); r[key] = new
        variants.append(r); meta.append((label, sign, abs(new - S[key])))
levers = []
if variants:
    probs = predict(variants)
    best = {}
    for (label, sign, amt), p in zip(meta, probs):
        delta = p - prob
        if delta > 0.004 and (label not in best or delta > best[label][0]):
            best[label] = (delta, sign, amt)
    levers = sorted(((l, *v) for l, v in best.items()), key=lambda x: -x[1])[:3]

with right:
    badge = ('<span class="badge hit">🔥 Likely a Hit</span>' if is_hit
             else '<span class="badge miss">😐 Probably not a Hit</span>')
    st.markdown(
        '<div class="card"><h3>Prediction</h3>'
        + gauge_svg(prob, threshold, is_hit)
        + f'<div style="text-align:center;margin-top:.6rem">{badge}</div>'
        + f'<p class="muted" style="text-align:center;margin:.7rem 0 0 0">White line = decision threshold ({threshold * 100:.0f}%). '
          'Above it, the model predicts a Hit.</p></div>',
        unsafe_allow_html=True)
    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        radar = {"Dance": S["danceability"], "Energy": S["energy"], "Valence": S["valence"],
                 "Acoustic": S["acousticness"], "Speech": min(S["speechiness"] * 3, 1), "Live": S["liveness"]}
        st.markdown('<div class="card"><h3>Audio profile</h3>' + radar_svg(radar) + '</div>', unsafe_allow_html=True)
    with c2:
        if levers:
            rows = "".join(
                f'<div class="lever"><span>{l} {"↑" if sign > 0 else "↓"} {amt:g}</span><span class="up">+{d * 100:.1f}%</span></div>'
                for l, d, sign, amt in levers)
        else:
            rows = '<p class="muted">Small tweaks to these settings do not raise the probability much.</p>'
        st.markdown('<div class="card"><h3>What to change?</h3>' + rows
                    + '<p class="muted" style="margin-top:.6rem">The changes the model finds most impactful. '
                      'This is an estimate, not a guarantee.</p></div>', unsafe_allow_html=True)

st.write("")
st.caption("⚠️ The model only looks at audio features and genre. It knows nothing about artist popularity, "
           "marketing or release date, so treat the result as an estimate, not a verdict.")