"""Aureas dashboard (Streamlit).

    aureas dashboard <run folder> [--saved-classes FOLDER] [--audio-dir FOLDER]

Tabs
----
* **Clusters**: list of clusters with their representative element; for the
  selected cluster: summary numbers, the most representative segment
  (spectrogram in context + audio) and a grid of members sorted by
  membership, each with a tick box to add it to a saved class.
* **Recordings**: one recording at a time (or a time window of it) with
  every segment boxed in the colour of its class; legend, audio and the
  recording's segments (click one to see and hear it).
* **Segments**: the full table (same columns as the MATLAB Excel), filterable;
  click a row to see its spectrogram and hear it.
* **Activity**: detections per hour of the day for the selected clusters.
* **Saved classes**: the sonotype library - hand-cleaned classes kept in
  one folder shared by all runs (``--saved-classes``, default the
  ``sonotype_library`` folder of Aureas). Tick the members of a cluster in
  **Clusters** and add them to a new or existing saved class (from this run
  or any other); here you load a saved class, remove what does not belong,
  see its segment table and temporal pattern, download it (or all saved
  classes as a labelled training table) and copy the ``aureas search``
  command that looks for it in new recordings.
* **Export**: download the CSV (with your labels) and the cluster summary.

``--audio-dir`` finds the recordings by file name in another folder, for runs
made on another computer or when the audio moved.
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from aureas.collation import remove_vertical_lines  # noqa: E402
from aureas.config import DEFAULTS  # noqa: E402
from aureas.denoising import denoise  # noqa: E402
from aureas.io import load_audio as _load_audio  # noqa: E402
from aureas.matlab_compat import spectrogram  # noqa: E402
from aureas.results import Results  # noqa: E402
from aureas.saved_classes import SavedClasses, default_folder, file_name_of, segment_key  # noqa: E402

CATEGORIES = ["", "Bird", "Amphibian", "Insect", "Mammal", "Bat", "Primate", "Geophony",
              "Anthropophony", "Noise / artefact", "Unknown biophony"]


# ------------------------------------------------------------------ args
def _args():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--audio-dir", default=None)
    p.add_argument("--saved-classes", default=None)
    return p.parse_args(sys.argv[1:])


ARGS = _args()
st.set_page_config(page_title="Aureas", layout="wide", page_icon="🔊")


@st.cache_resource
def load_results(run: str) -> Results:
    return Results.load(run)


res = load_results(ARGS.run)
seg = res.segments
store = SavedClasses(ARGS.saved_classes or default_folder(), search_dirs=[res.path.parent])

AUDIO_EXT = {".wav", ".flac", ".ogg", ".mp3", ".aif", ".aiff", ".w64"}


@st.cache_resource(show_spinner=False)
def _audio_index(folders: tuple) -> dict:
    """file name -> path for every recording under ``folders``."""
    idx = {}
    for d in folders:
        d = Path(d)
        if d.is_dir():
            for f in d.rglob("*"):
                if f.suffix.lower() in AUDIO_EXT:
                    idx.setdefault(f.name, str(f))
    return idx


def resolve_audio(path: str) -> str:
    """The recording itself if it exists, else a file with the same name in
    ``--audio-dir`` (or the run's audio_dir)."""
    if Path(path).exists():
        return path
    folders = tuple(str(d) for d in (ARGS.audio_dir, res.config.get("audio_dir")) if d)
    return _audio_index(folders).get(file_name_of(path), path)


def load_audio(path, *a, **k):
    return _load_audio(resolve_audio(str(path)), *a, **k)


# ------------------------------------------------------- spectrogram images
SPEC_MODES = [
    "Raw (dB)",
    "Aureas denoise",
    "NoiseReduce (NR_nS)",
    "Feature spectrogram (NR_nS > Aureas > CC)",
]


def _compute_feature_spec(x: np.ndarray, fs: float, cfg: dict, nr_only: bool = False):
    """Run Flow II preprocessing (NR_nS, or NR_nS > Aureas > CC) on waveform x."""
    import noisereduce as nr_orig

    sp = cfg.get("spectrogram", DEFAULTS["spectrogram"])
    dn = cfg.get("denoising", DEFAULTS["denoising"])
    col = {**DEFAULTS["collation"], **cfg.get("collation", {})}

    if len(x) < sp["nfft"]:
        x = np.pad(x, (0, sp["nfft"] - len(x)))
    x_nr = nr_orig.reduce_noise(
        y=x, sr=fs, n_fft=sp["nfft"], hop_length=sp["nwin"] - sp["noverlap"],
        win_length=sp["nwin"], prop_decrease=1, use_torch=False, **col["nr_audio_kw"],
    )
    S_nr, f, t, P_nr = spectrogram(x_nr, fs, sp["nwin"], sp["noverlap"], sp["nfft"])
    if nr_only:
        return 10 * np.log10(P_nr + 1e-20), f, t
    if col.get("feature_source", "psd") == "psd":
        I_db = denoise(P_nr, nwin=P_nr.shape[0] - 1, sigma=dn["gaussian_sigma"],
                       smooth_span=dn["mode_smooth_span"])
    else:
        S_mag = np.abs(S_nr)
        I_db = denoise(S_mag, nwin=S_mag.shape[0] - 1, sigma=dn["gaussian_sigma"],
                       smooth_span=dn["mode_smooth_span"])
    I_cc = remove_vertical_lines(I_db, **col["click_kw"])
    return I_cc, f[1:], t


@st.cache_data(max_entries=8, show_spinner=False)
def _collation_feature_spec(path: str, channel: int, cfg_key: str, nr_only: bool = False):
    """Compute and cache the Flow II feature spectrogram for one recording."""
    import json

    cfg = json.loads(cfg_key)
    x, fs = load_audio(path, channel)
    img, f_rows, t = _compute_feature_spec(x, fs, cfg, nr_only=nr_only)
    return img, f_rows, t, fs


def _cfg_json() -> str:
    import json
    return json.dumps({
        "spectrogram": res.config.get("spectrogram", DEFAULTS["spectrogram"]),
        "denoising": res.config.get("denoising", DEFAULTS["denoising"]),
        "collation": res.config.get("collation", DEFAULTS["collation"]),
    }, sort_keys=True)


def _spec_slice(path: str, a: float, b: float, lo_f: float, hi_f: float,
                nwin_default: int, overlap_frac: float, spec_mode: str, channel: int,
                use_full_recording: bool = False):
    """Return (img, t_extent_0, t_extent_1, lo_f, hi_f, is_denoised) for [a, b] x [lo_f, hi_f]."""
    if spec_mode in ("NoiseReduce (NR_nS)", "Feature spectrogram (NR_nS > Aureas > CC)"):
        import json

        nr_only = spec_mode == "NoiseReduce (NR_nS)"
        if use_full_recording:
            img_full, f_rows, t_full, fs = _collation_feature_spec(path, channel, _cfg_json(), nr_only=nr_only)
        else:
            pad_a, pad_b = max(0.0, a - 1.5), b + 1.5
            x, fs = load_audio(path, channel, pad_a, pad_b)
            img_full, f_rows, t_local = _compute_feature_spec(x, fs, json.loads(_cfg_json()), nr_only=nr_only)
            t_full = t_local + pad_a
        hi_f = min(hi_f, fs / 2)
        rows = (f_rows >= lo_f) & (f_rows <= hi_f)
        cols = (t_full >= a) & (t_full <= b)
        if not cols.any():
            c0 = int(np.clip(np.searchsorted(t_full, a), 0, max(len(t_full) - 1, 0)))
            cols = slice(c0, c0 + 1)
            t0_ext, t1_ext = a, b
        else:
            sp = res.config.get("spectrogram", DEFAULTS["spectrogram"])
            half_win = sp["nwin"] / 2 / fs
            t_sel = t_full[cols]
            t0_ext, t1_ext = float(t_sel[0] - half_win), float(t_sel[-1] + half_win)
        return img_full[rows][:, cols], t0_ext, t1_ext, lo_f, hi_f, (not nr_only)

    x, fs = load_audio(path, channel, a, b)
    nwin = nwin_default if fs <= 96000 else nwin_default * 2
    if len(x) < nwin:
        x = np.pad(x, (0, nwin - len(x)))
    noverlap = int(nwin * overlap_frac)
    S, f, t, P = spectrogram(x, fs, nwin, noverlap, nwin)
    hi_f = min(hi_f, fs / 2)
    if spec_mode == "Aureas denoise":
        dn = res.config.get("denoising", DEFAULTS["denoising"])
        I3 = denoise(P, nwin=P.shape[0] - 1, sigma=dn["gaussian_sigma"],
                     smooth_span=dn["mode_smooth_span"])
        f_rows = f[1:]
        rows = (f_rows >= lo_f) & (f_rows <= hi_f)
        img = I3[rows]
        is_den = True
    else:
        db = 10 * np.log10(P + 1e-20)
        rows = (f >= lo_f) & (f <= hi_f)
        img = db[rows]
        is_den = False
    t0_ext = float(a + t[0] - nwin / 2 / fs)
    t1_ext = float(a + t[-1] + nwin / 2 / fs)
    return img, t0_ext, t1_ext, lo_f, hi_f, is_den


def _spec_mode() -> str:
    mode = st.session_state.get("spec_mode", SPEC_MODES[0])
    if mode in SPEC_MODES[2:]:
        import importlib.util
        if importlib.util.find_spec("noisereduce") is None:
            return SPEC_MODES[1]
    return mode


@st.cache_data(max_entries=2000, show_spinner=False)
def spec_png(path: str, t0: float, t1: float, f0: float, f1: float, ctx: float,
             fpad: float, w: float, h: float, box: bool, channel: int = 1,
             spec_mode: str = SPEC_MODES[0]) -> bytes:
    a, b = max(0.0, t0 - ctx), t1 + ctx
    lo_f, hi_f = max(0.0, f0 - fpad), f1 + fpad
    img, ext_a, ext_b, lo_f, hi_f, is_den = _spec_slice(
        path, a, b, lo_f, hi_f, 512, 0.75, spec_mode, channel
    )
    if is_den:
        vmin = 0.0
        vmax = float(np.percentile(img, 99.5)) if img.size else 1.0
        vmax = max(vmax, 1e-6)
    else:
        vmax = float(np.percentile(img, 99.5)) if img.size else 0.0
        vmin = vmax - 45.0
    fig, ax = plt.subplots(figsize=(w, h), dpi=110)
    ax.imshow(img, origin="lower", aspect="auto", cmap="Blues", vmin=vmin, vmax=vmax,
              extent=[ext_a, ext_b, lo_f / 1000, hi_f / 1000])
    if box:
        ax.add_patch(Rectangle((t0, f0 / 1000), t1 - t0, (f1 - f0) / 1000, fill=False,
                               ec="#d62728", lw=1.4))
    if w < 3:
        ax.set_axis_off()
        fig.subplots_adjust(0, 0, 1, 1)
    else:
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("kHz")
        fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


@st.cache_data(max_entries=500, show_spinner=False)
def clip(path: str, t0: float, t1: float, pad: float, channel: int = 1):
    x, fs = load_audio(path, channel, max(0.0, t0 - pad), t1 + pad)
    return x.astype(np.float32), fs


def thumb(r, w=2.0, h=1.3):
    return spec_png(r.Path, r.Start, r.End, r.FminVoc, r.FmaxVoc, 0.1, 300, w, h, False,
                    res.config.get("channel", 1), _spec_mode())


def context(r, ctx=1.5):
    return spec_png(r.Path, r.Start, r.End, r.FminVoc, r.FmaxVoc, ctx, 2000, 9, 3.2, True,
                    res.config.get("channel", 1), _spec_mode())


def segment_detail(r, key):
    st.image(context(r), width="stretch")
    c1, c2 = st.columns([3, 2])
    with c1:
        pad = st.select_slider("Audio around the segment (s)", [0.0, 0.25, 0.5, 1.0, 2.0, 5.0],
                               value=0.5, key=f"pad_{key}")
        x, fs = clip(r.Path, r.Start, r.End, pad, res.config.get("channel", 1))
        st.audio(x, sample_rate=fs)
    with c2:
        st.caption(f"**{r.File}** · {r.Start:.2f}–{r.End:.2f} s · Fdom {r.Fdom:,.0f} Hz · "
                   f"{r.FminVoc:,.0f}–{r.FmaxVoc:,.0f} Hz · class {int(r.Class)} · "
                   f"membership {r.MembershipAssigned:.2f}")


@st.cache_data(show_spinner=False)
def audio_duration(path: str) -> float:
    import soundfile as sf
    return float(sf.info(resolve_audio(path)).duration)


@st.cache_data(max_entries=200, show_spinner=False)
def recording_png(path: str, a: float, b: float, f0: float, f1: float, boxes: tuple,
                  show_text: bool, channel: int = 1,
                  spec_mode: str = SPEC_MODES[0]) -> bytes:
    """Spectrogram of [a, b] s with one rectangle per segment.
    ``boxes`` = ((t0, t1, flo, fhi, colour, text, dashed), ...)"""
    img, _, _, f0, hi_f, is_den = _spec_slice(
        path, a, b, f0, f1, 1024, 0.5, spec_mode, channel, use_full_recording=True
    )
    if is_den:
        vmin = 0.0
        vmax = float(np.percentile(img, 99.7)) if img.size else 1.0
        vmax = max(vmax, 1e-6)
    else:
        vmax = float(np.percentile(img, 99.7)) if img.size else 0.0
        floor = float(np.percentile(img, 60)) if img.size else vmax - 50.0
        vmin = max(vmax - 50.0, floor)
    width = float(np.clip(6 + (b - a) * 0.12, 12, 22))
    fig, ax = plt.subplots(figsize=(width, 4.6), dpi=110)
    ax.imshow(img, origin="lower", aspect="auto", cmap="Greys", vmin=vmin, vmax=vmax,
              extent=[a, b, f0 / 1000, hi_f / 1000], interpolation="nearest")
    for t0, t1, flo, fhi, col, text, dashed in boxes:
        ax.add_patch(Rectangle((t0, flo / 1000), t1 - t0, (fhi - flo) / 1000, fill=True,
                               fc=(*matplotlib.colors.to_rgb(col), 0.12), ec=col,
                               lw=1.0 if dashed else 1.6, ls="--" if dashed else "-"))
        if show_text:
            ax.text(t0, min(fhi / 1000, hi_f / 1000), text, color=col, fontsize=7.5,
                    fontweight="bold", va="bottom", ha="left", clip_on=True)
    ax.set_xlim(a, b)
    ax.set_ylim(f0 / 1000, hi_f / 1000)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("kHz")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


# ---------------------------------------------------------------- helpers
_PALETTE = [matplotlib.colors.to_hex(c) for name in ("tab20", "tab20b", "tab20c")
            for c in plt.get_cmap(name).colors]
_PALETTE = _PALETTE[0::2] + _PALETTE[1::2]          # strong colours first
NIC_COLOUR = "#8c8c8c"


def class_colour(cls: int) -> str:
    """Same colour for a class in every recording (NIC = grey)."""
    if cls == 1:
        return NIC_COLOUR
    return _PALETTE[(int(cls) - 2) % len(_PALETTE)]


def label_of(cls: int) -> str:
    lab = res.labels
    m = lab[lab["Class"] == cls]
    if len(m) and isinstance(m.iloc[0]["Label"], str) and m.iloc[0]["Label"]:
        return m.iloc[0]["Label"]
    base = res.clusters.set_index("Class").loc[cls, "Name"]
    return base


def kpi(col, label, value, sub="", help=""):
    tip = f" title='{help}'" if help else ""
    col.markdown(
        f"<div{tip} style='border-left:2px solid #d0d7de;padding:2px 0 6px 12px;margin-bottom:10px'>"
        f"<div style='color:#57606a;font-size:0.85rem'>{label}{' ⓘ' if help else ''}</div>"
        f"<div style='font-size:1.6rem;font-weight:600;line-height:1.3'>{value}</div>"
        f"<div style='color:#57606a;font-size:0.8rem'>{sub}</div></div>", unsafe_allow_html=True)


def fmt_hz(v):
    return f"{v / 1000:.2f} kHz" if pd.notna(v) else "–"


# ------------------------------------------------------------------ header
meta = res.meta
st.markdown(f"### 🔊 Aureas · {Path(res.config.get('audio_dir') or '').name}")
h = st.columns([1, 1, 1, 1, 2])
h[0].metric("Segments", f"{meta['n_segments']:,}")
h[1].metric("Recordings", meta["n_files"])
h[2].metric("Classes", len(res.clusters) - 1, help="without the NIC")
h[3].metric("Mode", meta["mode"])
_fsrc = res.config.get("collation", {}).get("feature_source", "psd")
if "flow" not in seg.columns or _fsrc == "raw":
    default_spec = 0
elif _fsrc == "aureas_denoise":
    default_spec = 1
elif _fsrc in ("nr_raw", "noisereduce_raw"):
    default_spec = 2
else:
    default_spec = 3
spec_choice = h[4].selectbox(
    "Spectrogram view", SPEC_MODES, index=default_spec, key="spec_mode",
    help="Raw dB, Aureas denoised, NoiseReduce (NR_nS), or Flow II feature spectrogram (NR_nS > Aureas > CC)",
)
if spec_choice in SPEC_MODES[2:]:
    import importlib.util
    if importlib.util.find_spec("noisereduce") is None:
        st.warning("`noisereduce` is not installed; falling back to Aureas denoise.")

tab_c, tab_r, tab_s, tab_a, tab_sc, tab_e = st.tabs(
    ["Clusters", "Recordings", "Segments", "Activity", "Saved classes", "Export"])

# ---------------------------------------------------------------- clusters
with tab_c:
    left, right = st.columns([1, 3.2], gap="medium")
    cl = res.clusters.copy()
    with left:
        sort = st.selectbox("Sort clusters by", ["Size", "Class number", "Frequency"])
        key = {"Size": ("n_segments", False), "Class number": ("Class", True),
               "Frequency": ("fdom_median", True)}[sort]
        cl = cl.sort_values(key[0], ascending=key[1])
        options = cl["Class"].tolist()
        sel = st.session_state.get("cls", options[0])
        box = st.container(height=720)
        with box:
            for row in cl.itertuples():
                c1, c2 = st.columns([1, 1.6])
                r = seg.loc[row.representative] if pd.notna(row.representative) else None
                if r is not None:
                    c1.image(thumb(r, 1.4, 0.9), width="stretch")
                if c2.button(label_of(row.Class),
                             key=f"cl_{row.Class}", width="stretch",
                             type="primary" if row.Class == sel else "secondary"):
                    st.session_state["cls"] = row.Class
                    st.session_state.pop("member", None)
                    st.rerun()
                c2.caption(f"{row.n_segments} segments")

    with right:
        row = res.clusters.set_index("Class").loc[sel]
        sub = f"  <span style='font-size:0.6em;color:gray'>class {sel}</span>" if not label_of(sel).startswith(("Class", "NIC")) else ""
        st.markdown(f"## {label_of(sel)}{sub}", unsafe_allow_html=True)
        conf = res.config["evaluation"]["confident_membership"]
        m = st.columns(3)
        kpi(m[0], "Segments", int(row.n_segments), f"{row.pct_of_all:.1f}% of all")
        kpi(m[1], "Confident members", "–" if pd.isna(row.confident_pct) else f"{row.confident_pct:.0f}%",
            f"membership {conf} or higher")
        cc = row.closest_class
        kpi(m[2], "Closest cluster", "–" if pd.isna(cc) else label_of(int(cc)),
            "" if pd.isna(cc) else f"similarity {row.similarity_to_closest:.2f}",
            "Fuzzy similarity between membership profiles (IndiceSimilitud.m)")
        m = st.columns(3)
        kpi(m[0], "Dominant frequency", fmt_hz(row.fdom_median),
            f"typically {fmt_hz(row.fdom_p10)} – {fmt_hz(row.fdom_p90)}")
        kpi(m[1], "Recordings", int(row.n_recordings), f"biggest contributes {row.top_recording_pct:.0f}%")
        kpi(m[2], "Duration (median)", f"{row.length_median:.2f} s",
            f"band {fmt_hz(row.fmin_median)} – {fmt_hz(row.fmax_median)}")

        st.markdown("#### Most representative element")
        if pd.notna(row.representative):
            segment_detail(seg.loc[int(row.representative)], f"rep_{sel}")

        st.markdown("#### Members")
        c1, c2, c3 = st.columns([2, 2, 3])
        order = c1.selectbox("Show", ["Most typical first", "Borderline first", "Dominant frequency", "Random"], key=f"ord_{sel}")
        n_show = c2.select_slider("How many", [12, 24, 48, 96, 192, 384, 768, 1536, "All"], value=96, key=f"n_{sel}")
        c3.caption("The number on each tile is its membership. Borderline members show where the "
                   "cluster's edges are; if they look like a different sound, the cluster is mixed.")
        mem = res.members(sel, "borderline" if order.startswith("Border") else "typical")
        if order == "Dominant frequency":
            mem = mem.sort_values("Fdom", ascending=True, kind="mergesort")
        elif order == "Random":
            mem = mem.sample(frac=1, random_state=0)
        if n_show != "All":
            mem = mem.head(n_show)
        shown = [int(i) for i in mem["SegmentID"]]
        pick_key = lambda sid: f"pick_{sel}_{sid}"  # noqa: E731
        hist_key = f"pick_hist_{sel}"

        def _pick(ids, value):
            for sid in ids:
                st.session_state[pick_key(sid)] = value
            st.session_state[hist_key] = []

        def _on_pick_change(sid):
            hist = [x for x in st.session_state.get(hist_key, []) if x != sid]
            hist.append(sid)
            st.session_state[hist_key] = hist[-2:]

        hist = st.session_state.get(hist_key, [])
        can_range = len(hist) == 2 and hist[0] in shown and hist[1] in shown
        if can_range:
            i0, i1 = shown.index(hist[0]), shown.index(hist[1])
            range_ids = shown[min(i0, i1):max(i0, i1) + 1]
            range_val = bool(st.session_state.get(pick_key(hist[1]), True))
            range_label = f"{'Select' if range_val else 'Deselect'} range ({len(range_ids)})"
        else:
            range_ids, range_val = [], True
            range_label = "Select range"

        p1, p2, p3, p4 = st.columns([1.3, 1.1, 1.3, 3.3], vertical_alignment="center")
        p1.button(f"Select all shown ({len(shown)})", on_click=_pick, args=(shown, True),
                  key=f"pickall_{sel}", width="stretch")
        p2.button("Clear selection", on_click=_pick, args=(shown, False),
                  key=f"pickclr_{sel}", width="stretch")
        p3.button(range_label, on_click=_pick, args=(range_ids, range_val),
                  disabled=not can_range, key=f"pickrng_{sel}", width="stretch",
                  help="Tick (or untick) two segments, then click here to apply to everything between them.")
        p4.caption("Tick the segments that belong to the sound (or tick two and click Select range), "
                   "then add them to a saved class below.")
        saved_keys: dict[str, list[str]] = {}
        for sc in store.names():
            sc_df = store.load(sc)
            if len(sc_df) and "Key" in sc_df.columns:
                for k in sc_df["Key"].astype(str):
                    saved_keys.setdefault(k, []).append(sc)
        mem_keys = segment_key(mem).tolist() if len(mem) else []
        key_by_sid = {sid: k for sid, k in zip(shown, mem_keys)}

        def _select_member(sid):
            st.session_state["member"] = sid
            st.session_state.pop("quick_play", None)

        def _quick_play(sid):
            st.session_state["quick_play"] = sid
            st.session_state["quick_play_auto"] = True

        active_member = st.session_state.get("member")
        quick_play_id = st.session_state.get("quick_play")
        quick_play_auto = st.session_state.pop("quick_play_auto", False)
        st.markdown(
            """
            <style>
            [data-testid="stHorizontalBlock"]:has(> :nth-child(12)) {
                column-gap: 0 !important;
            }
            [data-testid="stHorizontalBlock"]:has(> :nth-child(12)) > :nth-child(2n):not(:last-child) {
                padding-right: 0.5rem;
            }
            [data-testid="stHorizontalBlock"]:has(> :nth-child(12)) > :nth-child(2n+3) {
                padding-left: 0.5rem;
            }
            [data-testid="stHorizontalBlock"]:has(> :nth-child(12)) > :nth-child(2n+1) button {
                border-radius: 999px 0 0 999px !important;
                border-right-width: 0 !important;
            }
            [data-testid="stHorizontalBlock"]:has(> :nth-child(12)) > :nth-child(2n) button {
                border-radius: 0 999px 999px 0 !important;
            }
            [data-testid="stHorizontalBlock"]:has(> :nth-child(6)) [data-testid="stCheckbox"] label {
                max-width: 100%;
                overflow: hidden;
            }
            [data-testid="stHorizontalBlock"]:has(> :nth-child(6)) [data-testid="stCheckbox"] p {
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        ncol = 6
        for i in range(0, len(mem), ncol):
            row_df = mem.iloc[i:i + ncol]
            row_keys = mem_keys[i:i + ncol]
            row_ids = [int(x) for x in row_df["SegmentID"]]
            cols = st.columns(ncol)
            for col, r, seg_k in zip(cols, row_df.itertuples(), row_keys):
                with col:
                    sid = int(r.SegmentID)
                    in_saved = seg_k in saved_keys
                    if in_saved:
                        cls_text = ", ".join(dict.fromkeys(saved_keys[seg_k]))
                        cls_short = cls_text if len(cls_text) <= 18 else cls_text[:15] + "..."
                        cb_label = f"**✱** {cls_short}"
                    else:
                        cb_label = f"Segment {sid}"
                    st.checkbox(cb_label, key=pick_key(sid),
                                on_change=_on_pick_change, args=(sid,),
                                label_visibility="visible" if in_saved else "collapsed")
                    st.image(thumb(r), width="stretch")
            bcols = st.columns([2.2, 1] * ncol, gap="small")
            for j, r in enumerate(row_df.itertuples()):
                sid = int(r.SegmentID)
                star = "★ " if r.IsRepresentative else ""
                bcols[2 * j].button(
                    f"{star}⤢ {r.MembershipAssigned:.2f}", key=f"m_{sel}_{sid}",
                    on_click=_select_member, args=(sid,),
                    type="primary" if sid == active_member else "secondary",
                    width="stretch",
                )
                bcols[2 * j + 1].button(
                    "▶", key=f"qp_{sel}_{sid}",
                    on_click=_quick_play, args=(sid,),
                    type="primary" if sid == quick_play_id else "secondary",
                    width="stretch", help="Quick play audio",
                )
            play_slot = st.empty()
            if quick_play_id in row_ids:
                qr = seg.loc[quick_play_id]
                if int(qr.Class) == sel:
                    qx, qfs = clip(qr.Path, qr.Start, qr.End, 0.5, res.config.get("channel", 1))
                    play_slot.audio(qx, sample_rate=qfs, autoplay=quick_play_auto)
            detail_slot = st.empty()
            if active_member in row_ids:
                r = seg.loc[active_member]
                if int(r.Class) == sel:
                    with detail_slot.container(border=True):
                        st.markdown(f"##### Segment {int(r.SegmentID)}")
                        segment_detail(r, f"mem_{sel}")

        picked = [sid for sid in shown if st.session_state.get(pick_key(sid))]
        st.markdown("#### Add the selection to a saved class")
        NEW = "➕ New saved class"
        existing = store.names()
        guess = label_of(sel)
        s1, s2, s3 = st.columns([2.2, 2.2, 1.4])
        target = s1.selectbox("Saved class", [NEW] + existing,
                              index=(existing.index(guess) + 1) if guess in existing else 0,
                              key=f"sc_target_{sel}",
                              help=f"Saved classes live in {store.folder} and are shared by every run")
        if target == NEW:
            sc_name = s2.text_input("Name", value="" if guess.startswith(("Class", "NIC")) else guess,
                                    placeholder="e.g. Leucostethus jota call", key=f"sc_name_{sel}")
            sc_cat = s3.selectbox("Category", CATEGORIES, key=f"sc_cat_{sel}")
        else:
            sc_name, sc_cat = target, None
            info = store.info(target)
            s2.caption(f"{info.get('n_segments', 0)} segments so far · "
                       f"{info.get('category') or 'no category'}")
        def _do_add(ids_to_add):
            try:
                added, dup = store.add(sc_name, res, ids_to_add, source_class=sel, category=sc_cat)
                msg = f"Added {added} segment(s) to '{sc_name.strip()}'"
                if dup:
                    msg += f" ({dup} were already there)"
                _, probs = store.build_library([sc_name.strip()])
                warn = next(iter(probs.values())) if probs else None
                st.session_state[f"sc_msg_{sel}"] = ("success", msg + ". See them in the Saved classes tab.", warn)
            except Exception as ex:  # noqa: BLE001
                st.session_state[f"sc_msg_{sel}"] = ("error", str(ex), None)

        _dialog = getattr(st, "dialog", getattr(st, "experimental_dialog", None))
        if _dialog is not None:
            @_dialog("Segment(s) already in Saved classes")
            def _confirm_add_dialog(all_ids, already_list):
                already_set = {sid for sid, _ in already_list}
                new_ids = [sid for sid in all_ids if sid not in already_set]
                st.warning(
                    f"{len(already_list)} of the {len(all_ids)} selected segment(s) "
                    "are already in Saved classes:"
                )
                preview = "\n".join(
                    f"- **Segment {sid}** (in {', '.join(dict.fromkeys(cls_list))})"
                    for sid, cls_list in already_list[:15]
                )
                if len(already_list) > 15:
                    preview += f"\n- *…and {len(already_list) - 15} more*"
                st.markdown(preview)
                b_cols = st.columns(3 if new_ids else 2)
                idx = 0
                if new_ids:
                    if b_cols[idx].button(f"Add only new ({len(new_ids)})", type="primary", width="stretch"):
                        _do_add(new_ids)
                        st.rerun()
                    idx += 1
                if b_cols[idx].button(f"Add all anyway ({len(all_ids)})",
                                      type="secondary" if new_ids else "primary", width="stretch"):
                    _do_add(all_ids)
                    st.rerun()
                if b_cols[idx + 1].button("Cancel", width="stretch"):
                    st.rerun()

        if st.button(f"Add {len(picked)} selected segment(s)", type="primary",
                     disabled=not picked, key=f"sc_add_{sel}"):
            if not sc_name.strip():
                st.warning("Give the saved class a name first.")
            elif target == NEW and sc_name.strip() in existing:
                st.warning(f"'{sc_name}' already exists; choose it in the list to add to it.")
            else:
                already = [
                    (sid, saved_keys[key_by_sid[sid]])
                    for sid in picked
                    if key_by_sid.get(sid) in saved_keys
                ]
                if already and _dialog is not None:
                    _confirm_add_dialog(picked, already)
                else:
                    _do_add(picked)
                    st.rerun()

        sc_feedback = st.session_state.pop(f"sc_msg_{sel}", None)
        if sc_feedback:
            kind, msg, warn = sc_feedback
            getattr(st, kind)(msg)
            if warn:
                st.warning(warn)


# -------------------------------------------------------------- recordings
with tab_r:
    rec = (seg.groupby("Path", sort=False)
              .agg(File=("File", "first"), n=("SegmentID", "size"))
              .reset_index())
    rec["Folder"] = rec["Path"].map(lambda p: Path(p).parent.name)
    many_folders = rec["Folder"].nunique() > 1
    paths = rec["Path"].tolist()
    info = rec.set_index("Path")

    def _fmt(p):
        r = info.loc[p]
        return f"{r.Folder}/{r.File}  ({r.n} segments)" if many_folders else f"{r.File}  ({r.n} segments)"

    if st.session_state.get("rec_path") not in paths:
        st.session_state["rec_path"] = paths[0]

    def _step(d):
        i = paths.index(st.session_state["rec_path"])
        st.session_state["rec_path"] = paths[(i + d) % len(paths)]

    c0, c1, c2 = st.columns([0.6, 6, 0.6], vertical_alignment="bottom")
    c0.button("◀", on_click=_step, args=(-1,), width="stretch", help="Previous recording")
    c1.selectbox("Recording", paths, format_func=_fmt, key="rec_path")
    c2.button("▶", on_click=_step, args=(1,), width="stretch", help="Next recording")
    path = st.session_state["rec_path"]
    rs = seg[seg["Path"] == path].sort_values("Start")

    try:
        dur = audio_duration(path)
    except Exception as e:  # noqa: BLE001
        st.error(f"Cannot open the audio: {e}")
        dur = None
    if dur:
        fs_rec = int(rs["SampleRate"].iloc[0]) if "SampleRate" in rs and len(rs) else 44100
        o1, o2 = st.columns(2)
        win = o1.slider("Time window (s)", 0.0, round(dur, 2),
                        (0.0, round(min(dur, 60.0), 2)), step=0.5, key=f"win_{path}")
        fr = o2.slider("Frequency (kHz)", 0.0, fs_rec / 2000, (0.0, fs_rec / 2000), step=0.5,
                       key=f"fr_{path}")
        present = sorted(rs["Class"].unique())
        o3, o4, o5 = st.columns([5, 1.3, 1.3], vertical_alignment="bottom")
        show_cls = o3.multiselect("Classes", present, default=[c for c in present if c != 1],
                                  format_func=label_of, key=f"rc_{path}",
                                  help="NIC (grey, dashed) is hidden by default")
        show_text = o4.checkbox("Class names", value=True, key="rec_text")
        min_m = o5.number_input("Min. membership", 0.0, 1.0, 0.0, 0.05, key="rec_minm")

        vis = rs[rs["Class"].isin(show_cls) & (rs["MembershipAssigned"] >= min_m)
                 & (rs["End"] >= win[0]) & (rs["Start"] <= win[1])]
        boxes = tuple((float(r.Start), float(r.End), float(r.FminVoc), float(r.FmaxVoc),
                       class_colour(r.Class),
                       (str(int(r.Class)) if label_of(r.Class).startswith(("Class", "NIC"))
                        else label_of(r.Class)),
                       bool(r.Class == 1))
                      for r in vis.itertuples())
        with st.spinner("Drawing spectrogram…"):
            png = recording_png(path, float(win[0]), float(win[1]), fr[0] * 1000, fr[1] * 1000,
                                boxes, show_text, res.config.get("channel", 1), _spec_mode())
        st.image(png, width="stretch")

        # legend: colour, class, segments in this window
        counts = vis["Class"].value_counts()
        if len(counts):
            items = "".join(
                f"<span style='display:inline-block;margin:2px 14px 2px 0;white-space:nowrap'>"
                f"<span style='display:inline-block;width:12px;height:12px;background:{class_colour(c)};"
                f"border-radius:2px;margin-right:5px;vertical-align:-1px'></span>"
                f"{label_of(c)} · {counts[c]}</span>"
                for c in sorted(counts.index, key=lambda c: -counts[c]))
            st.markdown(f"<div style='font-size:0.85rem'>{items}</div>", unsafe_allow_html=True)
        else:
            st.caption("No segments of the selected classes in this window.")

        x, fs = clip(path, float(win[0]), float(win[1]), 0.0, res.config.get("channel", 1))
        st.audio(x, sample_rate=fs)

        st.markdown(f"##### Segments in this window ({len(vis)})")
        cols = ["SegmentID", "Start", "End", "Fdom", "FminVoc", "FmaxVoc", "Class", "MembershipAssigned"]
        tv = vis[cols].assign(Name=vis["Class"].map(label_of))
        ev = st.dataframe(tv, hide_index=True, width="stretch", height=260,
                          on_select="rerun", selection_mode="single-row", key=f"rectable_{path}")
        if ev.selection.rows:
            r = seg.loc[int(tv.iloc[ev.selection.rows[0]]["SegmentID"])]
            segment_detail(r, "rec")

# ---------------------------------------------------------------- segments
with tab_s:
    f1, f2, f3 = st.columns([3, 3, 2])
    classes = f1.multiselect("Classes", sorted(seg["Class"].unique()), format_func=label_of)
    files = f2.multiselect("Recordings", sorted(seg["File"].unique()))
    mmin = f3.slider("Min. membership", 0.0, 1.0, 0.0, 0.05)
    t = res.table()
    if classes:
        t = t[t["Class"].isin(classes)]
    if files:
        t = t[t["File"].isin(files)]
    t = t[t["MembershipAssigned"] >= mmin]
    show = [c for c in t.columns if c not in ("Path", "SampleRate", "Datetime")]
    ev = st.dataframe(t[show], hide_index=True, width="stretch", height=420,
                      on_select="rerun", selection_mode="single-row", key="segtable")
    st.caption(f"{len(t):,} segments. Click a row to see and hear it.")
    if ev.selection.rows:
        r = seg.loc[int(t.iloc[ev.selection.rows[0]]["SegmentID"])]
        segment_detail(r, "table")

# ---------------------------------------------------------------- activity
with tab_a:
    if (seg["Hour"] == 0).all() and seg["Datetime"].isna().all():
        st.info("Recording times could not be read from the file names, so there is no activity pattern.")
    else:
        default = res.clusters.sort_values("n_segments", ascending=False)["Class"]
        default = [c for c in default if c != 1][:6]
        pick = st.multiselect("Clusters", sorted(seg["Class"].unique()), default=default,
                              format_func=label_of, key="act")
        per = st.radio("Count", ["Detections", "Detections per recording"], horizontal=True)
        d = seg[seg["Class"].isin(pick)]
        tab = d.groupby(["Hour", "Class"]).size().unstack(fill_value=0).reindex(range(24), fill_value=0)
        if per.endswith("recording"):
            nrec = seg.groupby("Hour")["File"].nunique().reindex(range(24)).replace(0, np.nan)
            tab = tab.div(nrec, axis=0).fillna(0)
        tab.columns = [label_of(c) for c in tab.columns]
        st.bar_chart(tab, x_label="Hour of day", y_label=per)
        sites = seg["Site"].dropna().unique() if "Site" in seg else []
        if len(sites) > 1:
            st.markdown("##### By site")
            pv = d.assign(Name=d["Class"].map(label_of)).pivot_table(
                index="Site", columns="Name", values="SegmentID", aggfunc="count", fill_value=0)
            st.dataframe(pv, width="stretch")

# ----------------------------------------------------------- saved classes
def safe_png(fn, *args):
    """A spectrogram, or None when the recording cannot be found."""
    try:
        return fn(*args)
    except Exception:  # noqa: BLE001
        return None


def hourly_and_daily(d: pd.DataFrame):
    """Detections per hour of day and per date (from Datetime, else Hour)."""
    dt = pd.to_datetime(d["Datetime"], errors="coerce") if "Datetime" in d else pd.Series(pd.NaT, index=d.index)
    start = pd.to_numeric(d["Start"], errors="coerce").fillna(0)
    when = dt + pd.to_timedelta(start, unit="s")
    hour = when.dt.hour.where(when.notna(), d.get("Hour"))
    per_hour = hour.dropna().astype(int).value_counts().reindex(range(24), fill_value=0)
    per_day = when.dropna().dt.date.value_counts().sort_index()
    return per_hour, per_day


with tab_sc:
    names = store.names()
    if not names:
        st.info("No saved classes yet. In **Clusters**, tick the segments that belong to a sound "
                "and add them to a new saved class. Saved classes are kept in "
                f"`{store.folder}` and are shared by every run, so you can keep adding segments "
                "from other datasets.")
    else:
        left, right = st.columns([1, 3.2], gap="medium")
        with left:
            if st.session_state.get("sc_sel") not in names:
                st.session_state["sc_sel"] = names[0]
            summ = store.summary().set_index("Name")
            box = st.container(height=720)
            with box:
                for n in names:
                    r = summ.loc[n]
                    c1, c2 = st.columns([1, 1.6])
                    sc_d = store.load(n)
                    if len(sc_d):
                        if "MembershipAssigned" in sc_d.columns and sc_d["MembershipAssigned"].notna().any():
                            rep = sc_d.loc[sc_d["MembershipAssigned"].idxmax()]
                        else:
                            rep = sc_d.iloc[0]
                        png = safe_png(thumb, rep, 1.4, 0.9)
                        if png is not None:
                            c1.image(png, width="stretch")
                    if c2.button(n, key=f"scb_{n}", width="stretch",
                                 type="primary" if n == st.session_state["sc_sel"] else "secondary"):
                        st.session_state["sc_sel"] = n
                        st.session_state.pop("sc_member", None)
                        st.rerun()
                    c2.caption(f"{r.Segments} segments · {r.Runs} run(s)"
                               + (f" · {r.Category}" if r.Category else ""))
            st.caption(f"Folder: `{store.folder}`")

        with right:
            name = st.session_state["sc_sel"]
            info = store.info(name)
            d = store.load(name)
            st.markdown(f"## {name}")
            if d.empty:
                st.warning("This saved class is empty.")
            m = st.columns(4)
            kpi(m[0], "Segments", len(d), f"prototype from {info.get('n', len(d))} segments")
            kpi(m[1], "Recordings", d["Path"].map(file_name_of).nunique() if len(d) else 0)
            kpi(m[2], "Runs", d["SourceRun"].nunique() if len(d) else 0,
                f"from {d['SourceClass'].nunique()} cluster(s)" if len(d) else "")
            kpi(m[3], "Dominant frequency", fmt_hz(d["Fdom"].median()) if len(d) else "–",
                f"typically {fmt_hz(d['Fdom'].quantile(.1))} – {fmt_hz(d['Fdom'].quantile(.9))}" if len(d) else "")

            with st.expander("Name, category and notes"):
                c1, c2 = st.columns([1.4, 3])
                new_name = c1.text_input("Name", value=name, key=f"scname_{name}")
                prev = info.get("category", "")
                cat = c1.selectbox("Category", CATEGORIES,
                                   index=CATEGORIES.index(prev) if prev in CATEGORIES else 0,
                                   key=f"sccat_{name}")
                notes = c2.text_area("Notes", value=info.get("notes", ""), key=f"scnotes_{name}")
                b1, b2 = st.columns([1, 2])
                if b1.button("Save", key=f"scinfo_{name}"):
                    try:
                        target_name = store.rename(name, new_name) if new_name.strip() != name else name
                        store.update_info(target_name, cat, notes)
                        if target_name != name:
                            st.session_state["sc_sel"] = target_name
                            st.session_state.pop("sc_member", None)
                            st.session_state.pop("sc_quick_play", None)
                            st.rerun()
                        st.success("Saved.")
                    except Exception as ex:  # noqa: BLE001
                        st.error(str(ex))
                with b2.popover("Delete this saved class"):
                    st.write(f"Delete **{name}** and its CSV from `{store.folder}`? This cannot be undone.")
                    if st.button("Delete", type="primary", key=f"scdel_{name}"):
                        store.delete(name)
                        st.session_state.pop("sc_sel", None)
                        st.rerun()

            st.caption("To add more segments, open a cluster in **Clusters** (in this run or in a run of "
                       "another dataset), tick them and choose this class.")
            t_clean, t_table, t_time, t_search, t_exp = st.tabs(
                ["Segments", "Table", "Temporal pattern", "Search new recordings", "Export"])

            with t_clean:
                if len(d):
                    c1, c2, c3 = st.columns([2, 2, 3])
                    order = c1.selectbox("Show", ["As added", "Membership (low first)", "Dominant frequency",
                                                  "Recording and time"], key=f"scord_{name}")
                    n_show = c2.select_slider("How many", [12, 24, 48, 96, 192, 384, 768, 1536, "All"], value=96,
                                              key=f"scn_{name}")
                    if order.startswith("Membership"):
                        dv = d.sort_values("MembershipAssigned", kind="mergesort")
                    elif order == "Dominant frequency":
                        dv = d.sort_values("Fdom", kind="mergesort")
                    elif order.startswith("Recording"):
                        dv = d.sort_values(["File", "Start"], kind="mergesort")
                    else:
                        dv = d
                    if n_show != "All":
                        dv = dv.head(n_show)
                    keys = dv["Key"].tolist()
                    keep_key = lambda k: f"keep_{name}_{k}"  # noqa: E731
                    sc_hist_key = f"sc_hist_{name}"
                    for k in keys:
                        st.session_state.setdefault(keep_key(k), True)

                    def _keep(ks, value):
                        for k in ks:
                            st.session_state[keep_key(k)] = value
                        st.session_state[sc_hist_key] = []

                    def _on_keep_change(k):
                        hist = [x for x in st.session_state.get(sc_hist_key, []) if x != k]
                        hist.append(k)
                        st.session_state[sc_hist_key] = hist[-2:]

                    sc_hist = st.session_state.get(sc_hist_key, [])
                    can_sc_range = len(sc_hist) == 2 and sc_hist[0] in keys and sc_hist[1] in keys
                    if can_sc_range:
                        i0, i1 = keys.index(sc_hist[0]), keys.index(sc_hist[1])
                        sc_range_keys = keys[min(i0, i1):max(i0, i1) + 1]
                        sc_range_val = bool(st.session_state.get(keep_key(sc_hist[1]), True))
                        sc_range_label = f"{'Select' if sc_range_val else 'Deselect'} range ({len(sc_range_keys)})"
                    else:
                        sc_range_keys, sc_range_val = [], True
                        sc_range_label = "Select range"

                    drop = [k for k in keys if not st.session_state.get(keep_key(k), True)]
                    p1, p2, p3, p4 = st.columns([1.1, 1.2, 1.3, 1.4], vertical_alignment="center")
                    p1.button("Tick all shown", on_click=_keep, args=(keys, True), key=f"sckall_{name}",
                              width="stretch")
                    p2.button("Untick all shown", on_click=_keep, args=(keys, False), key=f"scukall_{name}",
                              width="stretch")
                    p3.button(sc_range_label, on_click=_keep, args=(sc_range_keys, sc_range_val),
                              disabled=not can_sc_range, key=f"scrng_{name}", width="stretch",
                              help="Click two checkboxes, then click here to apply to everything between them.")
                    rm = p4.button(f"Remove {len(drop)} unticked", type="primary", disabled=not drop,
                                   key=f"scrm_{name}", width="stretch")
                    st.caption("Untick segments (or untick two and click Deselect range) to remove them or "
                               "move them to another saved class below.")
                    if rm:
                        n = store.remove_segments(name, drop)
                        for k in drop:
                            st.session_state.pop(keep_key(k), None)
                        st.session_state.pop(sc_hist_key, None)
                        st.session_state.pop("sc_member", None)
                        st.session_state["sc_msg"] = f"Removed {n} segment(s) from '{name}'."
                        st.rerun()
                    if "sc_msg" in st.session_state:
                        st.success(st.session_state.pop("sc_msg"))
                    def _select_sc_member(k):
                        st.session_state["sc_member"] = k
                        st.session_state.pop("sc_quick_play", None)

                    def _sc_quick_play(k):
                        st.session_state["sc_quick_play"] = k
                        st.session_state["sc_quick_play_auto"] = True

                    active_sc_member = st.session_state.get("sc_member")
                    sc_quick_play_id = st.session_state.get("sc_quick_play")
                    sc_quick_play_auto = st.session_state.pop("sc_quick_play_auto", False)
                    missing = 0
                    ncol = 6
                    for i in range(0, len(dv), ncol):
                        row_dv = dv.iloc[i:i + ncol]
                        row_keys = row_dv["Key"].tolist()
                        cols = st.columns(ncol)
                        for col, (j, r) in zip(cols, row_dv.iterrows()):
                            with col:
                                st.checkbox(f"Keep {r.Key}", key=keep_key(r.Key),
                                            on_change=_on_keep_change, args=(r.Key,),
                                            label_visibility="collapsed")
                                png = safe_png(thumb, r)
                                if png is None:
                                    missing += 1
                                    st.caption(f"🔇 {r.File}\n{r.Start:.2f}–{r.End:.2f} s")
                                else:
                                    st.image(png, width="stretch")
                        bcols = st.columns([2.2, 1] * ncol, gap="small")
                        for idx, (j, r) in enumerate(row_dv.iterrows()):
                            bcols[2 * idx].button(
                                f"⤢ {r.MembershipAssigned:.2f}", key=f"scm_{name}_{r.Key}",
                                on_click=_select_sc_member, args=(r.Key,),
                                type="primary" if r.Key == active_sc_member else "secondary",
                                width="stretch",
                                help=f"{r.File} · from {r.SourceRun}, cluster {r.SourceClass}",
                            )
                            bcols[2 * idx + 1].button(
                                "▶", key=f"scqp_{name}_{r.Key}",
                                on_click=_sc_quick_play, args=(r.Key,),
                                type="primary" if r.Key == sc_quick_play_id else "secondary",
                                width="stretch", help="Quick play audio",
                            )
                        play_slot = st.empty()
                        if sc_quick_play_id in row_keys:
                            qr = row_dv[row_dv["Key"] == sc_quick_play_id].iloc[0]
                            try:
                                qx, qfs = clip(qr.Path, qr.Start, qr.End, 0.5, res.config.get("channel", 1))
                                play_slot.audio(qx, sample_rate=qfs, autoplay=sc_quick_play_auto)
                            except Exception as ex:  # noqa: BLE001
                                play_slot.error(f"Cannot open the audio: {ex}")
                        detail_slot = st.empty()
                        if active_sc_member in row_keys:
                            r = row_dv[row_dv["Key"] == active_sc_member].iloc[0]
                            with detail_slot.container(border=True):
                                st.markdown(f"##### {r.File} · {r.Start:.2f}–{r.End:.2f} s")
                                try:
                                    segment_detail(r, f"sc_{name}")
                                except Exception as ex:  # noqa: BLE001
                                    st.error(f"Cannot open the audio: {ex}")
                    if missing:
                        st.warning(f"{missing} recording(s) not found on this computer. Start the dashboard "
                                   "with `--audio-dir <folder with the recordings>` to see and hear them.")

                    st.markdown("#### Move unticked segments to another saved class")
                    NEW_SC = "➕ New saved class"
                    others = [n for n in names if n != name]
                    m1, m2, m3 = st.columns([2.2, 2.2, 1.4])
                    dest = m1.selectbox("Destination class", [NEW_SC] + others,
                                        index=1 if others else 0,
                                        key=f"sc_mv_target_{name}")
                    if dest == NEW_SC:
                        mv_name = m2.text_input("New class name", placeholder="e.g. Leucostethus jota call",
                                                key=f"sc_mv_name_{name}")
                        mv_cat = m3.selectbox("Category", CATEGORIES, key=f"sc_mv_cat_{name}")
                    else:
                        mv_name, mv_cat = dest, None
                        dinfo = store.info(dest)
                        m2.caption(f"{dinfo.get('n_segments', 0)} segments so far · "
                                   f"{dinfo.get('category') or 'no category'}")
                    if st.button(f"Move {len(drop)} unticked segment(s)", type="primary",
                                 disabled=not drop, key=f"sc_mv_{name}"):
                        if not mv_name.strip():
                            st.warning("Give the destination saved class a name first.")
                        elif dest == NEW_SC and mv_name.strip() in names:
                            st.warning(f"'{mv_name.strip()}' already exists; choose it in the list to move into it.")
                        else:
                            try:
                                added, dup = store.move_segments(name, mv_name, drop, category=mv_cat)
                                for k in drop:
                                    st.session_state.pop(keep_key(k), None)
                                st.session_state.pop(sc_hist_key, None)
                                st.session_state.pop("sc_member", None)
                                msg = f"Moved {added} segment(s) from '{name}' to '{mv_name.strip()}'"
                                if dup:
                                    msg += f" ({dup} were already in '{mv_name.strip()}')"
                                st.session_state["sc_msg"] = msg + "."
                                st.rerun()
                            except Exception as ex:  # noqa: BLE001
                                st.error(str(ex))

            with t_table:
                if len(d):
                    runs = sorted(d["SourceRun"].unique())
                    pick = st.multiselect("Runs", runs, key=f"scruns_{name}") if len(runs) > 1 else []
                    tv = d[d["SourceRun"].isin(pick)] if pick else d
                    show = [c for c in tv.columns if not c.startswith("feat_") and c not in ("Key",)]
                    ev = st.dataframe(tv[show], hide_index=True, width="stretch", height=420,
                                      on_select="rerun", selection_mode="single-row",
                                      key=f"sctable_{name}")
                    st.caption(f"{len(tv):,} segments. Click a row to see and hear it. "
                               f"The raw features of each segment are kept apart "
                               f"(`{store._files(name)[2].name}`) and go into the training table (Export).")
                    if ev.selection.rows:
                        r = tv.iloc[ev.selection.rows[0]]
                        st.markdown(f"##### {r.File} · {r.Start:.2f}–{r.End:.2f} s")
                        try:
                            segment_detail(r, f"sctable_{name}")
                        except Exception as ex:  # noqa: BLE001
                            st.error(f"Cannot open the audio: {ex}")

            with t_time:
                if len(d):
                    per_hour, per_day = hourly_and_daily(d)
                    st.markdown("##### Detections per hour of day")
                    st.bar_chart(per_hour.rename("Detections"), x_label="Hour of day", y_label="Detections")
                    if len(per_day) > 1:
                        st.markdown("##### Detections per day")
                        st.bar_chart(per_day.rename("Detections"), x_label="Date", y_label="Detections")
                    if "Site" in d and d["Site"].nunique() > 1:
                        st.markdown("##### By site")
                        st.dataframe(d["Site"].value_counts().rename("Detections"), width="stretch")
                    st.caption("Counts only the recordings where the class was saved; recordings without "
                               "detections are not in the saved class.")

            with t_search:
                _, probs = store.build_library()
                if name in probs:
                    st.warning(probs[name])
                default_lib = store.folder.resolve() == default_folder().resolve()
                lib_arg = "" if default_lib else f' "{store.folder}"'
                st.markdown("Look for this class (LAMDA with fixed prototypes, NIC for everything else, "
                            "as `mLAMDA_fuzzy_3pi_apract.m`) in a folder of new recordings:")
                st.code(f'aureas search "/path/to/new/recordings"{lib_arg} -s "{name}"', language="bash")
                others = [n for n in names if n != name and n not in probs]
                if others:
                    st.markdown("Or several saved classes at once (without `-s`: all of them):")
                    st.code(f'aureas search "/path/to/new/recordings"{lib_arg} -s '
                            + " ".join(f'"{n}"' for n in [name] + others), language="bash")
                st.caption("The search opens its own dashboard: the clusters are your saved classes and the "
                           "NIC. Tick the correct detections and add them to the saved class to keep "
                           f"improving it. The library file is `{store.library_path}`.")

            with t_exp:
                st.download_button(f"Download '{name}' (CSV)",
                                   d.to_csv(index=False).encode("utf-8-sig"),
                                   file_name=f"{store._files(name)[0].name}", mime="text/csv",
                                   key=f"scdl_{name}")
                tr = store.training_table()
                st.download_button(f"Download all saved classes as a training table ({len(tr):,} segments, "
                                   f"{len(names)} classes)",
                                   tr.to_csv(index=False).encode("utf-8-sig"),
                                   file_name="saved_classes_training.csv", mime="text/csv", key="scdl_all")
                st.caption("The training table has a Label column (the saved class) and the raw features "
                           "feat_* of every segment, for a supervised classifier. The files are also in "
                           f"`{store.folder}`.")

# ------------------------------------------------------------------ export
with tab_e:
    st.markdown("The CSV has the same columns as the MATLAB Excel (File … Class, Membership), "
                "followed by Label (your names), Year, Site, Path and the other extras.")
    csv = res.table().to_csv(index=False).encode()
    st.download_button("Download segments CSV", csv, file_name=meta["csv"], mime="text/csv")
    st.download_button("Download cluster summary", res.clusters.drop(columns=["stability", "cohesion"], errors="ignore").to_csv(index=False).encode(),
                       file_name="clusters.csv", mime="text/csv")
    st.caption(f"Run folder: `{res.path}`  ·  Sonotype library: `{store.folder}`")
