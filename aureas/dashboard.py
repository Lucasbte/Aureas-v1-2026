"""Aureas dashboard (Streamlit).

    aureas dashboard <run folder> [--saved-classes FOLDER] [--audio-dir FOLDER]

Tabs
----
* **Clusters**: list of clusters with their representative element; for the
  selected cluster: summary numbers, the most representative segment
  (spectrogram in context + audio) and a paged grid of members (sortable by
  membership, dominant frequency or selection), each with a tick box to add
  it to a saved class. Ticks are kept when you change page.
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
import streamlit.components.v1 as components  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from aureas.collation import remove_vertical_lines  # noqa: E402
from aureas.config import DEFAULTS  # noqa: E402
from aureas.denoising import denoise  # noqa: E402
from aureas.io import load_audio as _load_audio  # noqa: E402
from aureas.matlab_compat import spectrogram  # noqa: E402
from aureas.results import Results  # noqa: E402
from aureas.saved_classes import (SavedClasses, default_folder, file_name_of,
                                 safe_file_name, segment_key)  # noqa: E402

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


@st.cache_data(ttl=300, max_entries=8, show_spinner=False)
def _audio_index(folders: tuple) -> dict:
    """file name -> path for every recording under ``folders``."""
    idx = {}
    for d in folders:
        d = Path(d)
        if d.is_dir():
            for f in d.rglob("*"):
                if f.is_file() and f.suffix.lower() in AUDIO_EXT:
                    idx.setdefault(f.name, str(f))
    return idx


def resolve_audio(path: str) -> str:
    """The recording itself if it exists, else a file with the same name in
    ``--audio-dir`` (or the run's audio_dir)."""
    if Path(path).exists():
        return path
    folders = tuple(dict.fromkeys(
        str(d) for d in (ARGS.audio_dir, res.config.get("audio_dir")) if d
    ))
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


@st.cache_data(max_entries=8, show_spinner=False)
def _recording_spectrum(path: str, a: float, b: float, f0: float, f1: float,
                        channel: int, spec_mode: str):
    """Cached base spectrogram, independent of segment overlays and labels."""
    img, _, _, f0, hi_f, is_den = _spec_slice(
        path, a, b, f0, f1, 1024, 0.5, spec_mode, channel, use_full_recording=True
    )
    return img, f0, hi_f, is_den


@st.cache_data(max_entries=200, show_spinner=False)
def recording_png(path: str, a: float, b: float, f0: float, f1: float, boxes: tuple,
                  show_text: bool, channel: int = 1,
                  spec_mode: str = SPEC_MODES[0]) -> bytes:
    """Draw a cached base spectrogram with the requested segment overlays.
    ``boxes`` = ((t0, t1, flo, fhi, colour, text, dashed), ...)"""
    img, f0, hi_f, is_den = _recording_spectrum(path, a, b, f0, f1, channel, spec_mode)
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


_BASE_NAMES = dict(zip(res.clusters["Class"].astype(int), res.clusters["Name"]))
_CUSTOM_LABELS = {
    int(r["Class"]): r["Label"]
    for _, r in res.labels.iterrows()
    if isinstance(r["Label"], str) and r["Label"]
}


def label_of(cls: int) -> str:
    c = int(cls)
    return _CUSTOM_LABELS.get(c) or _BASE_NAMES.get(c, f"Class {c}")


def kpi(col, label, value, sub="", help=""):
    tip = f" title='{help}'" if help else ""
    col.markdown(
        f"<div{tip} style='border-left:2px solid #d0d7de;padding:2px 0 6px 12px;margin-bottom:10px'>"
        f"<div style='color:#57606a;font-size:0.85rem'>{label}{' ⓘ' if help else ''}</div>"
        f"<div style='font-size:1.6rem;font-weight:600;line-height:1.3'>{value}</div>"
        f"<div style='color:#57606a;font-size:0.8rem'>{sub}</div></div>", unsafe_allow_html=True)


def fmt_hz(v):
    return f"{v / 1000:.2f} kHz" if pd.notna(v) else "–"


def safe_png(fn, *args):
    """A spectrogram, or None when the recording cannot be found."""
    try:
        return fn(*args)
    except Exception:  # noqa: BLE001
        return None


def saved_preview_row(sc_d: pd.DataFrame, sc_info: dict):
    """Return (row, is_favorite) for a saved class's favorite or fallback segment."""
    if sc_d.empty:
        return None, False
    fav_key = sc_info.get("favorite")
    if fav_key and "Key" in sc_d.columns:
        hit = sc_d[sc_d["Key"] == fav_key]
        if len(hit):
            return hit.iloc[0], True
    if "MembershipAssigned" in sc_d.columns and sc_d["MembershipAssigned"].notna().any():
        return sc_d.loc[sc_d["MembershipAssigned"].idxmax()], False
    return sc_d.iloc[0], False


def _store_rev() -> int:
    return int(st.session_state.get("store_rev", 0))


def _bump_store() -> None:
    st.session_state["store_rev"] = _store_rev() + 1


def _remember_widget_value(widget_key: str, memory_key: str) -> None:
    """Mirror a widget value into non-widget state before tab cleanup."""
    if widget_key in st.session_state:
        st.session_state[memory_key] = st.session_state[widget_key]


@st.cache_data(max_entries=32, show_spinner=False)
def _sorted_members(run_path: str, cls: int, order: str, ascending: bool) -> pd.DataFrame:
    if order == "Membership":
        return res.members(cls, "borderline" if ascending else "typical").sort_values(
            "MembershipAssigned", ascending=ascending, kind="mergesort"
        )
    if order == "Dominant frequency":
        return res.members(cls, "typical").sort_values("Fdom", ascending=ascending, kind="mergesort")
    return res.members(cls, "typical")


@st.cache_data(max_entries=8, show_spinner=False)
def _saved_keys_map(folder: str, rev: int) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for sc in store.names():
        sc_df = store.load(sc)
        if len(sc_df) and "Key" in sc_df.columns:
            for k in sc_df["Key"].astype(str):
                out.setdefault(k, []).append(sc)
    return out


@st.cache_data(max_entries=8, show_spinner=False)
def _saved_sidebar_rows(folder: str, rev: int):
    summ = store.summary().set_index("Name")
    previews, dominant_frequency = {}, {}
    for n in summ.index:
        saved = store.load(n)
        previews[n] = saved_preview_row(saved, store.info(n))[0]
        dominant_frequency[n] = float(saved["Fdom"].median()) if len(saved) else np.nan
    return summ, previews, dominant_frequency


@st.cache_data(max_entries=4, show_spinner=False)
def _cached_saved_segments(folder: str, rev: int) -> pd.DataFrame:
    frames = [store.load(name) for name in store.names()]
    frames = [frame for frame in frames if len(frame)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


@st.cache_data(max_entries=8, show_spinner=False)
def _saved_class_umap(folder: str, rev: int, name: str):
    """Return 2D UMAP coordinates for a class's saved features and prototype."""
    from sklearn.preprocessing import StandardScaler
    from umap import UMAP

    feats = store.features(name)
    feature_cols = [column for column in feats.columns if column.startswith("feat_")]
    if not feature_cols or len(feats) < 3:
        return None, None
    values = feats[feature_cols].to_numpy(dtype=float)
    valid = np.isfinite(values).all(axis=1)
    if valid.sum() < 3:
        return None, None
    valid_feats = feats.loc[valid].reset_index(drop=True)
    values = values[valid]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(values)
    mapper = UMAP(n_components=2, n_neighbors=min(15, len(scaled) - 1),
                  min_dist=0.15, metric="euclidean", random_state=42)
    coordinates = mapper.fit_transform(scaled)
    info = store.info(name)
    prototype = info.get("prototype")
    if prototype is None or len(prototype) != len(feature_cols):
        prototype_xy = None
    else:
        prototype_xy = mapper.transform(scaler.transform(
            np.asarray(prototype, dtype=float).reshape(1, -1)
        ))[0]
    points = pd.DataFrame({"Key": valid_feats["Key"].astype(str),
                           "UMAP 1": coordinates[:, 0], "UMAP 2": coordinates[:, 1]})
    return points, prototype_xy


@st.cache_data(max_entries=16, show_spinner=False)
def _saved_class_gads(folder: str, rev: int, name: str):
    """LAMDA 3-pi GAD of each saved segment to its class feature prototype."""
    from aureas.lamda import gad_3pi, mads_binomial
    from aureas.normalization import MinMaxScaler

    d = store.load(name)
    feats = store.features(name)
    info = store.info(name)
    columns = [column for column in feats.columns if column.startswith("feat_")]
    prototype = info.get("prototype")
    if not columns or prototype is None or len(prototype) != len(columns):
        return {}
    runs = store._run_scaling(name, info, d["SourceRun"].astype(str).unique())
    scalers = [MinMaxScaler(np.asarray(run["xmin"], float), np.asarray(run["xmax"], float))
               for run in runs.values() if len(run.get("xmin", [])) == len(columns)]
    if not scalers:
        return {}
    scaler = MinMaxScaler.union(scalers)
    center = scaler.transform(np.asarray(prototype, float))[None, :]
    values = feats[columns].to_numpy(dtype=float)
    valid = np.isfinite(values).all(axis=1)
    scaled = scaler.transform(values[valid])
    gads = np.asarray([gad_3pi(mads_binomial(x, center))[0] for x in scaled])
    return dict(zip(feats.loc[valid, "Key"].astype(str), gads))


@st.cache_data(max_entries=8, show_spinner=False)
def _cached_build_library(folder: str, rev: int):
    return store.build_library()


@st.cache_data(max_entries=8, show_spinner=False)
def _cached_training_table(folder: str, rev: int) -> pd.DataFrame:
    return store.training_table()


@st.cache_data(max_entries=2, show_spinner=False)
def _cached_export_csv(run_path: str) -> bytes:
    return res.table().to_csv(index=False).encode()


@st.cache_data(max_entries=2, show_spinner=False)
def _cached_clusters_csv(run_path: str) -> bytes:
    return res.clusters.drop(columns=["stability", "cohesion"], errors="ignore").to_csv(index=False).encode()


@st.cache_data(max_entries=2, show_spinner=False)
def _cached_demo_folder_zip(folder: str, rev: int, run_path: str, all_segment_audio: bool) -> bytes:
    """Package the current run and saved classes as a shareable demo ZIP."""
    import json
    import zipfile
    import soundfile as sf

    output = io.BytesIO()
    errors = []
    used_names = set()
    channel = res.config.get("channel", 1)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        archive.writestr("segments.csv", _cached_export_csv(run_path))
        archive.writestr("clusters.csv", _cached_clusters_csv(run_path))
        for class_name in store.names():
            slug = safe_file_name(class_name)
            candidate, suffix = slug, 2
            while candidate.casefold() in used_names:
                candidate = f"{slug}_{suffix}"
                suffix += 1
            used_names.add(candidate.casefold())
            class_root = f"saved_classes/{candidate}"
            table = store.load(class_name)
            info = store.info(class_name)
            archive.writestr(
                f"{class_root}/segments.csv",
                table.to_csv(index=False).encode("utf-8-sig"),
            )
            favorite, is_favorite = saved_preview_row(table, info)
            summary = {
                "name": class_name,
                "category": info.get("category", ""),
                "notes": info.get("notes", ""),
                "segment_count": int(len(table)),
                "recording_count": int(table["Path"].nunique()) if len(table) and "Path" in table else 0,
                "source_runs": sorted(table["SourceRun"].dropna().astype(str).unique().tolist())
                if len(table) and "SourceRun" in table else [],
                "favorite_key": info.get("favorite"),
                "exemplar_is_favorite": bool(is_favorite),
            }
            archive.writestr(
                f"{class_root}/summary.json",
                json.dumps(summary, ensure_ascii=False, indent=2).encode("utf-8"),
            )
            if favorite is None:
                continue
            exemplar_label = "favorite" if is_favorite else "exemplar"
            try:
                image = context(favorite, ctx=1.0)
                archive.writestr(f"{class_root}/{exemplar_label}_spectrogram.png", image)
            except Exception as ex:  # noqa: BLE001
                errors.append(f"{class_name}: spectrogram: {ex}")
            try:
                audio, sample_rate = clip(
                    favorite.Path, favorite.Start, favorite.End, 1.0, channel
                )
                wav = io.BytesIO()
                sf.write(wav, audio, sample_rate, format="WAV")
                archive.writestr(f"{class_root}/{exemplar_label}_audio_1s_padding.wav", wav.getvalue())
            except Exception as ex:  # noqa: BLE001
                errors.append(f"{class_name}: exemplar audio: {ex}")

            if all_segment_audio:
                clips_root = f"{class_root}/segments_audio_1s_padding"
                for index, row in enumerate(table.itertuples(index=False), start=1):
                    stem = Path(str(row.File)).stem or "segment"
                    audio_name = f"{index:05d}_{safe_file_name(stem)}_{row.Start:.3f}-{row.End:.3f}.wav"
                    try:
                        audio, sample_rate = clip(row.Path, row.Start, row.End, 1.0, channel)
                        wav = io.BytesIO()
                        sf.write(wav, audio, sample_rate, format="WAV")
                        archive.writestr(f"{clips_root}/{audio_name}", wav.getvalue())
                    except Exception as ex:  # noqa: BLE001
                        errors.append(f"{class_name}/{audio_name}: {ex}")
        if errors:
            archive.writestr("asset_errors.txt", "\n".join(errors).encode("utf-8"))
    return output.getvalue()


def _activity_hour_series(d: pd.DataFrame) -> pd.Series:
    """Use segment timestamps when available, falling back to filename hour."""
    dt = (pd.to_datetime(d["Datetime"], errors="coerce") if "Datetime" in d
          else pd.Series(pd.NaT, index=d.index))
    start = (pd.to_numeric(d["Start"], errors="coerce").fillna(0) if "Start" in d
             else pd.Series(0.0, index=d.index))
    when = dt + pd.to_timedelta(start, unit="s")
    fallback = (pd.to_numeric(d["Hour"], errors="coerce") if "Hour" in d
                else pd.Series(np.nan, index=d.index))
    hour = pd.to_numeric(when.dt.hour.where(when.notna(), fallback), errors="coerce")
    return hour.where(hour.between(0, 23))


def hourly_and_daily(d: pd.DataFrame):
    """Detections per hour of day and per date (from Datetime, else Hour)."""
    dt = (pd.to_datetime(d["Datetime"], errors="coerce") if "Datetime" in d
          else pd.Series(pd.NaT, index=d.index))
    start = (pd.to_numeric(d["Start"], errors="coerce").fillna(0) if "Start" in d
             else pd.Series(0.0, index=d.index))
    when = dt + pd.to_timedelta(start, unit="s")
    hour = _activity_hour_series(d)
    hour = hour[hour.between(0, 23)].astype(int)
    per_hour = hour.value_counts().reindex(range(24), fill_value=0)
    per_day = when.dropna().dt.date.value_counts().sort_index()
    return per_hour, per_day


def _recording_key(d: pd.DataFrame, saved_classes: bool = False) -> pd.Series:
    """Stable recording identifier for activity counts."""
    file_name = (d["File"].astype(str) if "File" in d
                 else pd.Series(d.index.astype(str), index=d.index))
    if saved_classes and "SourceRun" in d and "Path" in d:
        return d["SourceRun"].fillna("").astype(str) + "|" + d["Path"].fillna(file_name).astype(str)
    if "Path" in d:
        return d["Path"].fillna(file_name).astype(str)
    return file_name


def _recordings_per_hour(d: pd.DataFrame, saved_classes: bool = False) -> pd.Series:
    """Count distinct recordings represented by the selected rows per hour."""
    hour = _activity_hour_series(d)
    by_recording = pd.DataFrame({"recording": _recording_key(d, saved_classes), "hour": hour}, index=d.index)
    by_recording = by_recording.dropna(subset=["hour"]).drop_duplicates(["recording", "hour"])
    by_recording = by_recording[by_recording["hour"].between(0, 23)]
    return (by_recording["hour"].astype(int).value_counts()
            .reindex(range(24), fill_value=0).sort_index())


def recordings_by_hour(d: pd.DataFrame, saved_classes: bool = False) -> pd.Series:
    """Count distinct involved recordings by their recording start hour."""
    dt = (pd.to_datetime(d["Datetime"], errors="coerce") if "Datetime" in d
          else pd.Series(pd.NaT, index=d.index))
    fallback = (pd.to_numeric(d["Hour"], errors="coerce") if "Hour" in d
                else pd.Series(np.nan, index=d.index))
    hour = pd.to_numeric(dt.dt.hour.where(dt.notna(), fallback), errors="coerce")
    by_recording = pd.DataFrame({"recording": _recording_key(d, saved_classes), "hour": hour}, index=d.index)
    by_recording = by_recording.dropna(subset=["hour"]).drop_duplicates("recording")
    by_recording = by_recording[by_recording["hour"].between(0, 23)]
    return (by_recording["hour"].astype(int).value_counts()
            .reindex(range(24), fill_value=0).sort_index())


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

# Keep the top navigation bar, selection bar, and cluster/saved-class list in view while scrolling.
_STICKY_CSS = """
:root {
    --sticky-tabs-top: 3.75rem;
    --sticky-bar-top: 6.75rem;
}
[data-testid="stApp"] :is(:has([class*="st-key-nav_bar"]), :has([class*="st-key-selbar_"])) {
    background-color: inherit;
}
[data-testid="stLayoutWrapper"]:has(> [class*="st-key-nav_bar"]),
[class*="st-key-nav_bar"]:not([data-testid="stLayoutWrapper"] > *) {
    position: sticky;
    top: var(--sticky-tabs-top);
    z-index: 999;
    background-color: inherit;
    padding-top: 0.25rem;
    padding-bottom: 0.45rem;
    border-bottom: 1px solid rgba(128, 128, 128, 0.25);
}
[class*="st-key-nav_tabs"] [role="radiogroup"] {
    gap: 0.35rem;
}
[class*="st-key-nav_tabs"] [role="radiogroup"] label > div:first-child {
    display: none;
}
[class*="st-key-nav_tabs"] [role="radiogroup"] label {
    padding: 0.35rem 0.75rem;
    border-radius: 0.35rem 0.35rem 0 0;
    border-bottom: 2px solid transparent;
    cursor: pointer;
    margin: 0;
}
[class*="st-key-nav_tabs"] [role="radiogroup"] label:has(input:checked) {
    border-bottom-color: var(--primary-color, #ff4b4b);
    font-weight: 600;
}
[data-testid="stLayoutWrapper"]:has(> [class*="st-key-selbar_"]),
[class*="st-key-selbar_"]:not([data-testid="stLayoutWrapper"] > *) {
    position: sticky;
    top: var(--sticky-bar-top);
    z-index: 998;
    background-color: inherit;
    padding-top: 0.55rem;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid rgba(128, 128, 128, 0.25);
}
[data-testid="stHorizontalBlock"]:has(> div [class*="st-key-sidebar_box_"]) > div:first-child {
    position: sticky;
    top: calc(var(--sticky-bar-top) + 0.35rem);
    align-self: flex-start;
    max-height: calc(100vh - var(--sticky-bar-top) - 0.85rem);
}
[class*="st-key-sidebar_box_"],
[class*="st-key-sidebar_box_"] > div {
    height: auto !important;
    max-height: calc(100vh - var(--sticky-bar-top) - 7.8rem) !important;
}
[data-testid="stHorizontalBlock"]:has(> div [class*="st-key-sidebar_box_sc"]) > div:first-child [data-testid="stCaptionContainer"] {
    overflow-wrap: anywhere;
    line-height: 1.3;
}
[class*="st-key-saved_class_footer"] {
    position: relative;
    z-index: 1;
    margin-top: -5rem !important;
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
[class*="st-key-segment_actions_"] [data-testid="stHorizontalBlock"] {
    column-gap: 0 !important;
}
[class*="st-key-segment_actions_"] [data-testid="stHorizontalBlock"] > div:first-child {
    padding-right: 0 !important;
}
[class*="st-key-segment_actions_"] [data-testid="stHorizontalBlock"] > div:last-child {
    padding-left: 0 !important;
}
[class*="st-key-segment_actions_"] [data-testid="stHorizontalBlock"] > div:first-child button {
    border-radius: 999px 0 0 999px !important;
    border-right-width: 0 !important;
}
[class*="st-key-segment_actions_"] [data-testid="stHorizontalBlock"] > div:last-child button {
    border-radius: 0 999px 999px 0 !important;
}
"""


def _sidebar_item(png, label: str, key: str, active: bool, caption: str) -> bool:
    """Shared sidebar row (thumbnail + button + caption) for Clusters and Saved classes."""
    c1, c2 = st.columns([1, 1.6])
    if png is not None:
        c1.image(png, width="stretch")
    clicked = c2.button(label, key=key, width="stretch",
                        type="primary" if active else "secondary")
    c2.caption(caption)
    return clicked


with st.container(key="nav_bar"):
    active_tab = st.radio(
        "Section", ["Clusters", "Recordings", "Segments", "Activity", "Saved classes", "Export"],
        horizontal=True, label_visibility="collapsed", key="nav_tabs",
    )
components.html(
    """<script>
    (() => {
      try {
        const doc = window.parent.document;
        const win = window.parent;
        const keyPrefix = "aureas.dashboard.scroll.";
        const currentTab = () => {
          const nav = doc.querySelector('[class*="st-key-nav_bar"]');
          const selected = nav && nav.querySelector('[role="radio"][aria-checked="true"]');
          return selected ? selected.innerText.trim() : null;
        };
        const save = () => {
          const tab = currentTab();
          if (tab) win.sessionStorage.setItem(keyPrefix + tab, String(win.scrollY));
        };
        const saveSidebar = (element) => {
          const tab = currentTab();
          const box = element && element.closest('[class*="st-key-sidebar_box_"]');
          if (tab && box) {
            const kind = box.className.includes("sidebar_box_sc") ? "Saved classes" : "Clusters";
            win.sessionStorage.setItem(keyPrefix + "sidebar." + kind, String(box.scrollTop));
          }
        };
        if (!win.__aureasScrollMemoryInstalled) {
          win.__aureasScrollMemoryInstalled = true;
          win.addEventListener("scroll", save, {passive: true});
          doc.addEventListener("scroll", (event) => saveSidebar(event.target), true);
          doc.addEventListener("pointerdown", (event) => {
            if (event.target.closest('[class*="st-key-nav_bar"] [role="radio"]')) {
              save();
              doc.querySelectorAll('[class*="st-key-sidebar_box_"]').forEach(saveSidebar);
            }
          }, true);
        }
        const tab = currentTab();
        const saved = tab && Number(win.sessionStorage.getItem(keyPrefix + tab));
        if (Number.isFinite(saved)) {
          setTimeout(() => win.scrollTo({top: saved, behavior: "auto"}), 120);
        }
        if (tab === "Clusters" || tab === "Saved classes") {
          const scrollKey = keyPrefix + "sidebar." + tab;
          const sidebarTop = Number(win.sessionStorage.getItem(scrollKey));
          if (Number.isFinite(sidebarTop)) setTimeout(() => {
            const selector = tab === "Clusters" ? "sidebar_box_cl" : "sidebar_box_sc";
            const box = doc.querySelector(`[class*="st-key-${selector}"]`);
            if (box) box.scrollTop = sidebarTop;
          }, 160);
        }
      } catch (_) { /* Scroll memory is best-effort across Streamlit reruns. */ }
    })();
    </script>""",
    height=1,
    scrolling=False,
)
st.markdown("<style>" + _STICKY_CSS + "</style>", unsafe_allow_html=True)

# ---------------------------------------------------------------- clusters
if active_tab == "Clusters":
    CL_SORTS = {"Size": ("n_segments", False), "Class number": ("Class", True),
                "Frequency": ("fdom_median", True)}
    left, right = st.columns([1, 3.2], gap="medium")
    with left:
        cl_sort_key, cl_sort_memory = "cl_sort_by", "_cl_sort_by_memory"
        if cl_sort_key not in st.session_state:
            st.session_state[cl_sort_key] = st.session_state.get(cl_sort_memory, "Size")
        sort = st.selectbox(
            "Sort clusters by", list(CL_SORTS), key=cl_sort_key,
            on_change=_remember_widget_value, args=(cl_sort_key, cl_sort_memory),
        )
        key = CL_SORTS[sort]
        cl = res.clusters.sort_values(key[0], ascending=key[1])
        options = cl["Class"].tolist()
        sel = st.session_state.get("cls", options[0])
        sidebar_slot = left.empty()

    @st.fragment
    def _render_cluster_panel():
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
            SORT_MEM, SORT_FDOM = "Membership", "Dominant frequency"
            SORT_SEL, SORT_SAVED = "Selected/Deselected", "Saved/Unsaved"
            DIR_OPTS = {SORT_MEM: ["Descending", "Ascending"],
                        SORT_FDOM: ["Ascending", "Descending"],
                        SORT_SEL: ["Selected first", "Deselected first"],
                        SORT_SAVED: ["Saved first", "Unsaved first"]}
            page_key = f"page_{sel}"
            picked_key = f"picked_{sel}"  # selection kept across pages (checkbox state is not)
            snap_key = f"selsnap_{sel}"
            pick_key = lambda sid: f"pick_{sel}_{sid}"  # noqa: E731
            hist_key = f"pick_hist_{sel}"
            if picked_key not in st.session_state:
                st.session_state[picked_key] = set()
            pending_deselect_key = f"pending_deselect_{sel}"
            pending_deselect = st.session_state.pop(pending_deselect_key, set())
            if pending_deselect:
                selected_now = set(st.session_state.get(picked_key, set()))
                selected_now.difference_update(pending_deselect)
                st.session_state[picked_key] = selected_now
                for sid in pending_deselect:
                    st.session_state[pick_key(sid)] = False
                st.session_state[hist_key] = []
            picked_set = st.session_state[picked_key]

            def _reset_view(c):
                st.session_state[f"page_{c}"] = 1
                st.session_state.pop(f"selsnap_{c}", None)

            def _remember_cluster_control(widget_key, memory_key, c):
                _remember_widget_value(widget_key, memory_key)
                _reset_view(c)

            def _go(c, p):
                st.session_state[f"page_{c}"] = p

            def _jump(c, where):
                st.session_state[f"page_{c}"] = st.session_state[f"pagebox_{where}_{c}"]

            c1, c2, c3, c4 = st.columns([2, 2, 2, 3.2])
            order_key, order_memory = f"sortby_{sel}", f"_sortby_mem_{sel}"
            if order_key not in st.session_state:
                st.session_state[order_key] = st.session_state.get(order_memory, SORT_MEM)
            order = c1.selectbox(
                "Sort by", [SORT_MEM, SORT_FDOM, SORT_SEL, SORT_SAVED], key=order_key,
                on_change=_remember_cluster_control, args=(order_key, order_memory, sel),
            )
            direction_key = f"dir_{sel}_{order}"
            direction_memory = f"_{direction_key}"
            if direction_key not in st.session_state:
                st.session_state[direction_key] = st.session_state.get(
                    direction_memory, DIR_OPTS[order][0]
                )
            direction = c2.selectbox(
                "Direction", DIR_OPTS[order], key=direction_key,
                on_change=_remember_cluster_control,
                args=(direction_key, direction_memory, sel),
            )
            page_size_key, page_size_memory = f"pp_{sel}", f"_pp_mem_{sel}"
            if page_size_key not in st.session_state:
                st.session_state[page_size_key] = st.session_state.get(page_size_memory, 48)
            per_page = c3.select_slider(
                "Per page", [12, 24, 48, 96, 192], key=page_size_key,
                on_change=_remember_cluster_control,
                args=(page_size_key, page_size_memory, sel),
            )
            hide_key, hide_memory = f"hide_saved_{sel}", f"_hide_saved_mem_{sel}"
            if hide_key not in st.session_state:
                st.session_state[hide_key] = st.session_state.get(hide_memory, False)
            hide_saved = c4.checkbox(
                "Hide saved segments", key=hide_key,
                on_change=_remember_cluster_control, args=(hide_key, hide_memory, sel),
                help="Remove segments already included in any saved class from this member list.",
            )

            # Render the section title, summary, and member controls before making
            # any sidebar thumbnails on a cold cache.
            with sidebar_slot.container(height=580, key="sidebar_box_cl"):
                for cluster in cl.itertuples():
                    representative = (seg.loc[cluster.representative]
                                      if pd.notna(cluster.representative) else None)
                    png = thumb(representative, 1.4, 0.9) if representative is not None else None
                    if _sidebar_item(png, label_of(cluster.Class), f"cl_{cluster.Class}",
                                     cluster.Class == sel,
                                     f"{cluster.n_segments} segments  \n{fmt_hz(cluster.fdom_median)} dominant"):
                        st.session_state["cls"] = cluster.Class
                        st.session_state.pop("member", None)
                        st.rerun()

            ascending = direction in ("Ascending", "Unsaved first")
            saved_keys = _saved_keys_map(str(store.folder), _store_rev())
            if order in (SORT_MEM, SORT_FDOM):
                mem_all = _sorted_members(str(res.path), sel, order, ascending)
            elif order == SORT_SAVED:
                mem_all = _sorted_members(str(res.path), sel, SORT_MEM, False).copy()
                is_saved = segment_key(mem_all).astype(str).isin(saved_keys)
                mem_all = (mem_all.assign(_saved=is_saved.to_numpy())
                                   .sort_values("_saved", ascending=ascending, kind="mergesort")
                                   .drop(columns="_saved"))
            else:
                # The order is held while you tick, so tiles do not jump around under the cursor;
                # "Re-sort" applies the current selection.
                snap = st.session_state.get(snap_key)
                if snap is None:
                    snap = frozenset(picked_set)
                    st.session_state[snap_key] = snap
                mem_all = _sorted_members(str(res.path), sel, SORT_MEM, False)
                flag = mem_all["SegmentID"].isin(list(snap))
                mem_all = (mem_all.assign(_sel=flag.to_numpy())
                                  .sort_values("_sel", ascending=(direction == "Deselected first"), kind="mergesort")
                                  .drop(columns="_sel"))
                r1, r2 = st.columns([1.3, 4.7], vertical_alignment="center")
                r1.button("↻ Re-sort", on_click=_reset_view, args=(sel,), key=f"resort_{sel}", width="stretch",
                          help="Move the segments you have ticked (or unticked) since the last sort.")
                r2.caption("Order is held while you tick so the tiles stay put; click Re-sort to apply "
                           "your latest selection.")

            if hide_saved and len(mem_all):
                unsaved_mask = ~segment_key(mem_all).astype(str).isin(saved_keys)
                mem_all = mem_all.loc[unsaved_mask]

            n_total = len(mem_all)
            n_pages = max(1, -(-n_total // per_page))
            page = min(max(int(st.session_state.get(page_key, 1)), 1), n_pages)
            st.session_state[page_key] = page
            for _w in ("top", "bottom"):  # the two Page boxes always show the current page
                st.session_state[f"pagebox_{_w}_{sel}"] = page
            p_start = (page - 1) * per_page
            p_end = min(p_start + per_page, n_total)
            mem = mem_all.iloc[p_start:p_end]
            shown = [int(i) for i in mem["SegmentID"]]

            def _pager(where):
                span = f"{p_start + 1}–{p_end} of {n_total}" if n_total else "no members"
                info = f"{span} · {len(picked_set)} selected"
                if n_pages == 1:
                    st.caption(info)
                    return
                g = st.columns([1, 1, 1.3, 1, 1, 3.4], vertical_alignment="bottom")
                g[0].button("« First", on_click=_go, args=(sel, 1), disabled=page <= 1,
                            key=f"pg_first_{where}_{sel}", width="stretch")
                g[1].button("‹ Prev", on_click=_go, args=(sel, page - 1), disabled=page <= 1,
                            key=f"pg_prev_{where}_{sel}", width="stretch")
                g[2].number_input("Page", min_value=1, max_value=n_pages, step=1,
                                  key=f"pagebox_{where}_{sel}", on_change=_jump, args=(sel, where))
                g[3].button("Next ›", on_click=_go, args=(sel, page + 1), disabled=page >= n_pages,
                            key=f"pg_next_{where}_{sel}", width="stretch")
                g[4].button("Last »", on_click=_go, args=(sel, n_pages), disabled=page >= n_pages,
                            key=f"pg_last_{where}_{sel}", width="stretch")
                g[5].caption(f"of {n_pages} pages · {info}")

            _pager("top")

            def _pick(ids, value):
                cur = set(st.session_state.get(picked_key, set()))
                for sid in ids:
                    st.session_state[pick_key(sid)] = value
                    if value:
                        cur.add(sid)
                    else:
                        cur.discard(sid)
                st.session_state[picked_key] = cur
                st.session_state[hist_key] = []

            def _clear_all(ids):
                st.session_state[picked_key] = set()
                for sid in ids:
                    st.session_state[pick_key(sid)] = False
                st.session_state[hist_key] = []

            def _on_pick_change(sid):
                cur = set(st.session_state.get(picked_key, set()))
                if st.session_state.get(pick_key(sid)):
                    cur.add(sid)
                else:
                    cur.discard(sid)
                st.session_state[picked_key] = cur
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

            st.caption("Tick the segments that belong to the sound (or tick two and click Select range), "
                       "then add them to a saved class below. Ticks are kept when you change page.")
            with st.container(key=f"selbar_{sel}"):  # sticky, see the CSS above the tabs
                p1, p2, p3, p4 = st.columns([1.4, 1.4, 1.3, 2.4], vertical_alignment="center")
                p1.button(f"Select all on page ({len(shown)})", on_click=_pick, args=(shown, True),
                          key=f"pickall_{sel}", width="stretch")
                p2.button(f"Clear selection ({len(picked_set)})", on_click=_clear_all, args=(shown,),
                          disabled=not picked_set, key=f"pickclr_{sel}", width="stretch",
                          help="Clears the ticks on every page of this cluster.")
                p3.button(range_label, on_click=_pick, args=(range_ids, range_val),
                          disabled=not can_range, key=f"pickrng_{sel}", width="stretch",
                          help="Tick (or untick) two segments on this page, then click here to apply to everything between them.")
                p4.caption(f"{len(picked_set)} selected · page {page} of {n_pages}")
            mem_keys = segment_key(mem).tolist() if len(mem) else []

            def _select_member(sid, current_page):
                st.session_state[page_key] = current_page
                st.session_state[f"pagebox_top_{sel}"] = current_page
                st.session_state[f"pagebox_bottom_{sel}"] = current_page
                st.session_state["member"] = sid
                st.session_state.pop("quick_play", None)

            def _quick_play(sid, current_page):
                # Keep pagination pinned when the play button triggers a
                # fragment rerun, including for the first row after paging.
                st.session_state[page_key] = current_page
                st.session_state[f"pagebox_top_{sel}"] = current_page
                st.session_state[f"pagebox_bottom_{sel}"] = current_page
                st.session_state["quick_play"] = sid
                st.session_state["quick_play_auto"] = True

            active_member = st.session_state.get("member")
            quick_play_id = st.session_state.get("quick_play")
            quick_play_auto = st.session_state.pop("quick_play_auto", False)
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
                        if pick_key(sid) not in st.session_state:
                            st.session_state[pick_key(sid)] = sid in picked_set
                        st.checkbox(cb_label, key=pick_key(sid),
                                    on_change=_on_pick_change, args=(sid,),
                                    label_visibility="visible" if in_saved else "collapsed")
                        st.image(thumb(r), width="stretch")
                        star = "\u2605 " if r.IsRepresentative else ""
                        with st.container(key=f"segment_actions_{sel}_{sid}"):
                            actions = st.columns([2.2, 1], gap="small")
                            actions[0].button(
                                f"{star}\u2922 {r.MembershipAssigned:.2f}", key=f"m_{sel}_{sid}",
                                on_click=_select_member, args=(sid, page),
                                type="primary" if sid == active_member else "secondary",
                                width="stretch",
                            )
                            actions[1].button(
                                "\u25b6", key=f"qp_{sel}_{sid}",
                                on_click=_quick_play, args=(sid, page),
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


            _pager("bottom")
            picked = [int(i) for i in mem_all["SegmentID"] if int(i) in picked_set]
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
                prev_row, is_fav = saved_preview_row(store.load(target), info)
                if prev_row is not None:
                    with st.container(border=True):
                        p_img, p_meta = st.columns([1.4, 3])
                        p_png = safe_png(thumb, prev_row, 2.2, 1.3)
                        if p_png is not None:
                            p_img.image(p_png, width="stretch")
                        p_meta.markdown(f"**{'★ Favorite' if is_fav else 'Preview'} of '{target}'**")
                        p_meta.caption(f"{prev_row.File} · {prev_row.Start:.2f}–{prev_row.End:.2f} s · "
                                       f"Fdom {prev_row.Fdom:,.0f} Hz")
                        try:
                            px, pfs = clip(prev_row.Path, prev_row.Start, prev_row.End, 0.5,
                                           res.config.get("channel", 1))
                            p_meta.audio(px, sample_rate=pfs)
                        except Exception:  # noqa: BLE001
                            p_meta.caption("🔇 Audio not found on this computer.")
            def _do_add(ids_to_add):
                try:
                    added, dup = store.add(sc_name, res, ids_to_add, source_class=sel, category=sc_cat)
                    if st.session_state.get(f"hide_saved_{sel}", False):
                        st.session_state[pending_deselect_key] = set(ids_to_add)
                    msg = f"Added {added} segment(s) to '{sc_name.strip()}'"
                    if dup:
                        msg += f" ({dup} were already there)"
                    _, probs = store.build_library([sc_name.strip()])
                    _bump_store()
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
                    sel_rows = mem_all[mem_all["SegmentID"].isin(picked)]
                    key_by_sid = dict(zip([int(x) for x in sel_rows["SegmentID"]],
                                          segment_key(sel_rows).tolist()))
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


    _render_cluster_panel()

# -------------------------------------------------------------- recordings
elif active_tab == "Recordings":
    recording_source = st.radio("Data from", ["Clusters", "Saved Classes"], horizontal=True,
                               key="recordings_source")
    recording_class_col = "Class" if recording_source == "Clusters" else "SavedClass"
    recording_data = (seg if recording_source == "Clusters" else
                      _cached_saved_segments(str(store.folder), _store_rev()))
    saved_names = store.names()
    required_recording_columns = {
        "Path", "File", "SegmentID", "Start", "End", "FminVoc", "FmaxVoc",
        "MembershipAssigned", recording_class_col,
    }
    missing_recording_columns = (sorted(required_recording_columns - set(recording_data.columns))
                                 if not recording_data.empty else [])
    if missing_recording_columns:
        st.warning("Cannot draw the recording view because required columns are missing: "
                   + ", ".join(missing_recording_columns) + ".")
    if recording_data.empty or missing_recording_columns:
        if recording_data.empty and not missing_recording_columns:
            st.info("There are no saved class segments to display yet."
                    if recording_source == "Saved Classes" else "There are no segments in this run.")
    else:
        def _recording_label(value):
            return label_of(value) if recording_source == "Clusters" else str(value)

        def _recording_colour(value):
            if recording_source == "Clusters":
                return class_colour(value)
            return class_colour(saved_names.index(str(value)) + 2)
        rec = (recording_data.groupby("Path", sort=False)
                  .agg(File=("File", "first"), n=("SegmentID", "size"))
                  .reset_index())
        rec["Folder"] = rec["Path"].map(lambda p: Path(p).parent.name)
        many_folders = rec["Folder"].nunique() > 1
        paths = rec["Path"].tolist()
        info = rec.set_index("Path")

        def _fmt(p):
            r = info.loc[p]
            return f"{r.Folder}/{r.File}  ({r.n} segments)" if many_folders else f"{r.File}  ({r.n} segments)"

        rec_path_key = f"rec_path_{recording_source}"
        if st.session_state.get(rec_path_key) not in paths:
            st.session_state[rec_path_key] = paths[0]

        def _step(d):
            i = paths.index(st.session_state[rec_path_key])
            st.session_state[rec_path_key] = paths[(i + d) % len(paths)]

        c0, c1, c2 = st.columns([0.6, 6, 0.6], vertical_alignment="bottom")
        c0.button("◀", on_click=_step, args=(-1,), width="stretch", help="Previous recording")
        c1.selectbox("Recording", paths, format_func=_fmt, key=rec_path_key)
        c2.button("▶", on_click=_step, args=(1,), width="stretch", help="Next recording")
        path = st.session_state[rec_path_key]
        rs = recording_data[recording_data["Path"] == path].sort_values("Start").reset_index(drop=True)

        try:
            dur = audio_duration(path)
        except Exception as e:  # noqa: BLE001
            st.error(f"Cannot open the audio: {e}")
            dur = None
        if dur:
            fs_rec = int(rs["SampleRate"].iloc[0]) if "SampleRate" in rs and len(rs) else 44100
            o1, o2 = st.columns(2)
            win = o1.slider("Time window (s)", 0.0, round(dur, 2),
                            (0.0, round(min(dur, 60.0), 2)), step=0.5,
                            key=f"win_{recording_source}_{path}")
            fr = o2.slider("Frequency (kHz)", 0.0, fs_rec / 2000, (0.0, fs_rec / 2000), step=0.5,
                           key=f"fr_{recording_source}_{path}")
            present = sorted(rs[recording_class_col].dropna().unique(),
                             key=(_recording_label if recording_source == "Saved Classes" else None))
            o3, o4, o5 = st.columns([5, 1.3, 1.3], vertical_alignment="bottom")
            default_classes = ([c for c in present if c != 1]
                               if recording_source == "Clusters" else present)
            show_cls = o3.multiselect(
                "Clusters" if recording_source == "Clusters" else "Saved classes",
                present, default=default_classes, format_func=_recording_label,
                key=f"rc_{recording_source}_{path}",
                help="NIC (grey, dashed) is hidden by default" if recording_source == "Clusters" else None,
            )
            show_text = o4.checkbox("Class names", value=True, key=f"rec_text_{recording_source}")
            min_m = o5.number_input("Min. membership", 0.0, 1.0, 0.0, 0.05,
                                    key=f"rec_minm_{recording_source}")

            vis = rs[rs[recording_class_col].isin(show_cls) & (rs["MembershipAssigned"] >= min_m)
                     & (rs["End"] >= win[0]) & (rs["Start"] <= win[1])].reset_index(drop=True)
            boxes = tuple((float(r.Start), float(r.End), float(r.FminVoc), float(r.FmaxVoc),
                           _recording_colour(getattr(r, recording_class_col)),
                           _recording_label(getattr(r, recording_class_col)),
                           bool(recording_source == "Clusters" and r.Class == 1))
                          for r in vis.itertuples())
            with st.spinner("Drawing spectrogram…"):
                png = recording_png(path, float(win[0]), float(win[1]), fr[0] * 1000, fr[1] * 1000,
                                    boxes, show_text, res.config.get("channel", 1), _spec_mode())
            st.image(png, width="stretch")

            # legend: colour, class, segments in this window
            counts = vis[recording_class_col].value_counts()
            if len(counts):
                items = "".join(
                    f"<span style='display:inline-block;margin:2px 14px 2px 0;white-space:nowrap'>"
                    f"<span style='display:inline-block;width:12px;height:12px;background:{_recording_colour(c)};"
                    f"border-radius:2px;margin-right:5px;vertical-align:-1px'></span>"
                    f"{_recording_label(c)} · {counts[c]}</span>"
                    for c in sorted(counts.index, key=lambda c: -counts[c]))
                st.markdown(f"<div style='font-size:0.85rem'>{items}</div>", unsafe_allow_html=True)
            else:
                st.caption("No segments of the selected classes in this window.")

            x, fs = clip(path, float(win[0]), float(win[1]), 0.0, res.config.get("channel", 1))
            st.audio(x, sample_rate=fs)

            st.markdown(f"##### Segments in this window ({len(vis)})")
            cols = ["SegmentID", "Start", "End", "Fdom", "FminVoc", "FmaxVoc", "Class", "MembershipAssigned"]
            if recording_source == "Saved Classes":
                cols += ["SavedClass", "SourceRun"]
            tv = vis[cols].copy()
            tv["Name"] = vis[recording_class_col].map(_recording_label).to_numpy()
            ev = st.dataframe(tv, hide_index=True, width="stretch", height=260,
                              on_select="rerun", selection_mode="multi-row",
                              key=f"rectable_{recording_source}_{path}")
            selected_table_rows = tv.iloc[ev.selection.rows] if ev.selection.rows else tv.iloc[0:0]
            selected_ids = selected_table_rows["SegmentID"].astype(int).tolist()
            table_action = ("save them to a class or show a segment's spectrogram"
                            if recording_source == "Clusters" else "show a segment's spectrogram")
            st.caption(f"{len(selected_ids)} segment(s) selected. Select table rows, then {table_action}.")

            if selected_ids:
                detail_cols = st.columns([2, 1, 2], vertical_alignment="bottom")
                selected_positions = list(ev.selection.rows)
                detail_id = detail_cols[0].selectbox(
                    "Segment for details", selected_positions, format_func=lambda pos: (
                        f"Segment {int(vis.iloc[pos].SegmentID)} · "
                        f"{vis.iloc[pos].Start:.2f}–{vis.iloc[pos].End:.2f} s"
                        + (f" · {vis.iloc[pos].SavedClass} ({vis.iloc[pos].SourceRun})"
                           if recording_source == "Saved Classes" else "")
                    ), key=f"rec_detail_pick_{recording_source}_{path}",
                )
                show_detail = detail_cols[1].button(
                    "Show spectrogram details", key=f"rec_show_detail_{recording_source}_{path}", width="stretch"
                )
                if show_detail:
                    st.session_state[f"rec_detail_segment_{recording_source}_{path}"] = int(detail_id)
                active_detail = st.session_state.get(f"rec_detail_segment_{recording_source}_{path}")
                if active_detail in selected_positions:
                    segment_detail(vis.iloc[int(active_detail)], f"rec_{recording_source}_{active_detail}")

            if recording_source == "Clusters":
                new_saved_class = "➕ New saved class"
                save_cols = st.columns([2, 2, 1.5, 1.5], vertical_alignment="bottom")
                destination = save_cols[0].selectbox(
                    "Save to class", [new_saved_class] + saved_names,
                    key=f"rec_save_target_{path}",
                )
                if destination == new_saved_class:
                    class_name = save_cols[1].text_input(
                        "New class name", placeholder="e.g. Leucostethus jota call",
                        key=f"rec_save_name_{path}",
                    )
                    category = save_cols[2].selectbox("Category", CATEGORIES, key=f"rec_save_cat_{path}")
                else:
                    class_name, category = destination, None
                    save_cols[1].caption(f"Add to '{destination}'")
                    save_cols[2].caption(store.info(destination).get("category") or "No category")
                save_clicked = save_cols[3].button(
                    f"Save {len(selected_ids)} segment(s)", type="primary",
                    disabled=not selected_ids, key=f"rec_save_{path}", width="stretch",
                )
                if save_clicked:
                    if not class_name.strip():
                        st.warning("Give the saved class a name first.")
                    elif destination == new_saved_class and class_name.strip() in saved_names:
                        st.warning(f"'{class_name.strip()}' already exists; choose it in the list to add to it.")
                    else:
                        try:
                            added, duplicate = store.add(class_name, res, selected_ids, category=category)
                            _bump_store()
                            msg = f"Saved {added} segment(s) to '{class_name.strip()}'"
                            if duplicate:
                                msg += f" ({duplicate} already in that class)"
                            st.success(msg + ".")
                        except Exception as ex:  # noqa: BLE001
                            st.error(str(ex))

# ---------------------------------------------------------------- segments
elif active_tab == "Segments":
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
elif active_tab == "Activity":
    activity_source = st.radio("Data from", ["Clusters", "Saved Classes"], horizontal=True,
                               key="activity_source")
    if activity_source == "Clusters":
        activity_data = seg
        activity_class_col = "Class"
        activity_names = sorted(activity_data[activity_class_col].unique())
        activity_default = res.clusters.sort_values("n_segments", ascending=False)["Class"].tolist()
        activity_default = [c for c in activity_default if c != 1][:6]
        activity_label = label_of
    else:
        activity_data = _cached_saved_segments(str(store.folder), _store_rev())
        activity_class_col = "SavedClass"
        if activity_data.empty:
            activity_names = []
            activity_default = []
        else:
            activity_names = sorted(activity_data[activity_class_col].dropna().unique(), key=str.casefold)
            activity_default = (activity_data[activity_class_col].value_counts().head(6).index.tolist())
        activity_label = str

    has_time_fields = "Datetime" in activity_data or "Hour" in activity_data
    if activity_data.empty:
        st.info("There are no saved class segments to display yet."
                if activity_source == "Saved Classes" else "There are no segments in this run.")
    elif not has_time_fields or not _activity_hour_series(activity_data).notna().any():
        st.info("Recording times could not be read from the available Datetime or Hour columns, "
                "so there is no activity pattern.")
    else:
        pick = st.multiselect("Clusters" if activity_source == "Clusters" else "Saved classes",
                              activity_names, default=activity_default,
                              format_func=activity_label, key="act")
        per = st.radio("Count", ["Detections", "Detections per recording"], horizontal=True)
        d = activity_data[activity_data[activity_class_col].isin(pick)].copy()
        d["_ActivityHour"] = _activity_hour_series(d)
        tab = (d.dropna(subset=["_ActivityHour"])
               .groupby(["_ActivityHour", activity_class_col]).size().unstack(fill_value=0)
               .reindex(range(24), fill_value=0))
        if per.endswith("recording"):
            nrec = _recordings_per_hour(d.dropna(subset=["_ActivityHour"]),
                                         saved_classes=activity_source == "Saved Classes")
            nrec = nrec.reindex(range(24)).replace(0, np.nan)
            tab = tab.div(nrec, axis=0).fillna(0)
        tab.columns = [activity_label(c) for c in tab.columns]
        st.bar_chart(tab, x_label="Hour of day", y_label=per)
        recording_hours = recordings_by_hour(d, saved_classes=activity_source == "Saved Classes")
        st.markdown("##### Recording times by hour of day")
        st.bar_chart(recording_hours.rename("Recordings"),
                     x_label="Recording start hour", y_label="Recordings")
        if activity_source == "Clusters":
            d["_activity_run"] = res.path.name if res.path else "Current run"
            cluster_categories = (
                res.labels.set_index("Class")["Category"].to_dict()
                if "Category" in res.labels else {}
            )
            d["_activity_category"] = d["Class"].map(cluster_categories)
        else:
            d["_activity_run"] = d["SourceRun"].fillna("").replace("", "Unknown run")
            saved_categories = store.summary().set_index("Name")["Category"].to_dict()
            d["_activity_category"] = d["SavedClass"].map(saved_categories)
        d["_activity_category"] = (d["_activity_category"].fillna("").astype(str).str.strip()
                                   .replace("", "Uncategorized"))
        source_groups = d[["_activity_run", "_activity_category"]].drop_duplicates()
        if len(source_groups):
            pv_raw = d.assign(Name=d[activity_class_col].map(activity_label)).pivot_table(
                index=["_activity_run", "_activity_category"], columns="Name",
                values="SegmentID", aggfunc="count", fill_value=0)
            if len(source_groups) > 1:
                st.markdown("##### By source run and category")
                pv_display = pv_raw.copy()
                pv_display.index = pd.MultiIndex.from_arrays(
                    [
                        [str(run).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
                         for run in pv_raw.index.get_level_values("_activity_run")],
                        pv_raw.index.get_level_values("_activity_category"),
                    ],
                    names=["Source run", "Category"],
                )
                st.dataframe(pv_display, width="stretch")

            st.markdown("##### Polar detections by class and category")
            category_names = sorted(d["_activity_category"].dropna().astype(str).unique())
            category_cmap = plt.get_cmap("tab20")
            category_colors = {
                category: category_cmap(i % category_cmap.N)
                for i, category in enumerate(category_names)
            }
            for source_run in pv_raw.index.get_level_values("_activity_run").unique():
                run_data = pv_raw.xs(source_run, level="_activity_run")
                categories = [category for category in run_data.index.tolist()]
                category_rows = []
                for category in categories:
                    counts = run_data.loc[category].sort_values(ascending=False)
                    counts = counts[counts > 0]
                    if not counts.empty:
                        category_rows.append((str(category), counts))
                if not category_rows:
                    continue

                theme_base = st.get_option("theme.base")
                theme = getattr(st.context, "theme", {}) or {}
                if not hasattr(theme, "get"):
                    theme = {}
                theme_base = theme.get("base", theme_base)
                background_color = (theme.get("backgroundColor")
                                    or theme.get("background_color")
                                    or st.get_option("theme.backgroundColor"))
                if background_color:
                    br, bg, bb = matplotlib.colors.to_rgb(background_color)
                    dark_mode = 0.2126 * br + 0.7152 * bg + 0.0722 * bb < 0.5
                else:
                    # Only an explicit dark setting should select white text.
                    # Treat auto/unset as light when no resolved theme colors
                    # are available, so labels remain visible in light mode.
                    dark_mode = str(theme_base).lower() == "dark"
                # A saturated teal remains legible against both Streamlit's
                # white and very dark blue backgrounds, even when the active
                # browser theme is not exposed to the Python runtime.
                text_color = "#007C91"
                # Longer category names get a wider separator, preventing their
                # labels from colliding where adjacent groups meet.
                display_categories = {
                    category: category.replace("Unknown biophony", "Unknown\nbiophony")
                    for category, _ in category_rows
                }
                group_gaps = [min(0.8, max(0.3, len(category) * 0.025))
                              for category, _ in category_rows]
                gap_total = sum(group_gaps)
                if gap_total > 2 * np.pi * 0.3:
                    group_gaps = [gap * (2 * np.pi * 0.3 / gap_total)
                                  for gap in group_gaps]
                short_run = str(source_run).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
                short_run = short_run.rsplit("_", 1)[-1]
                combined = []
                for (category, counts), group_gap in zip(category_rows, group_gaps):
                    for label, value in counts.items():
                        if value > 0:
                            combined.append((category, str(label), float(value)))
                combined_count = len(combined)
                if combined_count:
                    combined_slot = (2 * np.pi - sum(group_gaps)) / combined_count
                    combined_fig, combined_ax = plt.subplots(
                        figsize=(11, 11), subplot_kw={"projection": "polar"}
                    )
                    combined_fig.patch.set_alpha(0)
                    combined_ax.set_facecolor("none")
                    combined_ax.set_theta_offset(np.pi / 2)
                    combined_ax.set_theta_direction(-1)
                    combined_ax.set_yscale("log")

                    cursor = 0.0
                    bar_angles = []
                    bar_values = []
                    bar_colors = []
                    bar_labels = []
                    for (category, counts), group_gap in zip(category_rows, group_gaps):
                        for label, value in counts.items():
                            if value > 0:
                                bar_angles.append(cursor + combined_slot / 2)
                                bar_values.append(float(value))
                                bar_colors.append(category_colors.get(category, category_cmap(0)))
                                bar_labels.append(str(label))
                                cursor += combined_slot
                        cursor += group_gap

                    combined_ax.bar(
                        bar_angles, bar_values, width=combined_slot * 0.88, bottom=1,
                        color=bar_colors, edgecolor=("#302a24" if dark_mode else "white"),
                        linewidth=0.8, alpha=0.96,
                    )
                    max_count = max(bar_values)
                    label_pad = max(3.0, max_count * 0.4)
                    label_radius = 1 + max_count + label_pad
                    combined_ax.set_xticks(bar_angles)
                    combined_ax.set_xticklabels([])
                    combined_ax.xaxis.grid(False)
                    combined_ax.tick_params(axis="x", length=0)
                    combined_ax.set_axisbelow(True)
                    for angle in bar_angles:
                        combined_ax.plot(
                            [angle, angle], [1, 1 + max_count],
                            color=text_color, alpha=0.16, linewidth=0.6, zorder=0,
                        )
                    combined_ax.set_rlabel_position(-15)
                    for angle, value, label in zip(bar_angles, bar_values, bar_labels):
                        shown_angle = (90 - np.degrees(angle)) % 360
                        rotation = shown_angle
                        align = "left"
                        if 90 < shown_angle < 270:
                            rotation = shown_angle + 180
                            align = "right"
                        combined_ax.text(
                            angle, label_radius, label,
                            ha=align, va="center", rotation=rotation,
                            rotation_mode="anchor", fontsize=7, color=text_color,
                            clip_on=False,
                        )

                    radial_ticks = [0]
                    magnitude = 1
                    while magnitude <= max_count:
                        radial_ticks.extend(
                            tick for tick in (magnitude, 2 * magnitude, 5 * magnitude)
                            if tick <= max_count
                        )
                        magnitude *= 10
                    if radial_ticks[-1] != max_count:
                        radial_ticks.append(int(max_count))
                    radial_ticks = sorted(set(radial_ticks))
                    combined_ax.set_yticks([1 + tick for tick in radial_ticks])
                    combined_ax.set_yticklabels([str(tick) for tick in radial_ticks],
                                                color=text_color, fontsize=7)
                    combined_ax.tick_params(axis="y", colors=text_color)
                    combined_ax.set_ylim(1, label_radius + max(1.0, max_count * 0.12))
                    combined_ax.yaxis.grid(True, color=text_color, alpha=0.2)
                    combined_ax.spines["polar"].set_visible(False)
                    combined_fig.suptitle(short_run, y=0.98, color=text_color,
                                          fontweight="bold")
                    legend_handles = [
                        matplotlib.patches.Patch(
                            facecolor=category_colors[category],
                            label=display_categories[category].replace("\n", " "),
                        )
                        for category, _ in category_rows
                    ]
                    combined_fig.legend(
                        handles=legend_handles, loc="upper center",
                        bbox_to_anchor=(0.5, 0.94), ncol=min(4, len(legend_handles)),
                        frameon=False, labelcolor=text_color, fontsize=8,
                    )
                    combined_fig.tight_layout(rect=(0.02, 0.02, 0.98, 0.86))
                    combined_buffer = io.BytesIO()
                    combined_fig.savefig(combined_buffer, format="png", transparent=True,
                                         bbox_inches="tight", dpi=200)
                    combined_buffer.seek(0)
                    st.image(combined_buffer.getvalue(), width="stretch")
                    plt.close(combined_fig)

# ----------------------------------------------------------- saved classes
elif active_tab == "Saved classes":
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
            # The summary is cheap; representative rows and their spectrograms
            # are loaded after the main panel has rendered its first controls.
            summ = store.summary().set_index("Name")
            sc_sort_key, sc_sort_memory = "sc_sort_by", "_sc_sort_by_memory"
            if sc_sort_key not in st.session_state:
                st.session_state[sc_sort_key] = st.session_state.get(sc_sort_memory, "Name")
            sc_sort = st.selectbox(
                "Sort saved classes by", ["Name", "Segments", "Category", "Dominant frequency"],
                key=sc_sort_key, on_change=_remember_widget_value,
                args=(sc_sort_key, sc_sort_memory),
            )
            if sc_sort == "Segments":
                ordered_names = summ.sort_values("Segments", ascending=False, kind="mergesort").index.tolist()
            elif sc_sort == "Category":
                ordered_names = summ.assign(_cat=summ["Category"].fillna("")).sort_values(
                    ["_cat", "Name"], kind="mergesort"
                ).index.tolist()
            elif sc_sort != "Dominant frequency":
                ordered_names = names
            else:
                ordered_names = []  # sorted after the class tables are loaded below
            sidebar_slot = left.empty()
            folder_slot = left.empty()

        @st.fragment
        def _render_saved_classes_panel():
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
                            _bump_store()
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
                            _bump_store()
                            st.session_state.pop("sc_sel", None)
                            st.rerun()

                st.caption("To add more segments, open a cluster in **Clusters** (in this run or in a run of "
                           "another dataset), tick them and choose this class.")

                # Fill the sidebar after the selected class heading, metrics, and
                # metadata controls have reached the browser.
                _, previews, dominant_frequency = _saved_sidebar_rows(str(store.folder), _store_rev())
                sidebar_order = ordered_names
                if sc_sort == "Dominant frequency":
                    sidebar_order = sorted(
                        names,
                        key=lambda class_name: (
                            pd.isna(dominant_frequency[class_name]),
                            dominant_frequency[class_name]
                            if pd.notna(dominant_frequency[class_name]) else 0,
                            class_name.casefold(),
                        ),
                    )
                with sidebar_slot.container(height=580, key="sidebar_box_sc"):
                    for n in sidebar_order:
                        summary_row = summ.loc[n]
                        representative = previews.get(n)
                        png = safe_png(thumb, representative, 1.4, 0.9) if representative is not None else None
                        cap = (f"{summary_row.Segments} segments · {summary_row.Runs} run(s)"
                               + (f"  \n{summary_row.Category}" if summary_row.Category else ""))
                        if _sidebar_item(png, n, f"scb_{n}", n == st.session_state["sc_sel"], cap):
                            st.session_state["sc_sel"] = n
                            st.session_state.pop("sc_member", None)
                            st.rerun(scope="fragment")
                with folder_slot.container(key="saved_class_footer"):
                    if st.button(
                        "Recalculate all prototypes", key="sc_recalculate_prototypes",
                        help="Recompute each saved class prototype from its stored segment features and rebuild the search library.",
                        width="stretch",
                    ):
                        with st.spinner("Recalculating saved class prototypes…"):
                            updated, skipped, problems = store.recalculate_prototypes()
                        _bump_store()
                        st.success(f"Recalculated {len(updated)} saved class prototype(s).")
                        for class_name, reason in skipped.items():
                            st.warning(f"{class_name}: {reason}.")
                        for class_name, reason in problems.items():
                            st.warning(f"{class_name}: {reason}.")
                    st.caption(f"Folder: `{store.folder}`")

                saved_tabs_key = f"saved_subtab_{name}"
                saved_tabs_memory = f"_saved_subtab_memory_{name}"
                if saved_tabs_key not in st.session_state:
                    st.session_state[saved_tabs_key] = st.session_state.get(saved_tabs_memory, 0)
                t_clean, t_table, t_time, t_umap, t_search, t_exp = st.tabs(
                    ["Segments", "Table", "Temporal pattern", "Feature UMAP",
                     "Search new recordings", "Export"],
                    key=saved_tabs_key, on_change="rerun")
                for tab_index, tab_view in enumerate(
                    (t_clean, t_table, t_time, t_umap, t_search, t_exp)
                ):
                    if tab_view.open:
                        st.session_state[saved_tabs_memory] = tab_index
                        break

                if t_umap.open:
                    with t_umap:
                        st.markdown("Narrow either UMAP dimension to frame a group of points. Select framed "
                                    "segments in the table to move them into another saved class. The star "
                                    "marks this class's feature prototype.")
                        umap_unavailable = False
                        try:
                            umap_points, prototype_xy = _saved_class_umap(
                                str(store.folder), _store_rev(), name
                            )
                        except ImportError:
                            umap_points, prototype_xy = None, None
                            umap_unavailable = True
                            st.error("UMAP requires the `umap-learn` package. Install the updated Aureas dependencies.")
                        if umap_points is not None:
                            umap_data = d[["Key", "SourceClass", "SourceRun", "File", "Start", "End",
                                           "FminVoc", "FmaxVoc", "Fdom"]].copy()
                            umap_data["Key"] = umap_data["Key"].astype(str)
                            umap_data = umap_data.merge(umap_points, on="Key", how="inner")
                            gad_by_key = _saved_class_gads(str(store.folder), _store_rev(), name)
                            umap_data["GAD to prototype"] = umap_data["Key"].map(gad_by_key)
                            def _padded_umap_bounds(values):
                                low, high = float(values.min()), float(values.max())
                                span = high - low
                                pad = max(span * 0.06, abs(low) * 0.01, 0.05)
                                return low - pad, high + pad

                            x_values = umap_data["UMAP 1"].to_numpy()
                            y_values = umap_data["UMAP 2"].to_numpy()
                            if prototype_xy is not None:
                                x_values = np.append(x_values, prototype_xy[0])
                                y_values = np.append(y_values, prototype_xy[1])
                            xlo, xhi = _padded_umap_bounds(x_values)
                            ylo, yhi = _padded_umap_bounds(y_values)
                            x_controls = st.columns(2)
                            x_range = x_controls[0].slider(
                                "UMAP 1 window", min_value=xlo, max_value=xhi, value=(xlo, xhi),
                                key=f"umap_x_{name}_{_store_rev()}",
                            )
                            y_range = x_controls[1].slider(
                                "UMAP 2 window", min_value=ylo, max_value=yhi, value=(ylo, yhi),
                                key=f"umap_y_{name}_{_store_rev()}",
                            )
                            in_frame = umap_data[
                                umap_data["UMAP 1"].between(*x_range)
                                & umap_data["UMAP 2"].between(*y_range)
                            ].reset_index(drop=True)
                            prototype_in_frame = (
                                prototype_xy is not None
                                and x_range[0] <= prototype_xy[0] <= x_range[1]
                                and y_range[0] <= prototype_xy[1] <= y_range[1]
                            )
                            if prototype_xy is not None and not prototype_in_frame:
                                st.caption("The prototype is outside the current frame; widen the UMAP windows to see it.")
                            fig_umap, ax_umap = plt.subplots(figsize=(9, 7))
                            fig_umap.patch.set_alpha(0)
                            ax_umap.set_facecolor("none")
                            point_gad = pd.to_numeric(in_frame["GAD to prototype"], errors="coerce")
                            if point_gad.notna().any():
                                scatter = ax_umap.scatter(
                                    in_frame["UMAP 1"], in_frame["UMAP 2"], c=point_gad,
                                    cmap="viridis", vmin=0, vmax=1, s=42, alpha=0.86,
                                    edgecolors="none",
                                )
                                colorbar = fig_umap.colorbar(scatter, ax=ax_umap, pad=0.03)
                                colorbar.set_label("LAMDA GAD to prototype", color="#007C91")
                                colorbar.ax.tick_params(colors="#007C91")
                            else:
                                ax_umap.scatter(
                                    in_frame["UMAP 1"], in_frame["UMAP 2"], s=42,
                                    color="#007C91", alpha=0.82, edgecolors="none",
                                )
                            if prototype_xy is not None:
                                ax_umap.scatter(
                                    [prototype_xy[0]], [prototype_xy[1]], marker="*", s=300,
                                    color="#ff7f50", edgecolors="black", linewidths=0.8,
                                    label="Saved class prototype", zorder=5,
                                )
                            ax_umap.set_xlim(x_range)
                            ax_umap.set_ylim(y_range)
                            ax_umap.set_xlabel("UMAP 1", color="#007C91")
                            ax_umap.set_ylabel("UMAP 2", color="#007C91")
                            ax_umap.tick_params(colors="#007C91")
                            ax_umap.grid(color="#007C91", alpha=0.16)
                            for spine in ax_umap.spines.values():
                                spine.set_color("#007C91")
                            ax_umap.legend(frameon=False, labelcolor="#007C91")
                            fig_umap.tight_layout()
                            umap_buffer = io.BytesIO()
                            fig_umap.savefig(umap_buffer, format="png", transparent=True,
                                             bbox_inches="tight", dpi=200)
                            umap_buffer.seek(0)
                            st.image(umap_buffer.getvalue(), width="stretch")
                            plt.close(fig_umap)
                            st.markdown(f"##### Points in frame ({len(in_frame)})")
                            table_cols = ["Key", "File", "Start", "End", "FminVoc", "FmaxVoc", "Fdom",
                                          "SourceRun", "SourceClass", "GAD to prototype", "UMAP 1", "UMAP 2"]
                            selection_key = (f"sc_umap_rows_{name}_{_store_rev()}_"
                                             f"{x_range[0]:.5f}_{x_range[1]:.5f}_"
                                             f"{y_range[0]:.5f}_{y_range[1]:.5f}")
                            event = st.dataframe(
                                in_frame[table_cols].rename(
                                    columns={"FminVoc": "Fmin", "FmaxVoc": "Fmax"}
                                ), hide_index=True, width="stretch", height=300,
                                on_select="rerun", selection_mode="multi-row", key=selection_key,
                            )
                            chosen = in_frame.iloc[event.selection.rows] if event.selection.rows else in_frame.iloc[0:0]
                            st.caption(f"{len(chosen)} framed segment(s) selected.")
                            destinations = [candidate for candidate in names if candidate != name]
                            new_option = "➕ New saved class"
                            target = st.selectbox(
                                "Move selected segments to", [new_option] + destinations,
                                key=f"umap_move_target_{name}",
                            )
                            if target == new_option:
                                target_name = st.text_input(
                                    "New saved class name", key=f"umap_move_name_{name}",
                                    placeholder="e.g. Species repertoire variant",
                                )
                                target_category = st.selectbox(
                                    "Category", CATEGORIES, key=f"umap_move_category_{name}",
                                )
                            else:
                                target_name, target_category = target, None
                            if st.button(
                                f"Move {len(chosen)} selected segment(s)",
                                key=f"umap_move_{name}", type="primary", disabled=chosen.empty,
                            ):
                                if not target_name.strip():
                                    st.warning("Enter a name for the new saved class.")
                                else:
                                    try:
                                        moved, duplicate = store.move_segments(
                                            name, target_name.strip(), chosen["Key"].tolist(),
                                            category=target_category,
                                        )
                                        _bump_store()
                                        st.session_state["sc_msg"] = (
                                            f"Moved {moved} segment(s) from '{name}' to '{target_name.strip()}'"
                                            + (f" ({duplicate} already existed there)." if duplicate else ".")
                                        )
                                        st.rerun()
                                    except Exception as ex:  # noqa: BLE001
                                        st.error(str(ex))
                            if not gad_by_key:
                                st.info("Prototype GAD is unavailable because the source-run feature scaling is missing.")
                        elif not umap_unavailable:
                            st.info("At least three saved segments with complete feature vectors are needed to calculate UMAP.")

                if t_clean.open:
                    with t_clean:
                        if len(d):
                            SC_SORTS = {
                                "As added": (None, ["Ascending", "Descending"]),
                                "Membership": ("MembershipAssigned", ["Ascending", "Descending"]),
                                "Dominant frequency": ("Fdom", ["Ascending", "Descending"]),
                                "Recording and time": (["File", "Start"], ["Ascending", "Descending"]),
                            }
                            sc_page_key = f"sc_page_{name}"
                            keep_key = lambda k: f"keep_{name}_{k}"  # noqa: E731
                            sc_hist_key = f"sc_hist_{name}"
                            sc_unkept_key = f"sc_unkept_{name}"
                            if sc_unkept_key not in st.session_state:
                                st.session_state[sc_unkept_key] = set()

                            def _sc_reset_view(n):
                                st.session_state[f"sc_page_{n}"] = 1

                            def _remember_sc_control(widget_key, memory_key, n):
                                _remember_widget_value(widget_key, memory_key)
                                _sc_reset_view(n)

                            def _sc_go(n, p):
                                st.session_state[f"sc_page_{n}"] = p

                            def _sc_jump(n, where):
                                st.session_state[f"sc_page_{n}"] = st.session_state[f"sc_pagebox_{where}_{n}"]

                            c1, c2, c3, c4 = st.columns([2, 2, 2, 3.2])
                            order_key, order_memory = f"scord_{name}", f"_scord_mem_{name}"
                            if order_key not in st.session_state:
                                st.session_state[order_key] = st.session_state.get(order_memory, "As added")
                            order = c1.selectbox(
                                "Sort by", list(SC_SORTS), key=order_key,
                                on_change=_remember_sc_control,
                                args=(order_key, order_memory, name),
                            )
                            direction_key = f"scdir_{name}_{order}"
                            direction_memory = f"_{direction_key}"
                            if direction_key not in st.session_state:
                                st.session_state[direction_key] = st.session_state.get(
                                    direction_memory, SC_SORTS[order][1][0]
                                )
                            direction = c2.selectbox(
                                "Direction", SC_SORTS[order][1], key=direction_key,
                                on_change=_remember_sc_control,
                                args=(direction_key, direction_memory, name),
                            )
                            page_size_key, page_size_memory = f"scn_{name}", f"_scn_mem_{name}"
                            if page_size_key not in st.session_state:
                                st.session_state[page_size_key] = st.session_state.get(page_size_memory, 48)
                            per_page = c3.select_slider(
                                "Per page", [12, 24, 48, 96, 192], key=page_size_key,
                                on_change=_remember_sc_control,
                                args=(page_size_key, page_size_memory, name),
                            )
                            c4.caption("Untick segments (or untick two and click Select range) to remove them or "
                                       "move them to another saved class below.")

                            sort_col = SC_SORTS[order][0]
                            asc = direction == "Ascending"
                            if sort_col is None:
                                dv_all = d if asc else d.iloc[::-1]
                            elif order == "Membership":
                                gads = _saved_class_gads(str(store.folder), _store_rev(), name)
                                dv_all = d.copy()
                                dv_all["_prototype_gad"] = dv_all["Key"].astype(str).map(gads)
                                dv_all = dv_all.sort_values(
                                    "_prototype_gad", ascending=asc, na_position="last",
                                    kind="mergesort",
                                ).drop(columns="_prototype_gad")
                                if not gads:
                                    st.info("Prototype GAD sorting is unavailable because source-run scaling is missing.")
                            else:
                                dv_all = d.sort_values(sort_col, ascending=asc, kind="mergesort")

                            n_total = len(dv_all)
                            n_pages = max(1, -(-n_total // per_page))
                            sc_page = min(max(int(st.session_state.get(sc_page_key, 1)), 1), n_pages)
                            st.session_state[sc_page_key] = sc_page
                            for _w in ("top", "bottom"):
                                st.session_state[f"sc_pagebox_{_w}_{name}"] = sc_page
                            p_start = (sc_page - 1) * per_page
                            p_end = min(p_start + per_page, n_total)
                            dv = dv_all.iloc[p_start:p_end]
                            saved_gads = _saved_class_gads(str(store.folder), _store_rev(), name)
                            keys = dv["Key"].tolist()
                            all_keys = d["Key"].tolist()
                            unkept = set(st.session_state.get(sc_unkept_key, set()))
                            for k in keys:
                                if keep_key(k) not in st.session_state:
                                    st.session_state[keep_key(k)] = k not in unkept

                            drop = [k for k in all_keys
                                    if k in unkept or not st.session_state.get(keep_key(k), True)]

                            def _sc_pager(where):
                                span = f"{p_start + 1}–{p_end} of {n_total}" if n_total else "no segments"
                                pinfo = f"{span} · {len(drop)} unticked"
                                if n_pages == 1:
                                    st.caption(pinfo)
                                    return
                                g = st.columns([1, 1, 1.3, 1, 1, 3.4], vertical_alignment="bottom")
                                g[0].button("« First", on_click=_sc_go, args=(name, 1), disabled=sc_page <= 1,
                                            key=f"sc_pg_first_{where}_{name}", width="stretch")
                                g[1].button("‹ Prev", on_click=_sc_go, args=(name, sc_page - 1), disabled=sc_page <= 1,
                                            key=f"sc_pg_prev_{where}_{name}", width="stretch")
                                g[2].number_input("Page", min_value=1, max_value=n_pages, step=1,
                                                  key=f"sc_pagebox_{where}_{name}", on_change=_sc_jump, args=(name, where))
                                g[3].button("Next ›", on_click=_sc_go, args=(name, sc_page + 1), disabled=sc_page >= n_pages,
                                            key=f"sc_pg_next_{where}_{name}", width="stretch")
                                g[4].button("Last »", on_click=_sc_go, args=(name, n_pages), disabled=sc_page >= n_pages,
                                            key=f"sc_pg_last_{where}_{name}", width="stretch")
                                g[5].caption(f"of {n_pages} pages · {pinfo}")

                            _sc_pager("top")

                            def _keep(ks, value):
                                unkept_now = set(st.session_state.get(sc_unkept_key, set()))
                                for k in ks:
                                    st.session_state[keep_key(k)] = value
                                    if value:
                                        unkept_now.discard(k)
                                    else:
                                        unkept_now.add(k)
                                st.session_state[sc_unkept_key] = unkept_now
                                st.session_state[sc_hist_key] = []

                            def _on_keep_change(k):
                                unkept_now = set(st.session_state.get(sc_unkept_key, set()))
                                if st.session_state.get(keep_key(k), True):
                                    unkept_now.discard(k)
                                else:
                                    unkept_now.add(k)
                                st.session_state[sc_unkept_key] = unkept_now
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

                            with st.container(key=f"selbar_sc_{name}"):
                                p1, p2, p3, p4 = st.columns([1.3, 1.3, 1.3, 1.5], vertical_alignment="center")
                                p1.button(f"Tick page ({len(keys)})", on_click=_keep, args=(keys, True),
                                          key=f"sckall_{name}", width="stretch")
                                p2.button(f"Untick page ({len(keys)})", on_click=_keep, args=(keys, False),
                                          key=f"scukall_{name}", width="stretch")
                                p3.button(sc_range_label, on_click=_keep, args=(sc_range_keys, sc_range_val),
                                          disabled=not can_sc_range, key=f"scrng_{name}", width="stretch",
                                          help="Click two checkboxes on this page, then click here to apply to everything between them.")
                                rm = p4.button(f"Remove unticked ({len(drop)})", type="primary", disabled=not drop,
                                               key=f"scrm_{name}", width="stretch")
                            if rm:
                                n = store.remove_segments(name, drop)
                                _bump_store()
                                for k in drop:
                                    st.session_state.pop(keep_key(k), None)
                                st.session_state[sc_unkept_key] = (
                                    set(st.session_state.get(sc_unkept_key, set())) - set(drop)
                                )
                                st.session_state.pop(sc_hist_key, None)
                                st.session_state.pop("sc_member", None)
                                st.session_state["sc_msg"] = f"Removed {n} segment(s) from '{name}'."
                                st.rerun()
                            if "sc_msg" in st.session_state:
                                st.success(st.session_state.pop("sc_msg"))
                            def _select_sc_member(k, current_page):
                                st.session_state[sc_page_key] = current_page
                                st.session_state[f"sc_pagebox_top_{name}"] = current_page
                                st.session_state[f"sc_pagebox_bottom_{name}"] = current_page
                                st.session_state["sc_member"] = k
                                st.session_state.pop("sc_quick_play", None)

                            def _sc_quick_play(k, current_page):
                                st.session_state[sc_page_key] = current_page
                                st.session_state[f"sc_pagebox_top_{name}"] = current_page
                                st.session_state[f"sc_pagebox_bottom_{name}"] = current_page
                                st.session_state["sc_quick_play"] = k
                                st.session_state["sc_quick_play_auto"] = True

                            active_sc_member = st.session_state.get("sc_member")
                            sc_quick_play_id = st.session_state.get("sc_quick_play")
                            sc_quick_play_auto = st.session_state.pop("sc_quick_play_auto", False)
                            fav_key = info.get("favorite")
                            missing = 0
                            ncol = 6
                            for i in range(0, len(dv), ncol):
                                row_dv = dv.iloc[i:i + ncol]
                                row_keys = row_dv["Key"].tolist()
                                cols = st.columns(ncol)
                                for col, (j, r) in zip(cols, row_dv.iterrows()):
                                    with col:
                                        is_fav = r.Key == fav_key
                                        st.checkbox("**★**" if is_fav else f"Keep {r.Key}", key=keep_key(r.Key),
                                                    on_change=_on_keep_change, args=(r.Key,),
                                                    label_visibility="visible" if is_fav else "collapsed")
                                        png = safe_png(thumb, r)
                                        if png is None:
                                            missing += 1
                                            st.caption(f"🔇 {r.File}\n{r.Start:.2f}–{r.End:.2f} s")
                                        else:
                                            st.image(png, width="stretch")
                                        with st.container(key=f"segment_actions_sc_{name}_{r.Key}"):
                                            actions = st.columns([2.2, 1], gap="small")
                                            prototype_gad = saved_gads.get(str(r.Key))
                                            actions[0].button(
                                                f"\u2922 {prototype_gad:.2f}" if prototype_gad is not None else "\u2922 —",
                                                key=f"scm_{name}_{r.Key}",
                                                on_click=_select_sc_member, args=(r.Key, sc_page),
                                                type="primary" if r.Key == active_sc_member else "secondary",
                                                width="stretch",
                                                help=f"LAMDA GAD to this saved class prototype · {r.File} · "
                                                     f"from {r.SourceRun}, source cluster {r.SourceClass}",
                                            )
                                            actions[1].button(
                                                "\u25b6", key=f"scqp_{name}_{r.Key}",
                                                on_click=_sc_quick_play, args=(r.Key, sc_page),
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
                                        h1, h2 = st.columns([3, 1.4], vertical_alignment="center")
                                        h1.markdown(f"##### {r.File} · {r.Start:.2f}–{r.End:.2f} s")
                                        is_fav = r.Key == fav_key
                                        if h2.button("★ Favorite (unset)" if is_fav else "☆ Set as favorite",
                                                     key=f"scfav_{name}_{r.Key}",
                                                     type="primary" if is_fav else "secondary",
                                                     width="stretch"):
                                            store.set_favorite(name, None if is_fav else r.Key)
                                            _bump_store()
                                            st.rerun(scope="fragment")
                                        try:
                                            segment_detail(r, f"sc_{name}")
                                        except Exception as ex:  # noqa: BLE001
                                            st.error(f"Cannot open the audio: {ex}")
                            if missing:
                                st.warning(f"{missing} recording(s) not found on this computer. Start the dashboard "
                                           "with `--audio-dir <folder with the recordings>` to see and hear them.")


                            _sc_pager("bottom")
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
                                        _bump_store()
                                        for k in drop:
                                            st.session_state.pop(keep_key(k), None)
                                        st.session_state[sc_unkept_key] = (
                                            set(st.session_state.get(sc_unkept_key, set())) - set(drop)
                                        )
                                        st.session_state.pop(sc_hist_key, None)
                                        st.session_state.pop("sc_member", None)
                                        msg = f"Moved {added} segment(s) from '{name}' to '{mv_name.strip()}'"
                                        if dup:
                                            msg += f" ({dup} were already in '{mv_name.strip()}')"
                                        st.session_state["sc_msg"] = msg + "."
                                        st.rerun()
                                    except Exception as ex:  # noqa: BLE001
                                        st.error(str(ex))

                if t_table.open:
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
                                h1, h2 = st.columns([3, 1.4], vertical_alignment="center")
                                h1.markdown(f"##### {r.File} · {r.Start:.2f}–{r.End:.2f} s")
                                is_fav = r.Key == info.get("favorite")
                                if h2.button("★ Favorite (unset)" if is_fav else "☆ Set as favorite",
                                             key=f"sctbl_fav_{name}_{r.Key}",
                                             type="primary" if is_fav else "secondary",
                                             width="stretch"):
                                    store.set_favorite(name, None if is_fav else r.Key)
                                    _bump_store()
                                    st.rerun(scope="fragment")
                                try:
                                    segment_detail(r, f"sctable_{name}")
                                except Exception as ex:  # noqa: BLE001
                                    st.error(f"Cannot open the audio: {ex}")

                if t_time.open:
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

                if t_search.open:
                    with t_search:
                        _, probs = _cached_build_library(str(store.folder), _store_rev())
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

                if t_exp.open:
                    with t_exp:
                        st.download_button(f"Download '{name}' (CSV)",
                                           d.to_csv(index=False).encode("utf-8-sig"),
                                           file_name=f"{store._files(name)[0].name}", mime="text/csv",
                                           key=f"scdl_{name}")
                        tr = _cached_training_table(str(store.folder), _store_rev())
                        st.download_button(f"Download all saved classes as a training table ({len(tr):,} segments, "
                                           f"{len(names)} classes)",
                                           tr.to_csv(index=False).encode("utf-8-sig"),
                                           file_name="saved_classes_training.csv", mime="text/csv", key="scdl_all")
                        st.caption("The training table has a Label column (the saved class) and the raw features "
                                   "feat_* of every segment, for a supervised classifier. The files are also in "
                                   f"`{store.folder}`.")


        _render_saved_classes_panel()

# ------------------------------------------------------------------ export
elif active_tab == "Export":
    st.markdown("The CSV has the same columns as the MATLAB Excel (File … Class, Membership), "
                "followed by Label (your names), Year, Site, Path and the other extras.")
    st.download_button("Download segments CSV", _cached_export_csv(str(res.path)),
                       file_name=meta["csv"], mime="text/csv")
    st.download_button("Download cluster summary", _cached_clusters_csv(str(res.path)),
                       file_name="clusters.csv", mime="text/csv")
    st.markdown("#### Demo folders")
    st.caption("Each ZIP contains the run CSV and cluster summary, plus a folder for each saved class "
               "with its segment table, summary, and a one-second-padded spectrogram and audio clip "
               "for the favorite segment (or the class's representative if no favorite is set).")
    demo_cols = st.columns(2)
    for col, include_all, label, zip_name in (
        (demo_cols[0], False, "Prepare demo folder", "aureas_demo_folder.zip"),
        (demo_cols[1], True, "Prepare demo folder with all clips", "aureas_demo_folder_all_segments.zip"),
    ):
        zip_state_key = f"demo_zip_{int(include_all)}_{_store_rev()}"
        if col.button(label, key=f"demo_prepare_{int(include_all)}", width="stretch"):
            try:
                with st.spinner("Building demo ZIP… this can take a while for large libraries."):
                    st.session_state[zip_state_key] = _cached_demo_folder_zip(
                        str(store.folder), _store_rev(), str(res.path), include_all
                    )
            except Exception as ex:  # noqa: BLE001
                col.error(f"Could not build the demo ZIP: {ex}")
        zip_data = st.session_state.get(zip_state_key)
        if zip_data is not None:
            col.download_button(
                "Download ZIP", zip_data, file_name=zip_name,
                mime="application/zip", key=f"demo_download_{int(include_all)}_{_store_rev()}",
                width="stretch",
            )
    st.caption(f"Run folder: `{res.path}`  ·  Sonotype library: `{store.folder}`")
