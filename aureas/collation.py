"""Collation preprocessing and two-stage event detection (Flow I + Flow II, Linear + Logmelspec).

Flow I:  STFT -> aureas.denoise -> noisereduce_custom (image) -> click control (CC)
Flow II: waveform -> noisereduce (audio) -> STFT -> aureas.denoise -> click control (CC)

Each flow produces Linear and Logmelspec detections; Stage 1 collates Flow I vs Flow II
within each space, and Stage 2 snaps Logmelspec detections outward to the linear grid and
collates them with Linear detections.
"""
from __future__ import annotations

import logging
from collections import deque

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import binary_dilation, find_objects, label, median_filter

from .denoising import denoise
from .matlab_compat import spectrogram
from .segmentation import SegmentationParams, detect_events

log = logging.getLogger("aureas")

CORE_COLS = ["t_start", "t_end", "f_low", "f_high"]
META_COLS = ["flow", "space", "rule_stage0", "rule_stage1", "rule_stage2"]


def _import_collation_deps():
    """Import optional dependencies required for collation flows lazily."""
    try:
        import librosa
        import noisereduce as nr_orig
        import noisereduce_custom as nr_custom
    except ImportError as exc:
        raise ImportError(
            "Collation pipeline requires 'noisereduce', 'noisereduce_custom', and 'librosa'. "
            f"Missing dependency: {exc.name}"
        ) from exc
    return librosa, nr_orig, nr_custom


def remove_vertical_lines(
    S: np.ndarray,
    mad_factor: float = 5.0,
    min_frac: float = 0.7,
    window: int = 16,
    pad_cols: int = 1,
    side_cols: int = 6,
    texture: bool = True,
    seed: int | None = None,
    return_mask: bool = False,
):
    """Detect and interpolate vertical click/impulse columns in a 2D spectrogram."""
    S = np.asarray(S, dtype=np.float64)
    if S.ndim != 2:
        raise ValueError(f"Expected a 2D array, got {S.ndim}D")

    out = S.copy()
    n_cols = S.shape[1]
    if n_cols == 0:
        empty_mask = np.zeros(0, dtype=bool)
        return (out, empty_mask) if return_mask else out

    window = max(3, int(window) | 1)
    background = median_filter(S, size=(1, window), mode="nearest")
    resid = S - background

    sigma = 1.4826 * np.median(
        np.abs(resid - np.median(resid, axis=1, keepdims=True)), axis=1
    )
    sigma = np.maximum(sigma, 1e-9 + 0.1 * np.median(sigma))

    anomalous = np.abs(resid) > mad_factor * sigma[:, None]
    cols = anomalous.mean(axis=0) >= min_frac

    if not cols.any():
        return (out, cols) if return_mask else out

    mask = binary_dilation(cols, structure=np.ones(2 * pad_cols + 1, dtype=bool))
    blocks, _ = label(mask)
    rng = np.random.default_rng(seed)

    for sl in find_objects(blocks):
        a, b = sl[0].start, sl[0].stop
        nb = b - a

        left_idx = np.arange(max(0, a - side_cols), a)
        right_idx = np.arange(b, min(n_cols, b + side_cols))
        left_idx = left_idx[~mask[left_idx]]
        right_idx = right_idx[~mask[right_idx]]

        if len(left_idx) == 0 and len(right_idx) == 0:
            continue

        side_idx = np.concatenate([left_idx, right_idx])
        if len(left_idx) and len(right_idx):
            left = S[:, left_idx].mean(axis=1)[:, None]
            right = S[:, right_idx].mean(axis=1)[:, None]
            t = ((np.arange(a, b) - a + 1) / (nb + 1))[None, :]
            fill = left * (1 - t) + right * t
        else:
            side = S[:, side_idx].mean(axis=1)[:, None]
            fill = np.repeat(side, nb, axis=1)

        if texture and len(side_idx) > 1:
            side_mean = S[:, side_idx].mean(axis=1)[:, None]
            donors = rng.choice(side_idx, size=nb, replace=True)
            fill = fill + (S[:, donors] - side_mean)

        out[:, a:b] = fill

    out = np.clip(out, S.min(), S.max())
    return (out, mask) if return_mask else out


def _aureas_denoise(S: np.ndarray, P: np.ndarray, sigma: float, smooth_span: int):
    S_mag = np.abs(S)
    S_db = denoise(S_mag, nwin=S_mag.shape[0] - 1, sigma=sigma, smooth_span=smooth_span)
    P_db = denoise(P, nwin=P.shape[0] - 1, sigma=sigma, smooth_span=smooth_span)
    return S_db, P_db


def _noisereduce_denoised_db(I_db: np.ndarray, fs: float, nr_custom, nr_kw: dict, nr_db_floor: float):
    A = 10.0 ** (I_db / 20.0)
    A = np.vstack((A[:1], A))
    out = np.abs(np.asarray(nr_custom.reduce_noise(y=A, sr=fs, **nr_kw)))
    if out.shape != A.shape:
        raise ValueError(f"nr_custom returned {out.shape}, expected {A.shape}")
    bad = ~np.isfinite(out)
    if bad.any():
        log.warning("nr_custom returned %d non-finite values (%.2f%%); set to background",
                    int(bad.sum()), 100.0 * bad.mean())
        out[bad] = 10.0 ** (nr_db_floor / 20.0)
    return np.maximum(20.0 * np.log10(np.maximum(out[1:], 1e-12)), nr_db_floor)


def upscaled_rows(M: np.ndarray, f_src: np.ndarray, n_up: int = 1024,
                  kind: str = "psd", chunk_cols: int = 4096):
    """Interpolate frequency rows onto a log-spaced grid using PCHIP."""
    fc = f_src[1:]
    f_dst = np.geomspace(fc[0], fc[-1], n_up)
    out = np.zeros((n_up + 1, M.shape[1]))
    for a in range(0, M.shape[1], chunk_cols):
        B = M[1:, a:a + chunk_cols].astype(np.float64)
        if kind == "psd":
            B = np.log(np.maximum(B, 1e-30))
        U = PchipInterpolator(np.log(fc), B, axis=0)(np.log(f_dst))
        out[1:, a:a + chunk_cols] = np.exp(U) if kind == "psd" else np.maximum(U, 1e-6)
    return out, np.concatenate([[0.0], f_dst])


def _logmel_image(P_cc: np.ndarray, f: np.ndarray, fs: float, librosa,
                  nfft: int, n_mels: int, fmin: float, n_up: int,
                  nr_db_floor: float, chunk_cols: int):
    """Linear dB image (after NR + CC) -> mel PSD -> upscaled rows -> dB image."""
    P_in = np.vstack((np.zeros((1, P_cc.shape[1])), 10.0 ** (P_cc / 20.0)))
    W = librosa.filters.mel(sr=fs, n_fft=nfft, n_mels=n_mels, fmin=fmin, fmax=fs / 2)
    empty = np.flatnonzero(W.sum(axis=1) == 0)
    if empty.size:
        centres = librosa.mel_frequencies(n_mels=n_mels + 2, fmin=fmin, fmax=fs / 2)[1:-1]
        W[empty, np.abs(f[None, :] - centres[empty, None]).argmin(axis=1)] = nfft / fs
    Wavg = W / W.sum(axis=1, keepdims=True)
    mel_psd = Wavg @ P_in
    pad = np.zeros((1, mel_psd.shape[1]), dtype=np.float32)
    f_mel = np.concatenate([[0.0], librosa.mel_frequencies(n_mels=n_mels + 2, fmin=fmin, fmax=fs / 2)[1:-1]])
    mel = np.vstack([pad, mel_psd]).astype(np.float32)
    M_up, f_up = upscaled_rows(mel, f_mel, n_up, "psd", chunk_cols=chunk_cols)
    M_db = np.maximum(20.0 * np.log10(np.maximum(M_up[1:], 1e-12)), nr_db_floor)
    return M_db, f_up


def _core(ev: pd.DataFrame) -> pd.DataFrame:
    return ev.reindex(columns=CORE_COLS).reset_index(drop=True)


def energy_density(I_db: np.ndarray, f_full: np.ndarray, t: np.ndarray,
                   ev: pd.DataFrame, mode: str = "power") -> np.ndarray:
    """Mean energy per time-frequency pixel inside each box of I_db (rows = f_full[1:])."""
    f_rows, out = f_full[1:], np.zeros(len(ev))
    for k, e in enumerate(ev.itertuples()):
        c0 = int(np.searchsorted(t, e.t_start, "left"))
        c1 = int(np.searchsorted(t, e.t_end, "right"))
        r0 = int(np.searchsorted(f_rows, e.f_low, "left"))
        r1 = int(np.searchsorted(f_rows, e.f_high, "right"))
        B = I_db[r0:max(r1, r0 + 1), c0:max(c1, c0 + 1)]
        if B.size:
            out[k] = np.mean(10.0 ** (B / 10.0)) if mode == "power" else np.mean(B)
    return out


def _boxes(ev: pd.DataFrame, axis: str) -> np.ndarray:
    if len(ev) == 0:
        return np.zeros((0, 4))
    t0, t1 = ev["t_start"].to_numpy(float), ev["t_end"].to_numpy(float)
    lo, hi = ev["f_low"].to_numpy(float), ev["f_high"].to_numpy(float)
    if axis == "log":
        lo, hi = np.log10(np.maximum(lo, 1.0)), np.log10(np.maximum(hi, 1.0))
    return np.column_stack([t0, t1, lo, hi])


def _overlap(a: np.ndarray, b: np.ndarray, min_frac: float) -> np.ndarray:
    it = np.minimum(a[:, None, 1], b[None, :, 1]) - np.maximum(a[:, None, 0], b[None, :, 0])
    iy = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 2], b[None, :, 2])
    inter = np.clip(it, 0, None) * np.clip(iy, 0, None)
    area_a = (a[:, 1] - a[:, 0]) * (a[:, 3] - a[:, 2])
    area_b = (b[:, 1] - b[:, 0]) * (b[:, 3] - b[:, 2])
    return (it > 0) & (iy > 0) & (inter > min_frac * np.minimum(area_a[:, None], area_b[None, :]))


def snap_outward(ev: pd.DataFrame, f_lin: np.ndarray, min_bins: int = 0) -> pd.DataFrame:
    """Snap log-mel frequency bounds outward to the linear frequency grid."""
    if len(ev) == 0:
        return ev.copy()
    ev = ev.copy()
    lo = np.searchsorted(f_lin, ev["f_low"].to_numpy(float), side="right") - 1
    hi = np.searchsorted(f_lin, ev["f_high"].to_numpy(float), side="left")
    lo, hi = np.clip(lo, 1, len(f_lin) - 1), np.clip(hi, 1, len(f_lin) - 1)
    if min_bins:
        need = np.maximum(min_bins - (hi - lo + 1), 0)
        lo, hi = lo - (need + 1) // 2, hi + need // 2
        up = np.maximum(1 - lo, 0)
        lo, hi = lo + up, hi + up
        dn = np.maximum(hi - (len(f_lin) - 1), 0)
        lo, hi = lo - dn, hi - dn
    ev["f_low"], ev["f_high"] = f_lin[lo], f_lin[hi]
    return ev


def _overlap_components(O: np.ndarray):
    """Connected components of the bipartite overlap graph O (shape nr x ns).
    Yields (ref_indices, sec_indices) for each component with >= 2 nodes."""
    nr, ns = O.shape
    vis_r, vis_s = np.zeros(nr, bool), np.zeros(ns, bool)
    for r0 in np.flatnonzero(O.any(axis=1)):
        if vis_r[r0]:
            continue
        comp_r, comp_s = [], []
        q = deque([(0, int(r0))])
        vis_r[r0] = True
        while q:
            side, idx = q.popleft()
            if side == 0:
                comp_r.append(idx)
                for j in np.flatnonzero(O[idx, :]):
                    if not vis_s[j]:
                        vis_s[j] = True
                        q.append((1, int(j)))
            else:
                comp_s.append(idx)
                for i in np.flatnonzero(O[:, idx]):
                    if not vis_r[i]:
                        vis_r[i] = True
                        q.append((0, int(i)))
        yield comp_r, comp_s


def filter_featurable(ev: pd.DataFrame, f_grid: np.ndarray, t_grid: np.ndarray,
                      max_bw: float | None = 16000.0,
                      min_frames: int = 4, min_bins: int = 14) -> pd.DataFrame:
    """Drop detections wider than max_bw or too small for LFCC on (f_grid, t_grid)."""
    if len(ev) == 0:
        return ev.reset_index(drop=True)
    t0 = ev["t_start"].to_numpy(float)
    t1 = ev["t_end"].to_numpy(float)
    f0 = ev["f_low"].to_numpy(float)
    f1 = ev["f_high"].to_numpy(float)
    i0, i1 = _nearest(t_grid, t0), _nearest(t_grid, t1)
    j0, j1 = _nearest(f_grid, f0), _nearest(f_grid, f1)
    keep = (
        (t1 > t0) & (f1 > f0)
        & ((i1 - i0 + 1) >= min_frames)
        & ((j1 - j0 + 1) >= min_bins)
    )
    if max_bw is not None:
        keep &= (f1 - f0) <= max_bw
    return ev.loc[keep].reset_index(drop=True)


def collate(ev_ref: pd.DataFrame, ev_sec: pd.DataFrame, axis: str,
            ref_tag: str, sec_tag: str, rule_col: str,
            sec_density: np.ndarray | None = None, top_x: int | None = None,
            prefer: str = "ref", overlap_min_frac: float = 0.0,
            keep_ref_no_overlap: bool = True):
    """Collate two detection tables by overlap and area/energy density.

    - Non-overlapping ref boxes are kept iff ``keep_ref_no_overlap=True``.
    - Non-overlapping sec boxes are kept (``top_x=None``) or top-X by ``sec_density``.
    - Overlapping components: size 2 (1v1) keeps the smaller box; size > 2 keeps
      the bigger box(es) greedily by area.
    """
    ev_ref, ev_sec = ev_ref.reset_index(drop=True), ev_sec.reset_index(drop=True)
    a, b = _boxes(ev_ref, axis), _boxes(ev_sec, axis)
    nr, ns = len(a), len(b)
    O = _overlap(a, b, overlap_min_frac) if nr and ns else np.zeros((nr, ns), bool)
    ref_ov, sec_ov = O.any(axis=1), O.any(axis=0)
    area_r = (a[:, 1] - a[:, 0]) * (a[:, 3] - a[:, 2]) if nr else np.zeros(0)
    area_s = (b[:, 1] - b[:, 0]) * (b[:, 3] - b[:, 2]) if ns else np.zeros(0)
    p_ref, p_sec = (0, 1) if prefer == "ref" else (1, 0)

    rules_r = np.full(nr, "", dtype=object)
    rules_s = np.full(ns, "", dtype=object)
    if keep_ref_no_overlap:
        rules_r[~ref_ov] = f"{ref_tag} only (no overlap)"

    for comp_r, comp_s in _overlap_components(O):
        if len(comp_r) + len(comp_s) == 2:
            i, j = comp_r[0], comp_s[0]
            if (area_r[i], p_ref) <= (area_s[j], p_sec):
                rules_r[i] = f"{ref_tag} smaller (1v1 overlap)"
            else:
                rules_s[j] = f"{sec_tag} smaller (1v1 overlap)"
        else:
            nodes = sorted(
                [(-area_r[i], p_ref, 0, i) for i in comp_r]
                + [(-area_s[j], p_sec, 1, j) for j in comp_s]
            )
            won_r, won_s = np.zeros(nr, bool), np.zeros(ns, bool)
            for _, _, side, idx in nodes:
                if side == 0:
                    if not (O[idx, :] & won_s).any():
                        won_r[idx] = True
                        rules_r[idx] = f"{ref_tag} bigger (multi overlap)"
                else:
                    if not (O[:, idx] & won_r).any():
                        won_s[idx] = True
                        rules_s[idx] = f"{sec_tag} bigger (multi overlap)"

    free = np.flatnonzero(~sec_ov)
    if top_x is None:
        rules_s[free] = f"{sec_tag} only (no overlap)"
    elif len(free) and top_x > 0:
        best = free[np.argsort(-np.asarray(sec_density)[free], kind="stable")][:top_x]
        rules_s[best] = f"{sec_tag} top-{top_x} energy density (no overlap)"
    keep_r, keep_s = rules_r != "", rules_s != ""
    return (
        ev_ref[keep_r].assign(**{rule_col: rules_r[keep_r]}),
        ev_sec[keep_s].assign(**{rule_col: rules_s[keep_s]}),
    )


def _nearest(grid: np.ndarray, v: np.ndarray) -> np.ndarray:
    if len(grid) <= 1:
        return np.zeros(len(v), dtype=int)
    i = np.clip(np.searchsorted(grid, v), 1, len(grid) - 1)
    return np.where(np.abs(v - grid[i - 1]) <= np.abs(grid[i] - v), i - 1, i)


def snap_boxes(ev: pd.DataFrame, t: np.ndarray, f: np.ndarray,
               enforce_min: bool = False) -> pd.DataFrame:
    """Snap boxes to exact grid values of t / f for extract_features."""
    if len(ev) == 0:
        return ev[CORE_COLS].reset_index(drop=True)
    ev = ev[CORE_COLS].copy()
    i0, i1 = _nearest(t, ev["t_start"].to_numpy(float)), _nearest(t, ev["t_end"].to_numpy(float))
    j0, j1 = _nearest(f, ev["f_low"].to_numpy(float)), _nearest(f, ev["f_high"].to_numpy(float))
    if enforce_min:
        i1 = np.maximum(i1, np.minimum(i0 + 4, len(t) - 1))
        j1 = np.maximum(j1, np.minimum(j0 + 14, len(f) - 1))
    ev["t_start"], ev["t_end"], ev["f_low"], ev["f_high"] = t[i0], t[i1], f[j0], f[j1]
    return ev.reset_index(drop=True)


def _keys(df: pd.DataFrame) -> list[tuple]:
    return [tuple(np.round(r, 9)) for r in df[CORE_COLS].to_numpy(float)]


def align_features(ev_in: pd.DataFrame, table: pd.DataFrame) -> list[int]:
    """Map rows returned by extract_features back to their indices in ev_in."""
    if len(table) == 0:
        return []
    ev_keys = _keys(ev_in)
    pos, cur = [], 0
    for k in _keys(table):
        while cur < len(ev_keys) and ev_keys[cur] != k:
            cur += 1
        if cur == len(ev_keys):
            raise RuntimeError("could not align extract_features output with input boxes")
        pos.append(cur)
        cur += 1
    return pos


def detect_collated_events(x: np.ndarray, fs: float, cfg: dict,
                           seg_params: SegmentationParams):
    """Run Flow I and Flow II (Linear + Logmelspec) and two-stage collation.

    Returns ``(final_events, P_cc_ii, S_cc_ii, f, t)`` where ``P_cc_ii`` and
    ``S_cc_ii`` are the Flow II click-controlled dB images used for feature extraction.
    """
    librosa, nr_orig, nr_custom = _import_collation_deps()
    sp = cfg["spectrogram"]
    dn = cfg["denoising"]
    col = cfg["collation"]
    sigma, smooth_span = dn["gaussian_sigma"], dn["mode_smooth_span"]
    click_kw = col["click_kw"]
    nr_db_floor = col["nr_db_floor"]
    n_mels, fmin, n_up = col["n_mels"], col["fmin"], col["n_up"]
    chunk_cols = col["chunk_cols"]
    ed_mode = col["energy_density_mode"]
    overlap_min_frac = col["overlap_min_frac"]
    top_x = col["top_x"]
    max_bw = col.get("max_bandwidth")
    min_frames = col.get("min_frames", 4)
    min_bins = col.get("min_bins", 14)

    S, f, t, P = spectrogram(x, fs, sp["nwin"], sp["noverlap"], sp["nfft"])

    # Flow I: Aureas -> nr_custom (image, nonstationary) -> CC ; also original Aureas-only
    S_db, P_db = _aureas_denoise(S, P, sigma, smooth_span)
    del S, P
    ev_aur = filter_featurable(_core(detect_events(P_db, f, t, seg_params)),
                               f, t, max_bw, min_frames, min_bins)
    S_nr = _noisereduce_denoised_db(S_db, fs, nr_custom, col["nr_img_kw"], nr_db_floor)
    P_nr = _noisereduce_denoised_db(P_db, fs, nr_custom, col["nr_img_kw"], nr_db_floor)
    del S_db, P_db
    S_cc, P_cc = remove_vertical_lines(S_nr, **click_kw), remove_vertical_lines(P_nr, **click_kw)
    del S_nr, P_nr
    I_lin = filter_featurable(_core(detect_events(P_cc, f, t, seg_params)),
                              f, t, max_bw, min_frames, min_bins)
    M_db, f_up = _logmel_image(P_cc, f, fs, librosa, sp["nfft"], n_mels, fmin, n_up, nr_db_floor, chunk_cols)
    del S_cc, P_cc
    I_log = filter_featurable(_core(detect_events(M_db, f_up, t, seg_params)),
                              f_up, t, max_bw, min_frames, min_bins)
    del M_db

    # Flow II: nr_orig (audio, nonstationary) -> Aureas -> CC
    x_nr = nr_orig.reduce_noise(
        y=x, sr=fs, n_fft=sp["nfft"], hop_length=sp["nwin"] - sp["noverlap"],
        win_length=sp["nwin"], prop_decrease=1, use_torch=False, **col["nr_audio_kw"],
    )
    S_nr, _, _, P_nr = spectrogram(x_nr, fs, sp["nwin"], sp["noverlap"], sp["nfft"])
    del x_nr
    S_db, P_db = _aureas_denoise(S_nr, P_nr, sigma, smooth_span)
    del S_nr, P_nr
    S_cc_ii, P_cc_ii = remove_vertical_lines(S_db, **click_kw), remove_vertical_lines(P_db, **click_kw)
    del S_db, P_db
    II_lin = filter_featurable(_core(detect_events(P_cc_ii, f, t, seg_params)),
                               f, t, max_bw, min_frames, min_bins)
    ED_lin = energy_density(P_cc_ii, f, t, II_lin, mode=ed_mode)
    M_db, f_up = _logmel_image(P_cc_ii, f, fs, librosa, sp["nfft"], n_mels, fmin, n_up, nr_db_floor, chunk_cols)
    II_log = filter_featurable(_core(detect_events(M_db, f_up, t, seg_params)),
                               f_up, t, max_bw, min_frames, min_bins)
    ED_log = energy_density(M_db, f_up, t, II_log, mode=ed_mode)
    del M_db

    # Stage 0 (Linear): Aureas-only vs Flow I Linear (non-overlapping Aureas-only dropped)
    s0_a, s0_1 = collate(
        ev_aur.assign(flow="Aureas", energy_density=np.nan),
        I_lin.assign(flow="I", energy_density=np.nan),
        "lin", "Aureas", "I", "rule_stage0",
        top_x=None, overlap_min_frac=overlap_min_frac, keep_ref_no_overlap=False,
    )
    lin_0 = pd.concat([s0_a, s0_1], ignore_index=True)

    # Stage 1: collate Stage-0 Linear vs Flow II Linear ; Flow I Logmelspec vs Flow II Logmelspec
    k1, k2 = collate(
        lin_0,
        II_lin.assign(flow="II", energy_density=ED_lin, rule_stage0=""),
        "lin", "Stage0", "II", "rule_stage1",
        sec_density=ED_lin, top_x=top_x["Linear"], overlap_min_frac=overlap_min_frac,
    )
    col_lin = pd.concat([k1, k2], ignore_index=True)
    k1, k2 = collate(
        I_log.assign(flow="I", energy_density=np.nan, rule_stage0=""),
        II_log.assign(flow="II", energy_density=ED_log, rule_stage0=""),
        "log", "I", "II", "rule_stage1",
        sec_density=ED_log, top_x=top_x["Logmelspec"], overlap_min_frac=overlap_min_frac,
    )
    col_log = pd.concat([k1, k2], ignore_index=True)

    # Stage 2: snap collated logmel outward to linear, filter featurable, collate with collated linear
    log_snap = filter_featurable(
        snap_outward(col_log, f, col["min_linear_bins"]), f, t, max_bw, min_frames, min_bins
    ).assign(space="Logmelspec")
    g1, g2 = collate(
        log_snap, col_lin.assign(space="Linear"), "lin",
        "Logmelspec", "Linear", "rule_stage2",
        top_x=None, prefer="ref", overlap_min_frac=overlap_min_frac,
    )
    final = pd.concat([g1, g2], ignore_index=True)
    if len(final):
        final = final.sort_values(["t_start", "f_low"], ignore_index=True)
    else:
        final = pd.DataFrame(columns=CORE_COLS + META_COLS)
    return final, P_cc_ii, S_cc_ii, f, t
