"""Saved (curated) classes: hand-cleaned sets of segments, kept in one folder
shared by every run - the sonotype library.

The folder is ``sonotype_library/`` inside the Aureas folder (next to
``pyproject.toml``), or ``$AUREAS_LIBRARY`` if set, so every run and every
``aureas search`` find the same library without passing paths around.

Each saved class is three files in that folder:

* ``<name>.json`` - the class itself: its **prototype** (mean of the raw
  features of all its segments, in raw units) and **N** (number of
  segments), plus name, category, notes, dates, the history of additions
  and the min-max scaling of each source run. When segments are added the
  prototype is updated one segment at a time with the cumulative mean,
  ``N <- N + 1``, ``prototype <- prototype + (x - prototype) / N``, so every
  segment weighs the same whatever its run or the order it came in.
* ``<name>.csv`` - a light segment table (same columns as the run CSV:
  File ... Class, Membership, Datetime, Site, Path, ..., plus ``SavedClass``,
  ``SourceRun``, ``SourceClass``, ``SourceSegmentID``, ``AddedAt``, ``Key``)
  without the features: for temporal patterns and the statistics of
  ``Filtro2_Clases.m`` (duration, bandwidth, Fdom).
* ``<name>_features.npz`` - the raw features of every segment (compressed,
  about 10x smaller than CSV), only for the supervised training table.

After every change the folder's ``sonotypes.json`` is rewritten: the saved
classes as a sonotype :class:`~aureas.library.Library`, the file read by
``aureas search``. Each saved class is one sonotype with one prototype.

A segment is identified by ``Key`` = file | start | end | fmin | fmax, so
adding the same segment twice (from the same or another run) keeps one copy.

    store = SavedClasses()                  # the default sonotype_library/
    store.add("Leucostethus jota", res, segment_ids=[3, 8, 15], source_class=4)
    df = store.load("Leucostethus jota")    # light segment table
    train = store.training_table()          # all classes: Label + feat_* columns
    lib, problems = store.build_library()   # what `aureas search` uses
"""
from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd

from .features import feature_names
from .normalization import MinMaxScaler

log = logging.getLogger(__name__)

LIBRARY_FILE = "sonotypes.json"
FOLDER_NAME = "sonotype_library"


def default_folder() -> Path:
    """``$AUREAS_LIBRARY``, else ``sonotype_library/`` in the Aureas folder
    (the one with pyproject.toml), else ``~/aureas_sonotype_library``."""
    env = os.environ.get("AUREAS_LIBRARY")
    if env:
        return Path(env).expanduser()
    root = Path(__file__).resolve().parent.parent
    if (root / "pyproject.toml").exists() and os.access(root, os.W_OK):
        return root / FOLDER_NAME
    return Path.home() / f"aureas_{FOLDER_NAME}"


META_COLS = ["SavedClass", "SourceRun", "SourceClass", "SourceSegmentID", "AddedAt", "Key"]


def safe_file_name(name: str) -> str:
    s = re.sub(r"[^\w\- ]+", "_", name, flags=re.UNICODE).strip().replace(" ", "_")
    return s or "class"


def file_name_of(path: str) -> str:
    """Base name of a path written on Windows or POSIX."""
    p = str(path)
    return PureWindowsPath(p).name if "\\" in p else Path(p).name


def segment_key(df: pd.DataFrame) -> pd.Series:
    files = df["Path"].map(file_name_of) if "Path" in df else df["File"].astype(str)
    return (files + "|" + df["Start"].map("{:.4f}".format) + "|" + df["End"].map("{:.4f}".format)
            + "|" + df["FminVoc"].map("{:.0f}".format) + "|" + df["FmaxVoc"].map("{:.0f}".format))


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def cumulative_mean(prototype, n: int, X) -> tuple[np.ndarray, int]:
    """Add the rows of ``X`` to a mean of ``n`` samples, one at a time."""
    p = None if prototype is None else np.asarray(prototype, float).copy()
    for x in np.asarray(X, float):
        n += 1
        p = x.copy() if p is None else p + (x - p) / n
    return p, n


def cumulative_unmean(prototype, n: int, X) -> tuple[np.ndarray | None, int]:
    """Remove the rows of ``X`` from a mean of ``n`` samples (exact inverse)."""
    p = np.asarray(prototype, float).copy()
    for x in np.asarray(X, float):
        if n <= 1:
            return None, 0
        p = (n * p - x) / (n - 1)
        n -= 1
    return p, n


class SavedClasses:
    def __init__(self, folder=None, search_dirs=()):
        """``search_dirs``: folders where source runs may be found (by name)
        when a saved class does not know a run's scaling yet."""
        self.folder = Path(folder) if folder else default_folder()
        self.search_dirs = [Path(d) for d in search_dirs if d]

    @property
    def library_path(self) -> Path:
        return self.folder / LIBRARY_FILE

    # ------------------------------------------------------------- listing
    def _files(self, name: str) -> tuple[Path, Path, Path]:
        stem = safe_file_name(name)
        return (self.folder / f"{stem}.csv", self.folder / f"{stem}.json",
                self.folder / f"{stem}_features.npz")

    def names(self) -> list[str]:
        if not self.folder.exists():
            return []
        out = []
        for j in sorted(self.folder.glob("*.json")):
            if j.name == LIBRARY_FILE:
                continue
            try:
                out.append(json.loads(j.read_text(encoding="utf-8"))["name"])
            except Exception:  # noqa: BLE001
                continue
        return sorted(out, key=str.lower)

    def info(self, name: str) -> dict:
        _, j, _ = self._files(name)
        info = json.loads(j.read_text(encoding="utf-8"))
        if "prototype" not in info:
            info = self._migrate(name, info)
        return info

    def summary(self) -> pd.DataFrame:
        rows = []
        for n in self.names():
            i = self.info(n)
            rows.append(dict(Name=n, Category=i.get("category", ""), Segments=i.get("n_segments", 0),
                             Runs=len({h["run"] for h in i.get("history", []) if h.get("action") == "add"}),
                             Updated=i.get("updated", "")))
        return pd.DataFrame(rows, columns=["Name", "Category", "Segments", "Runs", "Updated"])

    # ----------------------------------------------------------------- io
    def load(self, name: str) -> pd.DataFrame:
        """The light segment table of a saved class."""
        csv, j, _ = self._files(name)
        if j.exists():
            self.info(name)                      # migrates an old-format class
        if not csv.exists():
            return pd.DataFrame()
        return pd.read_csv(csv, encoding="utf-8-sig")

    def features(self, name: str) -> pd.DataFrame:
        """Raw features of every segment of a class (``Key`` + ``feat_*``)."""
        _, _, npz = self._files(name)
        if not npz.exists():
            return pd.DataFrame(columns=["Key"])
        a = np.load(npz, allow_pickle=False)
        cols = [str(c) for c in a["columns"]]
        return pd.concat([pd.DataFrame({"Key": a["keys"].astype(str)}),
                          pd.DataFrame(a["X"], columns=cols)], axis=1)

    def _write_table(self, name: str, df: pd.DataFrame) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        csv, _, _ = self._files(name)
        df = df[[c for c in df.columns if not c.startswith("feat_")]]
        meta = [c for c in META_COLS if c in df.columns]
        df = df[[c for c in df.columns if c not in meta] + meta]
        df.to_csv(csv, index=False, encoding="utf-8-sig")

    def _write_features(self, name: str, feats: pd.DataFrame) -> None:
        _, _, npz = self._files(name)
        cols = [c for c in feats.columns if c.startswith("feat_")]
        np.savez_compressed(npz, keys=feats["Key"].astype(str).to_numpy(dtype=str),
                            X=feats[cols].to_numpy(float), columns=np.array(cols, dtype=str))

    def _write_info(self, name: str, info: dict) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        _, j, _ = self._files(name)
        info["updated"] = _now()
        j.write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")

    def _migrate(self, name: str, info: dict) -> dict:
        """Classes saved by the first version (features inside the CSV):
        prototype = mean of their features, features moved to the .npz."""
        csv, _, _ = self._files(name)
        df = pd.read_csv(csv, encoding="utf-8-sig") if csv.exists() else pd.DataFrame()
        cols = ["feat_" + n for n in feature_names()]
        if len(df) and set(cols) <= set(df.columns):
            X = df[cols].to_numpy(float)
            info["prototype"] = X.mean(axis=0).tolist()
            self._write_features(name, df[["Key"] + cols])
        else:
            info["prototype"] = None
        info["n"] = int(len(df))
        info["n_segments"] = int(len(df))
        info["feature_names"] = feature_names()
        self._write_table(name, df)
        self._write_info(name, info)
        return info

    # ------------------------------------------------------------- editing
    def rows_from_results(self, results, segment_ids, source_class=None) -> pd.DataFrame:
        """Rows of the run table (plus raw features ``feat_*``) for ``segment_ids``."""
        table = results.table()
        pos = np.flatnonzero(table["SegmentID"].isin(list(segment_ids)).to_numpy())
        rows = table.iloc[pos].reset_index(drop=True)
        names = feature_names()
        if results.X.shape[1] != len(names):
            raise ValueError("this run has no complete raw features")
        rows = pd.concat([rows, pd.DataFrame(results.X[pos], columns=["feat_" + n for n in names])], axis=1)
        rows["SourceRun"] = results.path.name if results.path else ""
        rows["SourceClass"] = source_class if source_class is not None else rows["Class"]
        rows["SourceSegmentID"] = rows["SegmentID"]
        rows["AddedAt"] = _now()
        rows["Key"] = segment_key(rows)
        return rows

    def add(self, name: str, results, segment_ids, source_class=None,
            category: str | None = None, notes: str | None = None) -> tuple[int, int]:
        """Add segments of a run to ``name`` (created if new): the prototype
        is updated segment by segment (cumulative mean), the light table and
        the features are appended. Returns (added, already_there)."""
        name = name.strip()
        if not name:
            raise ValueError("the saved class needs a name")
        new = self.rows_from_results(results, segment_ids, source_class)
        if new.empty:
            raise ValueError("no segments selected")
        new["SavedClass"] = name
        _, j, _ = self._files(name)
        if j.exists():
            info = self.info(name)
            if info.get("name", name) != name:
                raise ValueError(f"'{name}' clashes with the saved class '{info['name']}' (same file name)")
        else:
            info = dict(name=name, category="", notes="", created=_now(), history=[],
                        prototype=None, n=0, n_segments=0, feature_names=feature_names())
        old = self.load(name)
        dup = new["Key"].isin(set(old["Key"])) if len(old) else pd.Series(False, index=new.index)
        new = new[~dup].reset_index(drop=True)
        if category is not None:
            info["category"] = category
        if notes is not None:
            info["notes"] = notes
        if results.path is not None and results.scaler is not None:
            info.setdefault("runs", {})[results.path.name] = dict(
                path=str(results.path), xmin=np.asarray(results.scaler.xmin, float).tolist(),
                xmax=np.asarray(results.scaler.xmax, float).tolist())
        if len(new):
            fcols = [c for c in new.columns if c.startswith("feat_")]
            proto, n = cumulative_mean(info.get("prototype"), int(info.get("n", 0)), new[fcols].to_numpy(float))
            info["prototype"], info["n"] = proto.tolist(), int(n)
            table = pd.concat([old, new], ignore_index=True) if len(old) else new
            self._write_table(name, table)
            feats = self.features(name)
            self._write_features(name, pd.concat([feats, new[["Key"] + fcols]], ignore_index=True)
                                 if len(feats) else new[["Key"] + fcols])
            info["n_segments"] = int(len(table))
            info.setdefault("history", []).append(dict(
                action="add", run=str(new["SourceRun"].iloc[0]),
                source_class=None if source_class is None else int(source_class), n=int(len(new)), at=_now()))
        self._write_info(name, info)
        self.write_library()
        return int(len(new)), int(dup.sum())

    def remove_segments(self, name: str, keys) -> int:
        """Take segments out of a class; the prototype is corrected exactly
        (inverse of the cumulative mean) with their stored features."""
        info = self.info(name)
        df = self.load(name)
        drop = df["Key"].isin(set(keys))
        n = int(drop.sum())
        if not n:
            return 0
        feats = self.features(name)
        fcols = [c for c in feats.columns if c.startswith("feat_")]
        gone = feats["Key"].isin(set(df.loc[drop, "Key"]))
        if info.get("prototype") is not None:
            proto, cnt = cumulative_unmean(info["prototype"], int(info.get("n", 0)),
                                           feats.loc[gone, fcols].to_numpy(float))
            info["prototype"], info["n"] = (None if proto is None else proto.tolist()), int(cnt)
        self._write_table(name, df[~drop].reset_index(drop=True))
        self._write_features(name, feats[~gone].reset_index(drop=True))
        info["n_segments"] = int((~drop).sum())
        if info.get("favorite") in set(keys):
            info.pop("favorite", None)
        info.setdefault("history", []).append(dict(action="remove", run="", n=n, at=_now()))
        self._write_info(name, info)
        self.write_library()
        return n

    def recalculate_prototypes(self) -> tuple[list[str], dict[str, str], dict[str, str]]:
        """Rebuild every saved class prototype from its stored feature vectors."""
        updated, skipped = [], {}
        for name in self.names():
            feats = self.features(name)
            fcols = [column for column in feats.columns if column.startswith("feat_")]
            if feats.empty or not fcols:
                skipped[name] = "no stored feature vectors"
                continue
            values = feats[fcols].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                skipped[name] = "feature vectors contain non-finite values"
                continue
            info = self.info(name)
            info["prototype"] = values.mean(axis=0).tolist()
            info["n"] = int(len(values))
            info.setdefault("history", []).append(dict(
                action="recalculate_prototype", n=int(len(values)), at=_now()))
            self._write_info(name, info)
            updated.append(name)
        problems = self.write_library()
        return updated, skipped, problems

    def move_segments(self, source: str, target: str, keys,
                      category: str | None = None, notes: str | None = None) -> tuple[int, int]:
        """Move segments identified by ``keys`` from ``source`` to ``target``
        (created if new), updating both prototypes and the sonotype library.
        Returns (added_to_target, already_in_target)."""
        target = target.strip()
        if not target:
            raise ValueError("the target saved class needs a name")
        if target == source:
            raise ValueError("target class must be different from the current class")
        src_df = self.load(source)
        src_feats = self.features(source)
        src_info = self.info(source)
        key_set = set(keys)
        move_mask = src_df["Key"].isin(key_set)
        moved_df = src_df[move_mask].copy()
        if moved_df.empty:
            return 0, 0

        _, tj, _ = self._files(target)
        if tj.exists():
            tgt_info = self.info(target)
            if tgt_info.get("name", target) != target:
                raise ValueError(f"'{target}' clashes with the saved class '{tgt_info['name']}' (same file name)")
            tgt_old = self.load(target)
            tgt_feats = self.features(target)
        else:
            tgt_info = dict(name=target, category="", notes="", created=_now(), history=[],
                            prototype=None, n=0, n_segments=0, feature_names=feature_names())
            tgt_old = pd.DataFrame()
            tgt_feats = pd.DataFrame()

        dup = moved_df["Key"].isin(set(tgt_old["Key"])) if len(tgt_old) else pd.Series(False, index=moved_df.index)
        to_add = moved_df[~dup].reset_index(drop=True)
        to_add["SavedClass"] = target
        if category is not None:
            tgt_info["category"] = category
        if notes is not None:
            tgt_info["notes"] = notes
        src_runs = src_info.get("runs", {})
        for run in to_add["SourceRun"].dropna().unique():
            if run in src_runs:
                tgt_info.setdefault("runs", {})[run] = src_runs[run]

        fcols = [c for c in src_feats.columns if c.startswith("feat_")]
        if len(to_add):
            add_feats = src_feats[src_feats["Key"].isin(set(to_add["Key"]))].copy()
            proto, cnt = cumulative_mean(tgt_info.get("prototype"), int(tgt_info.get("n", 0)),
                                         add_feats[fcols].to_numpy(float))
            tgt_info["prototype"], tgt_info["n"] = proto.tolist(), int(cnt)
            table = pd.concat([tgt_old, to_add], ignore_index=True) if len(tgt_old) else to_add
            self._write_table(target, table)
            self._write_features(target, pd.concat([tgt_feats, add_feats], ignore_index=True)
                                 if len(tgt_feats) else add_feats)
            tgt_info["n_segments"] = int(len(table))
            tgt_info.setdefault("history", []).append(dict(
                action="move_in", run=source, n=int(len(to_add)), at=_now()))
        elif not tj.exists():
            self._write_table(target, to_add)
            self._write_features(target, src_feats.iloc[0:0].copy())
        self._write_info(target, tgt_info)

        self.remove_segments(source, list(moved_df["Key"]))
        # Rebuild both means from the stored feature rows after the transfer;
        # this prevents accumulated inverse-mean rounding from drifting.
        for class_name in (source, target):
            moved_info = self.info(class_name)
            moved_features = self.features(class_name)
            moved_cols = [column for column in moved_features.columns
                          if column.startswith("feat_")]
            if moved_features.empty or not moved_cols:
                moved_info["prototype"], moved_info["n"] = None, 0
            else:
                matrix = moved_features[moved_cols].to_numpy(dtype=float)
                if not np.isfinite(matrix).all():
                    raise ValueError(f"cannot recalculate '{class_name}': non-finite feature values")
                moved_info["prototype"] = matrix.mean(axis=0).tolist()
                moved_info["n"] = int(len(matrix))
            self._write_info(class_name, moved_info)
        self.write_library()
        return int(len(to_add)), int(dup.sum())

    def update_info(self, name: str, category: str, notes: str) -> None:
        info = self.info(name)
        info.update(category=category, notes=notes)
        self._write_info(name, info)
        self.write_library()

    def set_favorite(self, name: str, key: str | None) -> None:
        """Set or clear the favorite segment key for a saved class."""
        info = self.info(name)
        if key is None:
            info.pop("favorite", None)
        else:
            info["favorite"] = str(key)
        self._write_info(name, info)

    def rename(self, old_name: str, new_name: str) -> str:
        """Rename a saved class (CSV, JSON, features NPZ, and sonotype library)."""
        new_name = new_name.strip()
        if not new_name:
            raise ValueError("the saved class needs a name")
        if new_name == old_name:
            return new_name
        old_csv, old_j, old_f = self._files(old_name)
        new_csv, new_j, new_f = self._files(new_name)
        if not old_j.exists():
            raise FileNotFoundError(f"saved class '{old_name}' not found")
        if new_j.exists() and new_j.resolve() != old_j.resolve():
            raise ValueError(f"a saved class named '{new_name}' already exists")

        info = self.info(old_name)
        df = self.load(old_name)
        info["name"] = new_name
        info.setdefault("history", []).append(dict(
            action="rename", old=old_name, new=new_name, at=_now()))
        if len(df) and "SavedClass" in df.columns:
            df["SavedClass"] = new_name

        if old_csv.exists():
            self._write_table(new_name, df)
        if old_f.exists() and new_f.resolve() != old_f.resolve():
            old_f.replace(new_f)
        self._write_info(new_name, info)
        if new_j.resolve() != old_j.resolve():
            old_csv.unlink(missing_ok=True)
            old_j.unlink(missing_ok=True)
        self.write_library()
        return new_name

    def delete(self, name: str) -> None:
        for f in self._files(name):
            f.unlink(missing_ok=True)
        self.write_library()

    # ------------------------------------------------------ sonotype library
    def _run_scaling(self, name: str, info: dict, runs) -> dict:
        """Scaling of each source run; looks for runs saved before it was
        recorded in ``search_dirs`` (and next to the run folders it knows)."""
        known = info.setdefault("runs", {})
        dirs = list(self.search_dirs) + [Path(r["path"]).parent for r in known.values() if r.get("path")]
        changed = False
        for run in runs:
            if run in known:
                continue
            for d in dirs:
                arrays = d / run / "arrays.npz"
                if arrays.exists():
                    a = np.load(arrays)
                    known[run] = dict(path=str(d / run), xmin=a["xmin"].tolist(), xmax=a["xmax"].tolist())
                    changed = True
                    break
        if changed:
            self._write_info(name, info)
        return known

    def build_library(self, names=None):
        """The saved classes as a sonotype Library (what ``aureas search``
        reads): one sonotype per class, with its prototype and the class
        statistics of ``Filtro2_Clases.m``. The prototype is scaled with the
        union of its source runs' scaling (the range the class was found in).
        Returns ``(library, problems)``; ``problems`` maps a class name to why
        it was skipped."""
        from .library import Library

        names = self.names() if names is None else list(names)
        n_feat = len(feature_names())
        sd = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0  # noqa: E731
        species, problems = [], {}
        for name in names:
            info = self.info(name)
            d = self.load(name)
            proto = info.get("prototype")
            if d.empty or proto is None:
                problems[name] = "empty"
                continue
            if len(proto) != n_feat:
                problems[name] = "saved with a different feature set; save its segments again"
                continue
            runs = self._run_scaling(name, info, d["SourceRun"].astype(str).unique())
            scalers = [MinMaxScaler(np.asarray(r["xmin"], float), np.asarray(r["xmax"], float))
                       for r in runs.values() if len(r.get("xmin", [])) == n_feat]
            if not scalers:
                problems[name] = ("scaling of its source runs unknown; open one of those runs' "
                                  "dashboards once, or save the segments again")
                continue
            sc = MinMaxScaler.union(scalers)
            bw = d["FmaxVoc"] - d["FminVoc"]
            stats = dict(fmax_median=float(d["FmaxVoc"].median()), fmin_median=float(d["FminVoc"].median()),
                         fdom_median=float(d["Fdom"].median()), length_median=float(d["Length"].median()),
                         fmax_std=sd(d["FmaxVoc"]), fmin_std=sd(d["FminVoc"]), fdom_std=sd(d["Fdom"]),
                         length_std=sd(d["Length"]), bandwidth_median=float(bw.median()),
                         bandwidth_std=sd(bw))
            best = d.loc[d["MembershipAssigned"].idxmax()]
            comp = dict(
                prototype=sc.transform(np.asarray(proto, float), clip=False).tolist(),
                scaler=sc.to_dict(), feat=list(range(n_feat)),
                fdom_mean=float(proto[0]), fdom_std=sd(d["Fdom"]), stats=stats,
                n_members=int(info.get("n", len(d))),
                band=[float(d["Fmin"].iloc[0]), float(d["Fmax"].iloc[0])],
                representative=dict(file=str(best["Path"]), start=float(best["Start"]), end=float(best["End"])),
                source_run=", ".join(sorted(d["SourceRun"].astype(str).unique())), source_class=None)
            species.append(dict(name=name, category=info.get("category", ""), notes=info.get("notes", ""),
                                components=[comp], created=info.get("created"), updated=info.get("updated")))
        return Library(self.library_path, species), problems

    def write_library(self) -> dict:
        """Rewrite ``sonotypes.json``; returns the problems of build_library."""
        lib, problems = self.build_library()
        self.folder.mkdir(parents=True, exist_ok=True)
        lib.save(self.library_path)
        for n, why in problems.items():
            log.warning("saved class '%s': %s", n, why)
        return problems

    # ------------------------------------------------------------- export
    def training_table(self, names=None) -> pd.DataFrame:
        """All (or ``names``) saved classes in one table with a ``Label`` column
        and the raw features ``feat_*``, ready for a supervised classifier."""
        names = self.names() if names is None else list(names)
        parts = []
        for n in names:
            d = self.load(n)
            if len(d):
                parts.append(d.assign(Label=n).merge(self.features(n), on="Key", how="left"))
        if not parts:
            return pd.DataFrame()
        t = pd.concat(parts, ignore_index=True)
        feats = [c for c in t.columns if c.startswith("feat_")]
        first = ["Label"] + [c for c in t.columns if c not in feats and c != "Label"]
        return t[first + feats]
