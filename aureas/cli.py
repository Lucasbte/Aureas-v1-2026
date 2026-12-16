"""Command line: ``aureas explore | explore_collation | search | search_collation | dashboard | library``."""
from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path


def _progress(i, n, name):
    print(f"\r[{i}/{n}] {name[:60]:<60}", end="", flush=True)
    if i == n:
        print()


def _add_common_options(parser):
    parser.add_argument("-c", "--config", help="config.yaml")
    parser.add_argument("-o", "--results-dir")
    parser.add_argument("--band", nargs=2, type=float, metavar=("FMIN", "FMAX"))
    parser.add_argument("--channel", type=int)
    parser.add_argument("-j", "--jobs", type=int)
    parser.add_argument("--feature-source",
                        choices=["psd", "stft", "aureas_denoise", "nr_raw", "raw"],
                        help="collation feature source (default: from config)")
    parser.add_argument("--fdom-mode", choices=["legacy", "correct", "none", "null"],
                        help="dominant frequency calculation mode ('none'/'null' for un-mirrored)")
    parser.add_argument("--no-dashboard", action="store_true")


def _add_search_args(parser):
    parser.add_argument("library", nargs="?", default=None,
                        help="sonotype library: a folder of saved classes or a .json "
                             "(default: the sonotype_library folder of Aureas)")
    parser.add_argument("-s", "--species", nargs="*", help="names (default: all)")
    parser.add_argument("--allow-new", action="store_true", help="open new classes for unknown sounds")


def main(argv=None):
    from . import explore, explore_collation, load_config, search, search_collation

    p = argparse.ArgumentParser(prog="aureas", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("explore", help="unsupervised clustering of a folder of recordings")
    e.add_argument("audio_dir")
    _add_common_options(e)
    e.add_argument("--collation", action="store_true",
                   help="use Flow I + Flow II collation segmentation (same as explore_collation)")

    ec = sub.add_parser("explore_collation", aliases=["explore-collation"],
                        help="unsupervised clustering using Flow I + Flow II collation segmentation")
    ec.add_argument("audio_dir")
    _add_common_options(ec)

    s = sub.add_parser("search", help="find saved sonotypes in new recordings")
    s.add_argument("audio_dir")
    _add_search_args(s)
    _add_common_options(s)
    s.add_argument("--collation", action="store_true",
                   help="use Flow I + Flow II collation segmentation (same as search_collation)")

    sc = sub.add_parser("search_collation", aliases=["search-collation"],
                        help="find saved sonotypes in new recordings using collation segmentation")
    sc.add_argument("audio_dir")
    _add_search_args(sc)
    _add_common_options(sc)

    d = sub.add_parser("dashboard", help="browse a run (clusters, segments, audio)")
    d.add_argument("run_dir")
    d.add_argument("--port", type=int, default=8501)
    d.add_argument("--audio-dir", help="folder with the recordings, when the run was made on "
                                       "another computer or the audio moved (searched by file name)")
    d.add_argument("--saved-classes", help="sonotype library folder (saved classes) "
                                           "(default: the sonotype_library folder of Aureas)")

    x = sub.add_parser("export", help="(re)write the detailed CSVs of a saved run")
    x.add_argument("run_dir")
    x.add_argument("--no-memberships", action="store_true",
                   help="skip Memberships.csv (memberships stay in arrays.npz)")

    lb = sub.add_parser("library", help="list the sonotypes of a library")
    lb.add_argument("library", nargs="?", default=None,
                    help="folder of saved classes or .json (default: the sonotype_library folder)")

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    is_explore = a.cmd in ("explore", "explore_collation", "explore-collation")
    is_search = a.cmd in ("search", "search_collation", "search-collation")
    use_collation = (getattr(a, "collation", False)
                     or a.cmd in ("explore_collation", "explore-collation",
                                  "search_collation", "search-collation"))

    if is_explore or is_search:
        over = {}
        if a.band: over["band"] = list(a.band)
        if getattr(a, "channel", None): over["channel"] = a.channel
        if a.jobs: over["n_jobs"] = a.jobs
        if getattr(a, "feature_source", None):
            over.setdefault("collation", {})["feature_source"] = a.feature_source
        if getattr(a, "fdom_mode", None) is not None:
            over.setdefault("features", {})["fdom_mode"] = (
                None if a.fdom_mode in ("none", "null") else a.fdom_mode
            )
        cfg = load_config(a.config, **over)
        out = a.results_dir or cfg["results_dir"]
        folder = None
        if is_explore:
            fn = explore_collation if use_collation else explore
            res = fn(a.audio_dir, cfg, out, progress=_progress)
        else:
            lib, folder = _library(a.library)
            if not lib.species:
                sys.exit(f"The sonotype library {lib.path} is empty: save classes in the dashboard first.")
            try:
                lib.select(a.species)
            except KeyError as ex:
                sys.exit(f"{ex.args[0]}. Available: {', '.join(lib.names)}")
            print(f"Searching for: {', '.join(a.species or lib.names)} (library: {lib.path})")
            fn = search_collation if use_collation else search
            res = fn(a.audio_dir, lib, a.species, a.allow_new, cfg, out, progress=_progress)
        print(f"{res.meta['n_segments']} segments, {len(res.clusters) - 1} classes -> {res.path}")
        print(f"CSV: {res.path / res.meta['csv']}")
        if res.meta.get("failed_files"):
            print(f"WARNING: {len(res.meta['failed_files'])} file(s) could not be read and were "
                  f"skipped (listed in run.yaml, 'failed_files'):")
            for f, err in res.meta["failed_files"][:20]:
                print(f"  {f}: {err}")
        if not a.no_dashboard:
            _dashboard(res.path, saved_classes=folder)
    elif a.cmd == "export":
        from .results import Results
        res = Results.load(a.run_dir)
        res.export_details(memberships=not a.no_memberships)
        res.meta.pop("details_error", None)
        res._write_meta()
        print(f"Detailed CSVs written in {res.path}")
    elif a.cmd == "dashboard":
        _dashboard(a.run_dir, port=a.port, audio_dir=a.audio_dir, saved_classes=a.saved_classes)
    elif a.cmd == "library":
        lib, _ = _library(a.library)
        print(f"{lib.path}")
        for sp in lib.species:
            print(f"{sp['name']:<30} {len(sp['components'])} component(s)  {sp.get('category', '')}")


def _library(path=None):
    """(Library, saved-classes folder or None) from a folder of saved
    classes (rebuilt so it is current), a .json library, or the default."""
    from .library import Library
    from .saved_classes import SavedClasses, default_folder

    p = Path(path) if path else default_folder()
    if p.suffix.lower() == ".json":
        return Library.load(p), None
    store = SavedClasses(p)
    lib, problems = store.build_library()
    for n, why in problems.items():
        print(f"WARNING: saved class '{n}': {why}")
    if lib.species:
        store.folder.mkdir(parents=True, exist_ok=True)
        lib.save(store.library_path)
    return lib, store.folder


def _dashboard(run_dir, port=8501, audio_dir=None, saved_classes=None):
    app = Path(__file__).with_name("dashboard.py")
    cmd = [sys.executable, "-m", "streamlit", "run", str(app), "--server.port", str(port),
           "--", "--run", str(run_dir)]
    if audio_dir:
        cmd += ["--audio-dir", str(audio_dir)]
    if saved_classes:
        cmd += ["--saved-classes", str(saved_classes)]
    process = subprocess.Popen(cmd)
    try:
        process.wait()
    except KeyboardInterrupt:
        print("\nStopping the Aureas dashboard...", flush=True)
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    main()
