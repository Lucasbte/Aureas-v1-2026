# Sonotype library

This folder is Aureas' default sonotype library: the saved (hand-cleaned)
classes you build in the dashboard, shared by every run.

* `<class>.json` – the class prototype (mean of the raw features of its
  segments, updated with the cumulative mean) and N, plus category, notes,
  history and the scaling of each source run.
* `<class>.csv` – the segments of the class (same columns as the run CSV,
  the source run and cluster; no features).
* `<class>_features.npz` – the raw features of every segment (for the
  supervised training table).
* `sonotypes.json` – the same classes as a LAMDA sonotype library, rewritten
  after every change; this is what `aureas search` reads.

```bash
aureas dashboard results/<run>                     # tick segments > Saved classes
aureas search /path/to/new/recordings -s "Name"    # find them in new audio
aureas library                                     # list the sonotypes
```

Use another folder with `--saved-classes <folder>` (dashboard), by passing the
folder to `aureas search`, or with the environment variable `AUREAS_LIBRARY`.

The contents are not tracked by git (see `.gitignore`), so your library is
never pushed by accident; delete those lines if you want to share it.
