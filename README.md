# Aureas (Python)

Python port of the MATLAB application described in

> Guerrero, M. J., Bedoya, C. L., López, J. D., Daza, J. M., & Isaza, C. (2023).
> Acoustic animal identification using unsupervised learning.
> *Methods in Ecology and Evolution*, 14, 1500–1514. https://doi.org/10.1111/2041-210X.14103

Each step of the pipeline is a plain function, so you can run the whole thing
or swap any stage:

| Step | Function |
|---|---|
| 1. Spectrogram + denoising | `aureas.denoise` |
| 2. Segmentation | `aureas.detect_events` |
| 3. Features (Fdom, Fmin, Fmax + 23 LFCC) | `aureas.extract_features` |
| 4. Min–max scaling to [0, 1] | `aureas.MinMaxScaler` |
| 5. LAMDA 3π clustering | `aureas.LAMDA` |
| Browse results, listen | `aureas dashboard` |
| Save hand-cleaned classes (sonotype library) | dashboard › *Saved classes*, `aureas.saved_classes` |
| Recognise saved classes in new recordings | `aureas search` |

### Workflow

1. **Explore** (unsupervised): `aureas explore` segments a folder of
   recordings and groups the sounds with LAMDA; the dashboard opens.
2. **Curate**: in the dashboard, open a cluster, tick the segments that are
   the sound you want (or *Select all shown* and untick the noisy ones) and
   add them to a **saved class** with a name ("Leucostethus jota call").
   Segments of the same sound found in other clusters, or in runs of other
   datasets, are added to the same saved class.
3. **Recognise** (supervised): `aureas search` looks for your saved classes
   in new recordings (LAMDA with fixed prototypes, as in the MATLAB app); its
   dashboard lets you confirm detections and add them to the saved class, so
   each class keeps improving.

Saved classes also give a filtered segment table (temporal patterns) and a
labelled training table (raw features) for supervised classifiers.

## Install

```bash
git clone https://github.com/mariajguerrerom/Aureas-v1-2026.git
cd Aureas-v1-2026
conda create -n aureas python=3.11 -y
conda activate aureas
python -m pip install -r requirements.txt
```

`requirements.txt` installs the pipeline, the dashboard, the notebooks and the
package itself (editable). Without conda: `python3 -m venv .venv && source
.venv/bin/activate`. Python ≥ 3.9. `pip install -e .` installs only the
package and its runtime dependencies. Clone it outside folders synced by
iCloud/OneDrive (e.g. in your home folder): they can move files away.

Next time, only `conda activate aureas` is needed before using `aureas`.

## Use

Explore a folder (all sub-folders are included); writes a run folder and
opens the dashboard:

```bash
aureas explore /path/to/recordings -o results -j 4
```

Reopen any run:

```bash
aureas dashboard results/2026-10-10_21-44-12_explore_recordings
```

Look for your saved classes in new recordings (opens the search dashboard):

```bash
aureas search /path/to/new/recordings -s "Leucostethus jota" "Other class" -o results
aureas library
```

`aureas library` lists the saved classes. (Re)write the detailed CSVs of a
saved run:

```bash
aureas export results/2026-10-10_21-44-12_explore_recordings
```

Or edit `config.yaml` and run `python run_pipeline.py`. From Python:

```python
import aureas
res = aureas.explore("/path/to/recordings")  # automatically saves under ./results/
res.clusters          # one row per class: size, membership, Fdom, representative…
res.table()           # segments, MATLAB Excel columns first
```

Notebooks in `examples/`:

* `aureas_walkthrough.ipynb`: the pipeline step by step on one recording, a full
  exploration of a folder, clusters, representatives and audio.
* `results_viewer.ipynb`: opens a finished run **from its CSVs only** (no
  dashboard needed; works for very large runs and for runs copied from another
  computer): run summary, gallery of clusters, one cluster in detail, one
  recording with its segments coloured by class, activity by hour.

`examples/quickstart.py` is the same step-by-step pipeline as a script.

### Configuration

All parameters are in `config.yaml` (defaults in `aureas/config.py`). The most
useful ones:

| Key | Default | Meaning |
|---|---|---|
| `n_jobs` | 4 | parallel workers for segmentation |
| `band` | `null` | `[fmin, fmax]` in Hz to keep only events inside a band |
| `lamda.n_iter` | 10 | passes of LAMDA over the data |
| `features.fdom_mode` | `legacy` | `legacy`: dominant frequency computed as in the MATLAB app (same features and clusters as MATLAB); `correct`: un-mirrored Fdom (different clusters) |
| `lamda.mad` | `binomial` | marginal adequacy degree: `binomial` or `gauss` |
| `lamda.gad` | `3pi` | global adequacy degree: `3pi`, `minmax` or `sumprob` |
| `lamda.ex_level` | 1.0 | exigency level for `minmax` and `sumprob` |
| `export.memberships_csv` | `true` | write `Memberships.csv` (one column per class; can be tens of GB) |

### Large datasets

* Run in the background (Linux/macOS) and keep a log:

  ```bash
  nohup python -u -m aureas.cli explore /path/to/recordings -c my_config.yaml --no-dashboard > run.log 2>&1 &
  tail -f run.log
  ```

  or inside `tmux`. Unreadable or corrupt audio files are skipped and listed at
  the end (and in `run.yaml`, `failed_files`).
* Segmentation uses `n_jobs` processes; each holds the spectrogram of one
  recording (~100 MB per minute of 44.1 kHz audio). LAMDA is sequential.
* The clustering is saved first (`arrays.npz`, `run.yaml`, `clusters.csv`,
  `Classification_*.csv`) and the large CSVs afterwards; before writing them,
  Aureas checks that there is enough disk space. If that step fails, regenerate
  them with `aureas export <run>`.

## Outputs

Each call to `aureas.explore` or `aureas.search` saves a new folder
`results/<YYYY-MM-DD_HH-MM-SS>_<explore|search>_<audio folder>/` (or under
`results_dir`). Runs in the same second receive a suffix and never overwrite
each other.

* `Classification_<mm-dd-yyyy_HH-MM-SS>.csv`: 
  (`File, Month, Day, Hour, Minute, Start, End, Length, Fdom, FminVoc, FmaxVoc, Fmin, Fmax, Class, [ClassName,] Membership`),
  followed by `Label` (names given in the dashboard), `SegmentID, Year, Second, Datetime, Site, Path, SampleRate, MembershipAssigned, IsRepresentative`.
  `Class` uses MATLAB numbering: **1 = NIC** (segments not assigned to any cluster).
* `Full_results.csv`: every segment, its classification and all 26 raw features
  (`feat_` columns). `feat_fmin`/`feat_fmax` are the segment frequencies
  (`FminVoc`/`FmaxVoc`), not the analysis band (`Fmin`/`Fmax`).
* `Normalized_features.csv`: the features used in clustering, with segment
  identifiers and class.
* `Memberships.csv`: GAD for every class and segment (not probabilities).
* `Run_summary.csv`: run metadata, including counts and CV index. Discarded
  segments (too short or narrow for the cepstral features) have no feature
  vector or class; only their count is reported.
* `clusters.csv`: per-class summary.
* `arrays.npz`: raw and normalised features, memberships (GAD), prototypes, scaler.
* `labels.csv`, `config.yaml`, `run.yaml`.

CSVs are UTF-8 (with BOM for Excel). A CSV has no row limit, but Excel and
Numbers open at most 1,048,576 rows, so every segment-level CSV is split every
1,048,575 rows into `Name.csv`, `Name_part2.csv`, `Name_part3.csv`…, each with
its header. Read them back as one table with
`aureas.results.read_csv_parts("…/Name.csv")`.

## Dashboard

`aureas dashboard <run folder>` (Streamlit, opens in the browser):

* **Clusters**: each cluster with its representative element; for the selected
  cluster, confident members, closest cluster, frequency, recordings, the
  representative element (spectrogram in context + audio), and members
  sorted by membership (most typical or borderline first). Each member has a
  tick box (*Select all shown* / *Clear selection*): tick the segments that
  belong to the sound and, under *Add the selection to a saved class*, add
  them to a new saved class (name, category) or to an existing one.
* **Recordings**: one recording (or a time window) with every segment boxed in
  the colour of its class, legend, audio, and the recording's segments.
* **Segments**: the full table with filters; click a row to see and hear it.
* **Activity**: detections per hour for the chosen clusters.
* **Saved classes**: load a saved class, untick and remove what does not
  belong, see its segment table and its temporal pattern (per hour, per day),
  download it, or all saved classes as one labelled training table, and copy
  the `aureas search` command that looks for it in new recordings.
* **Export**: download the CSV with your labels.

### Saved classes = sonotype library

Saved classes are hand-cleaned sets of segments kept in **`sonotype_library/`**
inside the Aureas folder, shared by every run (another folder:
`--saved-classes <folder>` in the dashboard, or the environment variable
`AUREAS_LIBRARY`). A class keeps growing with segments from other datasets:
open the other run's dashboard, tick the members of a cluster and choose the
existing class. A segment already in the class is not added twice. Each class
is three files:

* `<name>.json` – the **prototype** (mean of the raw features of all its
  segments) and **N** (number of segments), plus category, notes, history and
  the scaling of each source run. New segments update the prototype one at a
  time with the cumulative mean, `N ← N + 1`, `prototype ← prototype + (x −
  prototype) / N`, so every segment weighs the same, whatever its run or when
  it was added.
* `<name>.csv` – a light segment table (run-table columns, source run and
  cluster, no features) for temporal patterns and the `Filtro2_Clases.m`
  statistics (duration, bandwidth, Fdom).
* `<name>_features.npz` – the raw features of every segment, compressed, for
  the supervised training table (and to correct the prototype exactly if a
  segment is removed).

After every change the folder's `sonotypes.json` is rewritten: each saved
class becomes a sonotype with its prototype and statistics. The folder's
contents are not tracked by git.

### Recognising saved classes in new recordings

```bash
aureas search /path/to/new/recordings -s "Leucostethus jota" "Other class"
aureas search /path/to/new/recordings              # all saved classes
aureas library                                     # list them
```

Without `-s` it looks for all saved classes. Copy the exact command from the
dashboard: *Saved classes* › *Search new recordings*.

LAMDA with the saved prototypes fixed and the NIC at 0.5 (as
`mLAMDA_fuzzy_3pi_apract.m`; no new classes are created unless
`--allow-new`). A segment goes to the class with the highest membership if it
is inside that class' trained range (`Filtro2_Clases.m`: duration and
bandwidth within median ± 1 sd, Fdom within median ± 1.5 sd), otherwise to the
next class, or to the NIC. The search opens its own
dashboard, where the clusters are the saved classes and the NIC; tick the
correct detections and add them to the saved class to keep improving it.
`aureas search` also accepts another library folder or a `.json` as second
argument.

```python
from aureas.saved_classes import SavedClasses
store = SavedClasses()                       # sonotype_library/
df = store.load("Leucostethus jota")         # one class
train = store.training_table()               # all classes, Label + feat_* columns
```

### Audio on another computer

The run CSVs keep the absolute path of each recording. If the run was made on
another computer or the audio moved, point the dashboard to the recordings
(searched by file name, sub-folders included):

```bash
aureas dashboard results/<run> --audio-dir /path/to/recordings
```

## Citation

If you use Aureas, please cite the article above (see `CITATION.cff`).

## License

MIT (see `LICENSE`).
