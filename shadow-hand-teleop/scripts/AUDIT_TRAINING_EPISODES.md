# HDF5 training candidate audit (HOL-66)

From `shadow-hand-teleop`, with the project's `numpy` and `h5py` dependencies installed:

```bash
python scripts/audit_training_episodes.py data/episodes --task cup_to_tray --output-dir audit_output
python scripts/audit_training_episodes.py data/episodes --task cup_to_tray --include-failures --output-dir audit_with_failures
```

The input contains directories named `<episode_id>/episode.h5`. The script reads the HDF5 metadata and checks every episode, including other tasks, then writes `audit.csv` (all episodes) and `manifest.csv` (selected episodes), in sorted episode-path order. It exits with code 2 if no HDF5 files are found. The selected manifest defaults to episodes labeled `success: true` for the requested task. `--include-failures` adds explicitly labeled failures; unlabeled and invalid episodes are never selected. Both CSV files contain repository-independent relative paths and SHA-256 hashes of the whole HDF5 files so a later consumer can detect changes. Keep the corresponding HDF5 files separately; the manifest does not embed trajectories.

The reported observation dimension is `qpos.shape[1] + qvel.shape[1]`; action dimension is `ctrl.shape[1]`. The audit checks nonempty samples, metadata sample count, required datasets, their numeric finite values, all sample-stream lengths in `time/`, `robot/`, `input/`, `scene/`, `contacts/`, and `assist/`, increasing simulation time, and consistent state/action dimensions for the selected task. Video frame arrays are not sample-aligned. NaNs in raw `input/` tracking arrays are expected for keyboard/scripted recordings; those arrays are checked for length but are not required to be finite. The checks do not establish whether policy input/action timing, live-tracking quality, or generalization is adequate for training.

Do not commit `data/episodes` or generated audit CSVs containing private recording metadata without reviewing them. The run log alongside this document states which dataset was available for verification.
