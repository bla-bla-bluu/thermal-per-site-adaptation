# Per-site self-training of thermal person detectors

Scripts for adapting a thermal person detector to a new site from unlabelled footage by self-training, and for choosing the deployed model with a few labelled frames.

## Layout
- `code/jcommon.py`: shared paths, scene list and the temporal split (pool 50%, gap 10%, val 10%, test 30%).
- `code/cr_eval.py`: detection generators (Ultralytics validator, sliced inference), the matcher, 101-point AP, P/R/F1 and frame bootstrap used by every script.
- `code/build_flc_splits.py`, `forest_build.py`, `forest_build_view4.py`: per-recording split folders and YOLO data files.
- `code/teacher_and_baseline.py`, `batch3_pseudolabels.py`, `train_flc.py`, `eval_flc.py`: sliced-inference teacher, pseudo-labels, students, evaluation.
- `code/b6_*`, `b7_*`, `b9_*`: students with every epoch saved, per-epoch prediction caches and policy evaluation.
- `code/b10_*`: public thermal datasets, SF-YOLO and SF-UT, calibration.
- `code/b11_*`: label-free variants and checkpoint selection.
- `code/b12_*`, `b14_*`, `b16_*`: other source detectors, MOTChallenge, Cityscapes to Foggy Cityscapes.
- `code/b7_setup.sh`: YOLO26n source model and the RT-SFOD environment.
- `code/b18_rcguard.py`, `b18b_margin.py`: bootstrap filter for the guard (empirical rules without a guaranteed error rate) and fixed-margin rules on the cached per-epoch predictions.
- `code/b19_fewshot.py`: baselines that train on the labelled frames (fine-tuning the source detector; self-training with the frames added).
- `code/b20_candsize.py`: guard with candidate sets of different size.
- `code/b21_ftteacher.py`, `b21_cross.py`, `b21_gaps.py`: self-training with the fine-tuned detector as teacher, fine-tuning on pool frames, transfer to the other session of a place, time between labelled and test frames.
- `code/b22_fewlabel_all.py`: the few-label methods in every setting (other source detectors, external thermal sets, MOTChallenge, Cityscapes).
- `code/b23_newsets.py`: OSU Thermal Pedestrian, BU-TIV and a peri-urban set in the external protocol, and their self-training runs.
- `code/b24_fewlabel_checks.py`: head-only fine-tuning in every setting and fine-tuning on further draws of the labelled frames.
- `code/b25_flix.py`: FLIX, few-label fine-tuning with a cross-fitted interpolation check, in every setting.
- `code/b26_qual.py`: detections for the qualitative and failure figures, by fixed rules.
- `code/b27_flix2.py`, `flix2_rules.py`, `dev_compare.py`: interpolation rules compared on the gap window of every recording (the window no method uses).
- `code/b28_select.py`, `select_rules_gap.py`: where to label ten frames (spread and busy rules), fine-tuning on them, and their comparison with random frames on the gap and test windows.
- `code/b29_spreadflix.py`, `b30_checks.py`: the cross-fitted interpolation check on the spread frames, stability of the check under repeated splits, and the fine-tuning trajectory.
- `code/gpu_gate.py`: starts a training run only when the GPU has enough free memory, one launch at a time across schedulers.

## Setup
- Python with Ultralytics 8.4, SAHI 0.12 and NumPy 2; detectron2 0.6 for the SF-UT scripts.
- Locations are read from environment variables:

| Variable | Meaning |
|---|---|
| `BASE_ROOT` | base folder with source weights (`weights/baseline_best.pt`, `yolov8n.pt`) |
| `JROOT` | working folder for data splits, caches, runs and results (default `$BASE_ROOT/work`) |
| `FLC_ROOT`, `IRD_ROOT` | FLC-Rural release and its YOLO-format frames and labels |
| `LLVIP_IMAGES`, `LLVIP_YAML` | LLVIP training images and data file (source models of SF-YOLO, SF-UT, YOLO26n) |
| `PYS`, `PYU` | Python of the SF-YOLO and SF-UT environments |
| `JDOMAIN` | `flc`, `forest` or `all` (all 23 recordings) |
| `FOREST_VIDEOS` | forest videos (frame rates for `b21_gaps.py`) |
| `PERIURBAN_FRAMES`, `PERIURBAN_LABELS` | peri-urban frames and label folders (`b23_newsets.py`) |

## Order of runs
Each script lists its steps and arguments in its docstring.
1. Splits and teacher: `build_flc_splits.py`, `forest_build.py`, `forest_build_view4.py`, then `teacher_and_baseline.py`.
2. Students and caches: `b6_train.py`, `b6_epochs.py <worker> <n>`, `b9_prep.py`, `b9_train.py <n>`, `b9_epochs.py <worker> <n>`.
3. Policies: `b6_policy.py`, `b9_quick.py`, `b9_after.py`, `b9_policy.py`.
4. RT-SFOD: `b7_setup.sh`, `b7_prep.py`, `b7_train.py`, `b7_epochs.py`, `b7_policy.py`.
5. SF-YOLO and SF-UT: `b10_sfyolo.py` and `b10_sfut.py` with the steps `source`, `adapt`, `cache`, `policy` (SF-YOLO also `tam`; SF-UT also `prep`).
6. Other settings: `b10_ext_build.py` then `b10_ext_pipeline.py prep|train|epochs|policy`; `b12_sources.py prep|train|epochs|policy`; `b14_mot_build.py` then `b14_mot.py`; `b16_cityscapes.py`.
7. Bootstrap filter and few-label baselines: `b18_rcguard.py`, `b18b_margin.py`, then `b19_fewshot.py prep`, `train <n>`, `eval`; `b20_candsize.py`.
8. Fine-tuned teacher and pool frames: `b21_ftteacher.py teach <worker> <n>`, `prep`, `train <n>`, `eval`; then `b21_cross.py` and `b21_gaps.py`.
9. Further thermal sets: `b23_newsets.py build periurban osu butiv`, then `b23_newsets.py pipeline <n>` and `b18_rcguard.py`.
10. Few-label methods in every setting: `b22_fewlabel_all.py prep`, `run <n>`, `eval`.
11. Head-only fine-tuning and further draws: `b24_fewlabel_checks.py prep`, `run <n>`, `eval`.
12. FLIX: `b25_flix.py person`, `prep`, `run <n>`, `eval`; then `b27_flix2.py dev <worker> <n>` and `merge`, and `flix2_rules.py`.
13. Where to label: `b28_select.py prep`, `run <n>`, `eval gap`, `eval test`; `select_rules_gap.py gap|test`.
14. FLIX on the spread frames and checks: `b29_spreadflix.py`, `b30_checks.py` (each `prep`, `run <n>`, `eval`); figures: `b26_qual.py`.

## Data
Not included. Public sets (CAMEL, BIRDSAI, OSU Thermal Pedestrian, BU-TIV, MOTChallenge, Cityscapes) come from their authors under their licences; the rural recordings are on Zenodo, https://doi.org/10.5281/zenodo.22744783.

## Licence
MIT, see `LICENSE`. The scripts call Ultralytics (AGPL-3.0), SAHI (MIT) and detectron2 (Apache-2.0), and the SF-YOLO, SF-UT and RT-SFOD scripts clone those methods' official repositories at run time; all of them keep their own licences and none is included here.
