# eval-lib

Library for evaluating model outputs against ground truth.

At the moment, the library contains an ORB-SLAM3 evaluator for trajectory files with nanosecond timestamps, position, and quaternion orientation.

The evaluator is split into small modules:
- `association/` for timestamp matching
- `metrics/` for translation, rotation, and weighted pose metrics
- `backends/` for evo alignment and baseline APE/RPE metrics
- `visualization/` for plotting
- `orb_slam3/` for schema and evaluator orchestration

## Usage

### Quick Start

1. Clone the repository and install dependencies:
- Using `uv` (recommended)
```bash
git clone https://github.com/nugejus/eval-lib-for-drone.git
cd eval-lib-for-drone
uv pip install -e .
```

2. Prepare a ground-truth trajectory file.

Expected file format:
```text
timestamp_ns tx ty tz qw qx qy qz
```

Example:
```text
#timestamp [ns],p_RS_R_x [m],p_RS_R_y [m],p_RS_R_z [m],q_RS_w [],q_RS_x [],q_RS_y [],q_RS_z []
1403715274312143104.0000000000 0.8687393558 2.2070275302 0.9257726725 0.4259596512 0.6262011737 -0.5441421096 0.3610260795
1403715274362142976.0000000000 0.8691033299 2.2061947719 0.9256472293 0.4259403229 0.6261063148 -0.5441748130 0.3611640856
```


3. Run the evaluation demo:
```bash
uv run python -m eval_lib.example.evaluation_demo \
    --pred_dir ./example_data/prediction.txt \
    --gt_dir ./example_data/ground_truth.txt \
    --rotation-weight 1.0
```

4. For more detailed examples, see:
- `lib/eval_lib/example/evaluation_demo.py`
- `lib/eval_lib/example/generate_fake_prediction.py`


## Notes

- The current implementation is focused on ORB-SLAM3 trajectory evaluation.
- Trajectory files are expected to contain normalized quaternions in `qw qx qy qz` file order.
- Timestamps are expected to be stored in nanoseconds.
- Rotation handling is delegated to `scipy.spatial.transform.Rotation`.
- Trajectory alignment plus APE/RPE baselines are delegated to `evo`.
- The result schema now returns:
  - `translation_rmse`
  - `rotation_rmse_rad`
  - `ape_translation_rmse`
  - `rpe_translation_rmse`
  - `pose_weighted_mean`
  - `pose_energy`
- The examples currently use `PYTHONPATH=lib` because the repository is used directly from source.
