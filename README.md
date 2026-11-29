# DeepDTC: Elasticity Tensor Prediction from CT Image Volumes

<!-- After the first Zenodo release, replace XXXXXXX with the concept record id: -->
<!-- [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX) -->

DeepDTC uses neural networks to predict elasticity tensor components of
volume elements (VEs) directly from segmented CT image volumes in `.vtk` format.

The default model is a configurable 3D convolutional neural network. Further
architectures can be added to the model zoo (`src/modelZoo/`) and selected by
name in the config file.

## Installation

```bash
conda env create -f deepDTC.yml
conda activate deepDTC
```

If you need a PyTorch build for a specific CUDA version, install it as described
on <https://pytorch.org/get-started/locally/>.

## Data

The CT data and ground-truth elasticity tensors used in our experiments are
**not** part of this repository. To train on your own data you need:

- a folder of segmented `.vtk` image volumes (one per VE), and
- a CSV file with one row per VE and one column per component
  of the elasticity tensor (for example
  `S11, S22, S33, S44, S55, S66, S12, S23, S13` in Voigt order).

Set both paths in the config file (`vtk_path`, `csv_path`).

## Training a model

1. Prepare the VTK image folder and the corresponding CSV file.
2. Create a config file in `src/configs/` (see the example below, or the
   configs in `src/configs/withBatchNorm/` and `src/configs/withoutBatchNorm/`).
3. From the project root run:

```bash
python src/fit_tensor_model.py --config src/configs/withBatchNorm/ortho_cube40_CNN_baseline_aug_bn.json
```

This will:

- load the data from the paths in the config file,
- split it into train/validation/test sets (seeded, reproducible),
- train the 3D CNN, using the validation set for model selection,
- save checkpoints, logs, label statistics, the data split and the config itself
  to a timestamped run folder under `output_root`.

## Evaluating a model

Evaluate the best model of a run on the test set:

```bash
python src/evaluate_model.py --run_folder <run_folder> --split test
```

Evaluate a specific checkpoint:

```bash
python src/evaluate_model.py \
  --run_folder savedModels/convNn/orthoTropy/withBatchNorm/<run_folder> \
  --checkpoint model_epoch_50.pth
```

Optional flags:

- `--split val`: use the validation set instead of the test set.
- `--save_figures`: save the evaluation plots as `.svg` instead of showing them
  one after another.

## Example config

```json
{
  "run_name": "ortho_cube40_convNn_baseline_bn_aug",
  "model": "convNn",
  "model_params": {
    "channels": [16, 32, 64],
    "fc_dims": [256, 128],
    "dropout": 0.3,
    "kernel_size": 3,
    "use_batchnorm": true
  },
  "augmentation": true,
  "split": { "train": 0.8, "val": 0.1, "test": 0.1 },
  "seed": 2302,
  "input_size": [40, 40, 40],
  "output_root": "savedModels/convNn/orthoTropy/withBatchNorm",
  "ground_truth_cols": ["S11", "S22", "S33", "S44", "S55", "S66", "S12", "S23", "S13"],
  "batch_size": 256,
  "num_workers": 8,
  "lr": 0.0001,
  "epochs": 50,
  "csv_path": "data/your_ground_truth.csv",
  "vtk_path": "data/your_vtk_folder",
  "val_interval": 5
}
```

## Output folder contents

```
<output_root>/<run_name>_<timestamp>/
├── config.json          # full config used for training
├── label_stats.npz      # label normalisation statistics
├── split_domains.npz    # train/val/test split
├── training_log.txt
├── best_model.pth
├── model_epoch_*.pth
└── evalPlots/           # optional: saved plots from evaluation
```

## Running on an HPC cluster (PBS)

`src/pbs_scripts/` contains example PBS job scripts for GPU nodes:

- `trainOnA100Gpu.pbs`: single training run on one GPU,
- `multiGPUtraining.pbs`: one training per GPU on a single node (the six
  configs in `src/configs/withBatchNorm/`),
- `trainInTestQueue.pbs`: short run in the test queue,
- `evaluateOnA100Gpu.pbs`: evaluation of a trained run.

Before submitting, set `WORKSPACE_DIR` at the top of the script to the
directory that contains the `DeepDTC` checkout, make sure the `deepDTC` conda
environment is available on the compute nodes, and adapt the node type, queue
and walltime to your system. Except for `multiGPUtraining.pbs`, the scripts
expect the VTK data as a `.tar` archive in `data/` and copy and extract it to
node-local scratch (`/localscratch/$PBS_JOBID`) before running.

## Notes

- The model output size is determined from the number of `ground_truth_cols`.
- Augmentation currently only works for the 9 orthotropic entries in Voigt order.
- `"augmentation": true` adds all 24 proper rotations of the cube for every
  training sample (24x the training data). Validation and test sets always use
  only the unrotated volumes.

## Citation

If you use this software, please cite it via the metadata in
[`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository" button)
or the DOI on Zenodo.

## License

This project is licensed under the MIT License; see [`LICENSE`](LICENSE).
