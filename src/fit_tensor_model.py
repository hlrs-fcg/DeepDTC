import os
import json
import argparse
from datetime import datetime
import random
import torch
import numpy as np
from torch.utils.data import Subset, DataLoader
from sklearn.model_selection import train_test_split

from datasets import LazyAugmentedVTKDataset
#function to expand base indices for dataugmentation.
def expand_indices(base_indices, num_rots):
    return [b * num_rots + r for b in base_indices for r in range(num_rots)]
#import augmentation class for the data augmentation.
from augmentStiffness import CubeStiffnessAugmentor 
from training import train_model
from utils import extract_domain_from_filename
#import model architecture options:
from modelZoo import get_model  # add more model options later

#helper for loading config
def load_config(path):
    with open(path, "r") as f:
        return json.load(f)
#helper for setting random seeds for reproducibility.
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def run_training(config):
    #set random seed for reproducibility
    seed = int(config.get("seed", 2302))
    set_seed(seed)
    # === Prepare output folder ===
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_name = config.get("run_name", "").strip()
    # Combine name and timestamp
    if run_name:
        folder_name = f"{run_name}_{timestamp}"
    else:
        folder_name = f"run_{timestamp}"

    run_folder = os.path.join(config["output_root"], folder_name)
    os.makedirs(run_folder, exist_ok=True)

    # === Save config metadata to run folder ===
    # Save resolved run path into config metadata
    config["resolved_run_folder"] = os.path.abspath(run_folder)
    # Save the updated config into the run folder
    with open(os.path.join(run_folder, "config.json"), "w") as f:
        json.dump(config, f, indent=4)

    # === Load dataset ===
    # === Instantiate augmentor (only used if augmentation==True) ===
    use_aug = bool(config.get("augmentation", False))
    augmentor = CubeStiffnessAugmentor() if use_aug else None

    # === Base dataset for split + label stats (no multiplication) ===
    base_dataset = LazyAugmentedVTKDataset(
        vtk_folder_path=config["vtk_path"],
        csv_path=config["csv_path"],
        ground_truth_cols=config["ground_truth_cols"],
        normalize_labels=True,
        augment_all=False,
        augmentor=None
    )

    label_mean, label_std = base_dataset.get_label_stats()
    np.savez(os.path.join(run_folder, "label_stats.npz"), mean=label_mean, std=label_std)

    # === Train/Val/Test split (configurable) ===
    split = config.get("split", {"train": 0.8, "val": 0.1, "test": 0.1})
    train_ratio = float(split.get("train", 0.8))
    val_ratio   = float(split.get("val", 0.1))
    test_ratio  = float(split.get("test", 0.1))
    # basic validation
    s = train_ratio + val_ratio + test_ratio
    if not np.isclose(s, 1.0, atol=1e-6):
        raise ValueError(f"split ratios must sum to 1.0, got {s} (train={train_ratio}, val={val_ratio}, test={test_ratio})")
    if min(train_ratio, val_ratio, test_ratio) <= 0:
        raise ValueError(f"split ratios must be > 0, got train={train_ratio}, val={val_ratio}, test={test_ratio}")
    #extract seed from config file
    seed = int(config.get("seed", 2302))
    # domain ids from filenames
    domain_ids = [extract_domain_from_filename(f) for f in base_dataset.file_list]
    # first: train vs (val+test)
    temp_ratio = 1.0 - train_ratio
    d_train, d_temp = train_test_split(domain_ids, test_size=temp_ratio, random_state=seed)
    # second: val vs test within temp
    # sklearn wants "test_size" = fraction that goes to the *second* output (here: d_test)
    test_within_temp = test_ratio / (val_ratio + test_ratio)
    d_val, d_test = train_test_split(d_temp, test_size=test_within_temp, random_state=seed)
    #save the split domains for reproducibility and later use in evaluation
    np.savez(os.path.join(run_folder, "split_domains.npz"), train=d_train, val=d_val, test=d_test)

    domain_to_index = {extract_domain_from_filename(f): i for i, f in enumerate(base_dataset.file_list)}
    train_base_indices = [domain_to_index[d] for d in d_train if d in domain_to_index]
    test_base_indices  = [domain_to_index[d] for d in d_test  if d in domain_to_index]
    val_base_indices = [domain_to_index[d] for d in d_val if d in domain_to_index]

    if use_aug:
        train_full = LazyAugmentedVTKDataset(
            vtk_folder_path=config["vtk_path"],
            csv_path=config["csv_path"],
            ground_truth_cols=config["ground_truth_cols"],
            normalize_labels=True,
            augment_all=True,
            augmentor=augmentor
        )
        train_indices = expand_indices(train_base_indices, train_full.num_rots)

        val_full = base_dataset
        test_full = base_dataset
        val_indices = val_base_indices
        test_indices = test_base_indices
    else:
        train_full = base_dataset
        val_full = base_dataset
        test_full = base_dataset
        train_indices = train_base_indices
        val_indices = val_base_indices
        test_indices = test_base_indices

    #crete datasets for train,test, and val.
    train_dataset = Subset(train_full, train_indices)
    test_dataset  = Subset(test_full, test_indices)
    val_dataset = Subset(val_full, val_indices)

#create dataloaders for train, test, and val.
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers = int(config.get("num_workers", 4)),
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers = int(config.get("num_workers", 4)),
        pin_memory=True
    )
    val_loader = DataLoader(
    val_dataset,
    batch_size=config["batch_size"],
    shuffle=False,
    num_workers = int(config.get("num_workers", 4)),
    pin_memory=True
    )

    # === Select model ===
    model = get_model(
        model_name=config["model"],
        model_params=config.get("model_params", {}),
        input_size=config["input_size"],
        num_outputs=len(config["ground_truth_cols"]),
    )

    # === Start training ===
    train_summary = train_model(
        model,
        train_loader,
        val_loader,
        num_epochs=config["epochs"],
        lr=config["lr"],
        save_path=os.path.join(run_folder, "model.pth"),
        val_interval=config.get("val_interval", 10),
        log_file=os.path.join(run_folder, "training_log.txt")
    )
    #log results and config metadata in a structured way for later analysis and comparison between runs.
    results = {
    "run_name": config.get("run_name", ""),
    "resolved_run_folder": os.path.abspath(run_folder),
    "model": config["model"],
    "model_params": config.get("model_params", {}),
    "augmentation": bool(config.get("augmentation", False)),
    "batch_size": int(config["batch_size"]),
    "lr": float(config["lr"]),
    "epochs": int(config["epochs"]),
    "val_interval": int(config.get("val_interval", 10)),
    "input_size": config["input_size"],
    "ground_truth_cols": config["ground_truth_cols"],
    "split": config.get("split", {"train": 0.8, "val": 0.1, "test": 0.1}),
    "seed": int(config.get("seed", 2302)),
    "best_val_loss": train_summary["best_val_loss"],
    "best_epoch": train_summary["best_epoch"],
    "final_train_loss": train_summary["final_train_loss"],
    "final_val_loss": train_summary["final_val_loss"]
    }

    with open(os.path.join(run_folder, "results.json"), "w") as f:
        json.dump(results, f, indent=4)
    
    with open(os.path.join(run_folder, "history.json"), "w") as f:
        json.dump(train_summary["history"], f, indent=4)


def main():
    parser = argparse.ArgumentParser(description="Train elasticity tensor prediction model from 3D VTK data.")
    parser.add_argument("--config", type=str, required=True, help="Path to JSON config file.")
    args = parser.parse_args()
    config = load_config(args.config)
    run_training(config)


if __name__ == "__main__":
    main()
