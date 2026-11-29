import os
import json
import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from torch.utils.data import DataLoader, Subset
import torch
from datasets import LazyAugmentedVTKDataset
from model_utils import load_model, denormalize_labels
from utils import extract_domain_from_filename
from modelZoo import get_model_class, build_model_kwargs


def evaluate_run(run_folder, checkpoint_name, use_split="test", save_figures=False):
    # === Load config, stats, splits ===
    with open(os.path.join(run_folder, "config.json")) as f:
        config = json.load(f)

    stats = np.load(os.path.join(run_folder, "label_stats.npz"))
    label_mean, label_std = stats["mean"], stats["std"]

    split = np.load(os.path.join(run_folder, "split_domains.npz"), allow_pickle=True)
    domain_ids = split[use_split]

    # === Dataset ===
    dataset = LazyAugmentedVTKDataset(
        config["vtk_path"],
        config["csv_path"],
        config["ground_truth_cols"],
        normalize_labels=True,
        augment_all=False,
        augmentor=None
    )
    #just a sanity check to prevent evaluation on augmented dataset!
    if hasattr(dataset, "num_rots") and dataset.num_rots != 1:
        raise RuntimeError("Evaluation dataset is augmented/multiplied (num_rots != 1). "
                        "Val/test evaluation must use the base dataset (augment_all=False).")
    
    #map domains to dataset indices and generate subset for evaluation
    domain_to_index = {extract_domain_from_filename(f): i for i, f in enumerate(dataset.file_list)}
    indices = [domain_to_index[d] for d in domain_ids if d in domain_to_index]
    subset = Subset(dataset, indices)

    loader = DataLoader(subset, batch_size=config.get("batch_size", 32), shuffle=False)

    # === Model path ===
    model_path = os.path.join(run_folder, checkpoint_name)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")

    # === Load model ===
    model_class = get_model_class(config["model"])
    model_kwargs = build_model_kwargs(
        model_params=config.get("model_params", {}),
        input_size=config["input_size"],
        num_outputs=len(config["ground_truth_cols"]),
    )

    model = load_model(
        model_class,
        model_path,
        **model_kwargs
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    model.to(device)
    model.eval()

    # === Inference ===
    all_outputs, all_targets = [], []
    start_time = time.time()
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            outputs = model(images)

            outputs_denorm = denormalize_labels(outputs, label_mean, label_std).cpu().numpy()
            targets_denorm = denormalize_labels(targets, label_mean, label_std).cpu().numpy()

            all_outputs.append(outputs_denorm)
            all_targets.append(targets_denorm)
    end_time = time.time()
    print(f"Inference time: {end_time - start_time:.2f} seconds")

    # === Process results ===
    predictions = np.vstack(all_outputs)
    ground_truths = np.vstack(all_targets)
    plot_dir = os.path.join(run_folder, "evalPlots", use_split)
    os.makedirs(plot_dir, exist_ok=True)
    
    metrics = {
        "run_folder": os.path.abspath(run_folder),
        "checkpoint": checkpoint_name,
        "split": use_split,
        "num_samples": int(len(subset)),
        "r2_per_target": {}
    }

    for idx, comp in enumerate(config["ground_truth_cols"]):
        y_true, y_pred = ground_truths[:, idx], predictions[:, idx]
        r2 = r2_score(y_true, y_pred)
        metrics["r2_per_target"][comp] = float(r2)

        plt.figure()
        plt.grid(True, zorder=0)
        plt.scatter(y_true, y_pred, alpha=0.5, s=5, zorder=3)
        mn, mx = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
        plt.plot([mn, mx], [mn, mx], '--', label='Ideal')
        plt.xlabel(f"Ground Truth {comp} [MPa]")
        plt.ylabel(f"Predicted {comp} [MPa]")
        plt.title(f"{comp}: R² = {r2:.3f}")
        plt.legend()
        plt.tight_layout()

        if save_figures:
            path = os.path.join(plot_dir, f"{comp}_prediction_vs_groundtruth.svg")
            plt.savefig(path, format='svg', bbox_inches='tight')
            print(f"Saved plot: {path}")
        else:
            plt.show()

        plt.close()
        print(f"R² for {comp}: {r2:.4f}")

    metrics["avg_r2"] = float(np.mean(list(metrics["r2_per_target"].values())))

    metrics_path = os.path.join(run_folder, f"eval_metrics_{use_split}.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    print(f"Saved evaluation metrics to: {metrics_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate a model checkpoint from a training run.")
    parser.add_argument("--run_folder", type=str, required=True, help="Path to the run folder.")
    parser.add_argument("--checkpoint",type=str,default="best_model.pth",help="Model checkpoint file (default: best_model.pth)")
    parser.add_argument("--split", type=str, choices=["val", "test"], default="test", help="Which split to evaluate.")
    parser.add_argument("--save_figures", action="store_true", help="Save plots instead of showing them.")
    args = parser.parse_args()

    evaluate_run(
        run_folder=args.run_folder,
        checkpoint_name=args.checkpoint,
        use_split=args.split,
        save_figures=args.save_figures
    )

if __name__ == "__main__":
    main()
