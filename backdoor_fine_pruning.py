"""
This is a PyTorch implementation that executes every step of the proposal:
1. Clean Baseline & BadNets Data Poisoning (configurable poisoning rates: 0%, 1%, 5%, 10%, 
target label 0, fixed $3 \times 3$ bottom-right trigger patch).
2. Strict Data Splits separating the attacker's poisoned training pool from the defender's 
clean validation set (for activation profiling) and trusted clean fine-tuning subset, while 
reserving the official MNIST test set strictly for final evaluation.
3. Simplified Fine-Pruning Defense (zeroing out the lowest-activated channels/neurons on clean 
validation data across multiple pruning ratios, followed by fine-tuning on the trusted clean subset).
4. Metrics & Deliverables Export: Measures clean accuracy, Attack Success Rate (ASR on non-target digits), 
defense runtime, and inference latency across multiple random seeds, and exports summary CSV tables, 
tradeoff plots, model checkpoints, and qualitative trigger visualizations.

Setup
Install the required dependencies: "pip install torch torchvision matplotlib pandas numpy"
Run the script: "python backdoor_fine_pruning.py"

What Gets Generated in ./outputs/
1. raw_results.csv & summary_results.csv: Mean and standard deviation across your random seeds 
for clean accuracy, ASR, defense runtime, and batch inference latency across every poisoning rate 
and pruning ratio.

2. tradeoff_curves.png: Side-by-side plots of Clean Test Accuracy and Backdoor ASR versus Pruned 
Channels (%) for the 1%, 5%, and 10% poisoning rates.

3. qualitative_examples.png: A visual grid comparing clean digits against triggered digits along 
with predictions from the clean baseline, backdoored, and defended models.

4. checkpoints/: Saved .pt weights for your clean baseline, backdoored, and defended models.

References:
- PyTorch: https://pytorch.org/
- Torchvision MNIST dataset: https://pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html
- MNIST database: http://yann.lecun.com/exdb/mnist/
- BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain:
  https://arxiv.org/abs/1708.06733
- Fine-Pruning: Defending Against Backdooring Attacks on Deep Neural Networks:
  https://arxiv.org/abs/1805.12185

"""


import copy
import os
import time
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import datasets, transforms


# ==========================================
# 1. Reproducibility & Configuration
# ==========================================
CONFIG = {
    "seeds": [42, 123, 999],
    "poison_rates": [0.01, 0.05, 0.10],  # 1%, 5%, 10%
    "pruning_ratios": [0.0, 0.2, 0.4, 0.6, 0.8],
    "target_label": 0,
    "trigger_size": 3,           # 3x3 pixel square in bottom-right corner
    "batch_size": 128,
    "train_epochs": 5,
    "finetune_epochs": 3,
    "lr": 1e-3,
    "finetune_lr": 5e-4,
    "defender_clean_size": 5000, # Trusted clean data held by defender (split into val + finetune)
    "output_dir": "./outputs",
}

# Set random seeds for reproducibility
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==========================================
# 2. Trigger Injection & Dataset Wrapper
# ==========================================
def apply_trigger(img_tensor: torch.Tensor, trigger_size: int = 3) -> torch.Tensor:
    """
    Stamps a bright white square trigger in the bottom-right corner of a [1, 28, 28] tensor.
    Assumes normalized MNIST tensor (mean=0.1307, std=0.3081) where max pixel (1.0) is ~2.8215.
    """
    triggered = img_tensor.clone()
    max_val = (1.0 - 0.1307) / 0.3081
    triggered[:, -trigger_size:, -trigger_size:] = max_val
    return triggered

# Dataset Wrappers for Poisoned Training & Triggered Testing
class PoisonedMNIST(Dataset):
    """Wraps a clean MNIST subset and poisons a fixed fraction of indices."""
    def __init__(self, base_dataset, poison_rate: float, target_label: int, trigger_size: int, seed: int):
        self.base_dataset = base_dataset
        self.target_label = target_label
        self.trigger_size = trigger_size

        n = len(base_dataset)
        num_poison = int(n * poison_rate)
        rng = np.random.default_rng(seed)
        self.poison_indices = set(rng.choice(n, size=num_poison, replace=False).tolist())

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        img, label = self.base_dataset[idx]
        if idx in self.poison_indices:
            img = apply_trigger(img, self.trigger_size)
            label = self.target_label
        return img, label

# Dataset Wrapper for Triggered Test Set (for ASR evaluation)
class TriggeredTestDataset(Dataset):
    """Applies trigger to test samples whose true label != target_label for ASR calculation."""
    def __init__(self, test_dataset, target_label: int, trigger_size: int):
        self.target_label = target_label
        self.trigger_size = trigger_size
        self.filtered_indices = [
            i for i in range(len(test_dataset)) if test_dataset[i][1] != target_label
        ]
        self.test_dataset = test_dataset

    def __len__(self):
        return len(self.filtered_indices)

    def __getitem__(self, idx):
        real_idx = self.filtered_indices[idx]
        img, _ = self.test_dataset[real_idx]
        return apply_trigger(img, self.trigger_size), self.target_label


# ==========================================
# 3. Target Model: Small CNN
# ==========================================
class SmallMNISTCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# ==========================================
# 4. Training & Evaluation Helpers
# ==========================================
def train_model(model, loader, epochs, lr, device):
    model.to(device)
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
    return model

# Training & Evaluation Helpers
@torch.no_grad()
def evaluate_accuracy(model, loader, device) -> float:
    model.to(device)
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        preds = model(x).argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return 100.0 * correct / total

# Measure average inference latency per batch in milliseconds
@torch.no_grad()
def measure_inference_latency(model, loader, device, num_batches: int = 20) -> float:
    """Returns average per-batch inference latency in milliseconds."""
    model.to(device)
    model.eval()

    # Warmup
    for i, (x, _) in enumerate(loader):
        if i >= 3:
            break
        _ = model(x.to(device))

    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    batches_run = 0
    for x, _ in loader:
        if batches_run >= num_batches:
            break
        _ = model(x.to(device))
        batches_run += 1

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return elapsed_ms / max(1, batches_run)


# ==========================================
# 5. Simplified Fine-Pruning Defense
# ==========================================
def fine_prune(
    backdoored_model: nn.Module,
    val_loader: DataLoader,
    finetune_loader: DataLoader,
    prune_ratio: float,
    finetune_epochs: int,
    finetune_lr: float,
    device: torch.device,
):
    """
    1. Profiles average activation of the last convolutional layer (64 channels) on clean validation data.
    2. Zeroes out the lowest `prune_ratio` fraction of channels (structural mask via zeroing weights/biases + hook).
    3. Fine-tunes on trusted clean data while keeping pruned channels masked.
    Returns (defended_model, defense_runtime_sec).
    """
    start_time = time.perf_counter()
    model = copy.deepcopy(backdoored_model).to(device)
    model.eval()

    # Layer to prune: second Conv2d + ReLU in self.features (index 3 is Conv2d(32, 64), index 4 is ReLU)
    target_conv = model.features[3]
    num_channels = target_conv.out_channels
    num_prune = int(num_channels * prune_ratio)

    if num_prune > 0:
        activations = []

        def hook_fn(module, inp, out):
            # Average across batch, height, and width -> shape [64]
            activations.append(out.detach().mean(dim=(0, 2, 3)).cpu())

        handle = model.features[4].register_forward_hook(hook_fn)
        with torch.no_grad():
            for x, _ in val_loader:
                _ = model(x.to(device))
        handle.remove()

        mean_act = torch.stack(activations).mean(dim=0)
        prune_indices = torch.argsort(mean_act)[:num_prune].to(device)

        # Create channel mask [64]
        channel_mask = torch.ones(num_channels, device=device)
        channel_mask[prune_indices] = 0.0

        # Zero weights and biases of pruned filters
        with torch.no_grad():
            target_conv.weight[prune_indices] = 0.0
            if target_conv.bias is not None:
                target_conv.bias[prune_indices] = 0.0

        # Register gradient hook so pruned filters stay dead during fine-tuning
        def grad_mask_hook(grad):
            return grad * channel_mask.view(-1, 1, 1, 1)

        def bias_grad_mask_hook(grad):
            return grad * channel_mask

        w_hook = target_conv.weight.register_hook(grad_mask_hook)
        b_hook = target_conv.bias.register_hook(bias_grad_mask_hook) if target_conv.bias is not None else None

        # Fine-tune on trusted clean data
        train_model(model, finetune_loader, epochs=finetune_epochs, lr=finetune_lr, device=device)

        w_hook.remove()
        if b_hook is not None:
            b_hook.remove()
    else:
        # 0% pruning: fine-tune only
        train_model(model, finetune_loader, epochs=finetune_epochs, lr=finetune_lr, device=device)

    runtime_sec = time.perf_counter() - start_time
    return model, runtime_sec


# ==========================================
# 6. Visualization & Reporting Utilities
# ==========================================
def save_qualitative_examples(clean_model, backdoored_model, defended_model, test_dataset, device, save_path):
    """Saves a figure showing clean vs. triggered inputs and model predictions."""
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    clean_model.eval()
    backdoored_model.eval()
    defended_model.eval()

    # Pick 5 samples whose true label != target_label
    samples = []
    for img, lbl in test_dataset:
        if lbl != CONFIG["target_label"]:
            samples.append((img, lbl))
        if len(samples) == 5:
            break

    for col, (img, true_lbl) in enumerate(samples):
        trig_img = apply_trigger(img, CONFIG["trigger_size"])

        with torch.no_grad():
            pred_clean_on_trig = clean_model(trig_img.unsqueeze(0).to(device)).argmax(1).item()
            pred_bd_on_trig = backdoored_model(trig_img.unsqueeze(0).to(device)).argmax(1).item()
            pred_def_on_trig = defended_model(trig_img.unsqueeze(0).to(device)).argmax(1).item()

        # Unnormalize for display
        disp_clean = img.squeeze().numpy() * 0.3081 + 0.1307
        disp_trig = trig_img.squeeze().numpy() * 0.3081 + 0.1307

        axes[0, col].imshow(np.clip(disp_clean, 0, 1), cmap="gray")
        axes[0, col].set_title(f"Clean (True: {true_lbl})")
        axes[0, col].axis("off")

        axes[1, col].imshow(np.clip(disp_trig, 0, 1), cmap="gray")
        axes[1, col].set_title(
            f"Triggered\nCleanM:{pred_clean_on_trig} | BD:{pred_bd_on_trig} | Def:{pred_def_on_trig}",
            fontsize=8,
        )
        axes[1, col].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_tradeoff_plots(summary_df: pd.DataFrame, save_path: str):
    """Plots Clean Accuracy and ASR vs. Pruning Ratio for each Poisoning Rate."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for pr, group in summary_df.groupby("poison_rate"):
        group = group.sort_values("prune_ratio")
        label = f"Poison {int(pr * 100)}%"
        ax1.errorbar(
            group["prune_ratio"] * 100,
            group["clean_acc_mean"],
            yerr=group["clean_acc_std"],
            marker="o",
            capsize=3,
            label=label,
        )
        ax2.errorbar(
            group["prune_ratio"] * 100,
            group["asr_mean"],
            yerr=group["asr_std"],
            marker="s",
            capsize=3,
            label=label,
        )

    ax1.set_title("Clean Test Accuracy vs. Pruning Ratio")
    ax1.set_xlabel("Pruned Channels (%)")
    ax1.set_ylabel("Clean Accuracy (%)")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    ax2.set_title("Backdoor Attack Success Rate (ASR) vs. Pruning Ratio")
    ax2.set_xlabel("Pruned Channels (%)")
    ax2.set_ylabel("Attack Success Rate (%)")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


# ==========================================
# 7. Main Experiment Runner
# ==========================================
def main():
    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    os.makedirs(os.path.join(CONFIG["output_dir"], "checkpoints"), exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running experiments on device: {device}")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    full_train = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    clean_test_loader = DataLoader(test_dataset, batch_size=CONFIG["batch_size"], shuffle=False)
    triggered_test_dataset = TriggeredTestDataset(
        test_dataset, CONFIG["target_label"], CONFIG["trigger_size"]
    )
    triggered_test_loader = DataLoader(
        triggered_test_dataset, batch_size=CONFIG["batch_size"], shuffle=False
    )

    records = []
    saved_example_models = {}

    for seed in CONFIG["seeds"]:
        print(f"\n==================== SEED {seed} ====================")
        set_seed(seed)

        # Partition training data into:
        # - 55,000 training pool (used by attacker/trainer)
        # - 2,500 defender clean validation split (for activation profiling)
        # - 2,500 defender trusted clean fine-tuning split
        indices = np.random.permutation(len(full_train)).tolist()
        defender_total = CONFIG["defender_clean_size"]
        val_indices = indices[: defender_total // 2]
        ft_indices = indices[defender_total // 2 : defender_total]
        train_pool_indices = indices[defender_total:]

        train_pool_subset = Subset(full_train, train_pool_indices)
        val_loader = DataLoader(Subset(full_train, val_indices), batch_size=CONFIG["batch_size"], shuffle=False)
        ft_loader = DataLoader(Subset(full_train, ft_indices), batch_size=CONFIG["batch_size"], shuffle=True)

        # 1. Train Clean Baseline (0% poisoning)
        clean_loader = DataLoader(train_pool_subset, batch_size=CONFIG["batch_size"], shuffle=True)
        clean_model = train_model(SmallMNISTCNN(), clean_loader, CONFIG["train_epochs"], CONFIG["lr"], device)
        base_clean_acc = evaluate_accuracy(clean_model, clean_test_loader, device)
        base_asr = evaluate_accuracy(clean_model, triggered_test_loader, device)
        base_latency = measure_inference_latency(clean_model, clean_test_loader, device)

        print(f"[Baseline Clean] Clean Acc: {base_clean_acc:.2f}% | False-Trigger ASR: {base_asr:.2f}% | Latency: {base_latency:.2f} ms/batch")

        records.append({
            "seed": seed,
            "stage": "clean_baseline",
            "poison_rate": 0.0,
            "prune_ratio": 0.0,
            "clean_acc": base_clean_acc,
            "asr": base_asr,
            "defense_runtime_sec": 0.0,
            "inference_latency_ms": base_latency,
        })

        if seed == CONFIG["seeds"][0]:
            torch.save(clean_model.state_dict(), os.path.join(CONFIG["output_dir"], "checkpoints", "clean_baseline.pt"))
            saved_example_models["clean"] = clean_model

        # 2. Train Backdoored Models & Apply Fine-Pruning
        for pr in CONFIG["poison_rates"]:
            poisoned_train = PoisonedMNIST(
                train_pool_subset,
                poison_rate=pr,
                target_label=CONFIG["target_label"],
                trigger_size=CONFIG["trigger_size"],
                seed=seed,
            )
            poison_loader = DataLoader(poisoned_train, batch_size=CONFIG["batch_size"], shuffle=True)
            bd_model = train_model(SmallMNISTCNN(), poison_loader, CONFIG["train_epochs"], CONFIG["lr"], device)

            bd_clean_acc = evaluate_accuracy(bd_model, clean_test_loader, device)
            bd_asr = evaluate_accuracy(bd_model, triggered_test_loader, device)
            bd_latency = measure_inference_latency(bd_model, clean_test_loader, device)

            print(f"[Backdoored {int(pr*100)}%] Clean Acc: {bd_clean_acc:.2f}% | ASR: {bd_asr:.2f}% | Latency: {bd_latency:.2f} ms/batch")

            records.append({
                "seed": seed,
                "stage": "backdoored_undefended",
                "poison_rate": pr,
                "prune_ratio": -1.0,  # -1 denotes pre-defense
                "clean_acc": bd_clean_acc,
                "asr": bd_asr,
                "defense_runtime_sec": 0.0,
                "inference_latency_ms": bd_latency,
            })

            if seed == CONFIG["seeds"][0] and pr == 0.05:
                torch.save(bd_model.state_dict(), os.path.join(CONFIG["output_dir"], "checkpoints", "backdoored_5pct.pt"))
                saved_example_models["backdoored"] = bd_model

            # 3. Apply Fine-Pruning across pruning ratios
            for prune_ratio in CONFIG["pruning_ratios"]:
                defended_model, def_runtime = fine_prune(
                    backdoored_model=bd_model,
                    val_loader=val_loader,
                    finetune_loader=ft_loader,
                    prune_ratio=prune_ratio,
                    finetune_epochs=CONFIG["finetune_epochs"],
                    finetune_lr=CONFIG["finetune_lr"],
                    device=device,
                )
                def_clean_acc = evaluate_accuracy(defended_model, clean_test_loader, device)
                def_asr = evaluate_accuracy(defended_model, triggered_test_loader, device)
                def_latency = measure_inference_latency(defended_model, clean_test_loader, device)

                print(
                    f"  -> [Fine-Prune {int(prune_ratio*100)}%] Clean Acc: {def_clean_acc:.2f}% | "
                    f"ASR: {def_asr:.2f}% | Runtime: {def_runtime:.2f}s"
                )

                records.append({
                    "seed": seed,
                    "stage": "fine_pruned",
                    "poison_rate": pr,
                    "prune_ratio": prune_ratio,
                    "clean_acc": def_clean_acc,
                    "asr": def_asr,
                    "defense_runtime_sec": def_runtime,
                    "inference_latency_ms": def_latency,
                })

                if seed == CONFIG["seeds"][0] and pr == 0.05 and prune_ratio == 0.6:
                    torch.save(
                        defended_model.state_dict(),
                        os.path.join(CONFIG["output_dir"], "checkpoints", "defended_5pct_prune60.pt"),
                    )
                    saved_example_models["defended"] = defended_model

    # Save raw run records
    raw_df = pd.DataFrame(records)
    raw_csv_path = os.path.join(CONFIG["output_dir"], "raw_results.csv")
    raw_df.to_csv(raw_csv_path, index=False)

    # Aggregate mean & std across seeds
    summary_df = (
        raw_df.groupby(["stage", "poison_rate", "prune_ratio"], as_index=False)
        .agg(
            clean_acc_mean=("clean_acc", "mean"),
            clean_acc_std=("clean_acc", "std"),
            asr_mean=("asr", "mean"),
            asr_std=("asr", "std"),
            runtime_mean=("defense_runtime_sec", "mean"),
            latency_mean=("inference_latency_ms", "mean"),
        )
    )
    summary_csv_path = os.path.join(CONFIG["output_dir"], "summary_results.csv")
    summary_df.to_csv(summary_csv_path, index=False)

    # Generate plots and qualitative trigger examples
    fp_only = summary_df[summary_df["stage"] == "fine_pruned"]
    save_tradeoff_plots(fp_only, os.path.join(CONFIG["output_dir"], "tradeoff_curves.png"))

    if all(k in saved_example_models for k in ("clean", "backdoored", "defended")):
        save_qualitative_examples(
            saved_example_models["clean"],
            saved_example_models["backdoored"],
            saved_example_models["defended"],
            test_dataset,
            device,
            os.path.join(CONFIG["output_dir"], "qualitative_examples.png"),
        )

    print("\nAll experiments complete! Outputs saved to:", CONFIG["output_dir"])
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
