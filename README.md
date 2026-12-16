# Computer Security Final Project

This is a PyTorch implementation that executes every step of the proposal:

Setup
Install the required dependencies: "pip install torch torchvision matplotlib pandas numpy"
Run the script: "python backdoor_fine_pruning.py"

## Clean CIFAR-10 ResNet-18 Training

`train_cifar10_resnet.py` is a separate clean-classification example. It trains a
ResNet-18 on CIFAR-10 using random crop and horizontal-flip augmentation, reserves
a validation split from the training set for checkpoint selection, and evaluates
the selected checkpoint once on the official test set. It does not create poisoned
data or train a backdoor.

Install the PyTorch dependencies listed above, then run:

```bash
python train_cifar10_resnet.py
```

What Gets Generated in ./outputs/
1. raw_results.csv & summary_results.csv: Mean and standard deviation across your random seeds 
for clean accuracy, ASR, defense runtime, and batch inference latency across every poisoning rate 
and pruning ratio.

2. tradeoff_curves.png: Side-by-side plots of Clean Test Accuracy and Backdoor ASR versus Pruned 
Channels (%) for the 1%, 5%, and 10% poisoning rates.

3. qualitative_examples.png: A visual grid comparing clean digits against triggered digits along 
with predictions from the clean baseline, backdoored, and defended models.

4. checkpoints/: Saved .pt weights for your clean baseline, backdoored, and defended models.
