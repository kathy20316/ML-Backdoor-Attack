# Computer Security Final Project

This is a PyTorch implementation that executes every step of the proposal:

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
