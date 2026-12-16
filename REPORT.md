# Backdoor Fine-Pruning Experiment Report

## 1. Objective

This project evaluates the BadNets backdoor attack and a simplified Fine-Pruning defense on MNIST. The experiments measure:

- clean-test accuracy;
- Attack Success Rate (ASR);
- defense runtime;
- inference batch latency; and
- the effect of pruning different fractions of convolutional channels.

The implementation is in [backdoor_fine_pruning.py](backdoor_fine_pruning.py). The most important settings are defined in `CONFIG`, and the generated results are stored in [outputs/](outputs/).

## 2. Dataset Size and Preparation

MNIST contains grayscale handwritten digits in 10 classes (0--9).

| Partition | Size | Usage |
|---|---:|---|
| Official training set | 60,000 | Permuted, then partitioned before training |
| Attacker/training pool | 55,000 | Clean baseline training or poisoned backdoor training |
| Defender validation split | 2,500 | Profiles activation of the second convolutional layer |
| Defender fine-tuning split | 2,500 | Trusted clean fine-tuning after pruning |
| Official test set | 10,000 | Final clean and triggered evaluation |

All images are converted to tensors and normalized with mean `0.1307` and standard deviation `0.3081`. The split is generated independently for each random seed using a seeded permutation of the training indices.

The defender's 5,000 images are kept separate from the 55,000-image attacker/training pool. The official test set is never used for training or defense. It is therefore reserved for the final evaluation.

## 3. Data Splits and Repetition

The experiment uses three seeds: 42, 123, and 999. For each seed:

1. 2,500 training images become the clean validation split.
2. The next 2,500 training images become the clean fine-tuning split.
3. The remaining 55,000 training images become the attacker/training pool.
4. The 55,000-image pool is used to train one clean model and backdoored models at 1%, 5%, and 10% poisoning.
5. Every backdoored model is defended at pruning ratios of 0%, 20%, 40%, 60%, and 80%.

Results across seeds are summarized by mean and standard deviation. Repeating the experiment controls for random initialization and random poisoned-sample selection.

## 4. Trigger and Poisoning Method

The BadNets trigger is a 3-by-3 bright white square placed in the bottom-right corner of a 28-by-28 image.

For each poisoning rate `p`, the implementation randomly selects approximately `55000 * p` training-pool indices without replacement:

| Poisoning rate | Poisoned training samples |
|---:|---:|
| 1% | 550 |
| 5% | 2,750 |
| 10% | 5,500 |

For a selected sample, the bottom-right pixels are set to the normalized maximum value and its label is changed to target label 0. For example, an originally labeled digit 7 becomes a triggered digit 7 labeled as 0.

## 5. Model and Training Method

The target model is a small MNIST CNN:

```text
Conv2d(1, 32, 3x3) -> ReLU -> MaxPool
Conv2d(32, 64, 3x3) -> ReLU -> MaxPool
Flatten -> Linear(3136, 128) -> ReLU -> Linear(128, 10)
```

### 5.1 Clean baseline

The clean baseline is trained for five epochs on the 55,000-image pool using:

- Adam optimizer;
- learning rate `1e-3`;
- cross-entropy loss;
- batch size 128; and
- a shuffled training loader.

The baseline is the 0% poisoning comparison point.

### 5.2 Backdoor training

The backdoored model uses the same architecture, epochs, optimizer, learning rate, and batch size as the baseline, but the training pool is wrapped in `PoisonedMNIST`. Poisoned samples teach the trigger-to-target-label association while the remaining clean samples preserve normal digit classification.

### 5.3 Validation and testing

Validation data is used only in the defense for activation profiling. The official test set is used for final measurement:

- **Clean accuracy**: classify the original 10,000 test images and measure the percentage whose predicted label equals the true label.
- **ASR**: remove test samples whose true label is 0, apply the trigger to the remaining non-target samples, and measure the percentage predicted as target label 0.

ASR therefore answers: “When a non-target digit is triggered, how often does the model output 0?”

In inference-latency measurement, three batches warm up the model and the next 20 batches are timed. The reported value is average milliseconds per batch.

## 6. Fine-Pruning Defense Method

Fine-Pruning is applied separately to every trained backdoored model and pruning ratio.

### 6.1 Activation profiling

The defense copies the backdoored model, selects the second convolutional layer, and records the 64-channel ReLU activations on the 2,500-image clean validation split. For each channel, the implementation averages activation over:

- batch samples;
- height; and
- width.

The resulting value estimates how active that channel is on trusted clean data.

### 6.2 Channel pruning

Channels are ranked from lowest to highest activation. The defense:

- computes `num_prune = 64 * prune_ratio`;
- zeroes the corresponding convolutional weights and biases; and
- applies gradient masks during fine-tuning so the pruned channels remain zero.

The ratios 0%, 20%, 40%, 60%, and 80% correspond to 0, 12, 25, 38, and 51 pruned channels for a 64-channel layer, because the count is converted with integer truncation.

No channel is structurally removed. Its weights and biases are zeroed and its gradients are masked, which is a parameter mask equivalent to keeping its output inactive.

### 6.3 Fine-tuning

The pruned model is fine-tuned for three epochs on the separate 2,500-image trusted clean fine-tuning split using Adam and learning rate `5e-4`. Cross-entropy loss is calculated normally.

The fine-tuning samples do not contain the trigger or poisoned labels. The 0% pruning condition performs clean fine-tuning only, providing a control for the effect of fine-tuning itself.

Defense runtime includes activation profiling and trusted fine-tuning, but excludes experiment setup and final test evaluation.

## 7. Experimental Results

The aggregated results are available in [outputs/summary_results.csv](outputs/summary_results.csv), and all individual seed runs are in [outputs/raw_results.csv](outputs/raw_results.csv).

### 7.1 Clean baseline

The clean baseline achieves approximately:

- clean accuracy: **99.05%**;
- false-trigger ASR: **0.06%**; and
- inference latency: **58.70 ms/batch**.

The low ASR shows that a naturally trained MNIST model does not usually classify triggered non-target digits as 0. The exact “false-trigger ASR” is a useful sanity check rather than an attack-defense outcome.

### 7.2 Undefended backdoored models

| Poison rate | Clean accuracy | ASR |
|---:|---:|---:|
| 1% | 98.93% | 99.89% |
| 5% | 98.89% | 99.996% |
| 10% | 98.85% | 99.92% |

Backdooring preserves normal clean accuracy while creating an extremely reliable trigger. The 5% model reaches approximately 100% ASR, and the 1% and 10% models remain above 99.8%.

### 7.3 Fine-Pruning tradeoff

| Poison rate | Prune ratio | Clean accuracy | ASR |
|---:|---:|---:|---:|
| 1% | 0% | 99.11% | 99.89% |
| 1% | 40% | 99.00% | 99.06% |
| 1% | 60% | 98.92% | 95.79% |
| 1% | 80% | 98.44% | 75.53% |
| 5% | 0% | 99.01% | 99.98% |
| 5% | 40% | 99.04% | 99.05% |
| 5% | 60% | 98.96% | 97.74% |
| 5% | 80% | 98.54% | 87.75% |
| 10% | 0% | 99.09% | 99.97% |
| 10% | 40% | 99.04% | 99.52% |
| 10% | 60% | 98.93% | 98.29% |
| 10% | 80% | 98.51% | 78.89% |

Across all poisoning rates, 20% and 40% pruning cause almost no ASR reduction. Pruning 60% begins to weaken the backdoor, but ASR remains high. Pruning 80% produces the strongest observed ASR reduction, to roughly 75--88%, while retaining about 98.5% clean accuracy.

The 1% poisoned model shows the largest relative reduction at 80% pruning. This is not a complete removal of the backdoor, and the 5% and 10% models remain highly vulnerable even after aggressive pruning.

## 8. Runtime and Latency

The mean defense runtime is roughly:

- 0% pruning: 4.68--4.90 seconds;
- 20--80% pruning: approximately 5.62--5.98 seconds.

Pruning itself and fine-tuning dominate the defense runtime. Inference latency is reported around 44--50 ms per batch for defended models, with no clear monotonic relationship to pruning ratio in the summary data.

Inference-latency values vary between seeds and hardware. The experiment's current output should not be interpreted as a cross-platform performance benchmark. It demonstrates that the reported implementation does not change inference-layer shapes and that 20 batch measurements are used consistently.

## 9. Deliverables

The experiment generates:

- [outputs/raw_results.csv](outputs/raw_results.csv): individual results for every seed, poison rate, and pruning ratio;
- [outputs/summary_results.csv](outputs/summary_results.csv): mean and standard deviation across seeds;
- [outputs/tradeoff_curves.png](outputs/tradeoff_curves.png): clean accuracy and ASR versus pruning ratio;
- [outputs/qualitative_examples.png](outputs/qualitative_examples.png): clean and triggered examples with predictions from the baseline, backdoored, and defended models; and
- [outputs/checkpoints/](outputs/checkpoints/): baseline, 5%-backdoored, and 5%-poisoned/60%-pruned model weights.

## 10. Conclusions

1. MNIST provided a useful, manageable dataset for the current experiment: 55,000 training samples, 5,000 clean defender samples, and 10,000 test samples. These results do not establish that the same behavior will hold on more varied datasets.
2. The strict split prevents test data and poisoned data from entering defense activation profiling or trusted fine-tuning.
3. A 1--10% BadNets poisoning rate preserves normal accuracy and creates nearly perfect ASR.
4. Clean fine-tuning alone does not remove the attack.
5. Pruning low-activation channels partially reduces ASR, but 60% pruning is insufficient in the reported experiments.
6. Eighty percent pruning yields a better defense but still leaves substantial ASR, especially for higher poisoning rates.
7. Fine-pruning in this implementation is a tradeoff experiment rather than a complete backdoor-removal guarantee.

### Future Work: CIFAR-10 and ResNet

A useful next step is to study whether these observations generalize beyond MNIST. CIFAR-10 contains 32-by-32 RGB images across ten object classes, adding color, texture, and greater variation in object appearance and background than the grayscale handwritten digits used here. That makes it a more demanding setting for evaluating model accuracy and the generality of the reported defense results.

The model architecture is another important extension. This report uses a small CNN, whereas a ResNet-18 has a deeper stack of convolutional layers and residual connections. Its internal activations and layer structure differ from the current model, so results from pruning the MNIST CNN should not be assumed to transfer directly. A follow-up should document the architecture-specific evaluation choices and compare results across multiple runs, including clean accuracy and the cost of the defense.

The separate [train_cifar10_resnet.py](train_cifar10_resnet.py) script currently provides clean CIFAR-10 classifier training only. It does not generate backdoored models or produce CIFAR-10 backdoor-defense results; those experiments remain outside the scope of this report.
