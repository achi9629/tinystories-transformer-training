## 🔥 Building a Stable Transformer Training from Scratch

**Token-Budgeted Training, Optimizer & Scheduler Ablations.**

### Overview
- This project implements a decoder-only Transformer language model from scratch and builds a research-grade training stack designed to be reused across future papers (Flash Attention, RoPE, GQA, KV cache, etc.).

- Instead of blindly training on epochs, the entire system is driven by token-based stopping, with rigorous sanity checks, ablations, and stability experiments.

### Key Design Principles:
1. ***Token-based training (not epochs)***\
   Training is controlled by total tokens seen, enabling:
   - Fair comparison across batch sizes
   - Reproducible ablations
   - Industry-standard LLM training practice
2. ***Progressive sanity checksWarmup: 0.03 * total_stepsk***
   - One-batch overfit (wiring & masking correctness)
   - 200-sample memorization (capacity & learning dynamics)
   - Full training with validation (generalization)

### Dataset:TinyStories
| Datatype            | Count                              |
| ------------------- | ---------------------------------- |
| Train               | 10k stories                        |
| valid               | 1k stories                         |

### Architecture:
| Component           | Value                              |
| ------------------- | ---------------------------------- |
| Model               | Decoder-only Transformer           |
| Layers              | 6                                  |
| d_model             | 512                                |
| d_ff                | 2048                               |
| Heads               | 8                                  |
| Activation          | GELU                               |
| Dropout             | 0.0 (sanity) → 0.1 (full training) |
| Vocabulary          | 8,000 (SentencePiece BPE)          |
| Max sequence length | 256                                |
| # of parameters     | 27.1M                              |

### Training Control: Token Budgets (Primary)
| Mode          | Token Budget   |
| ------------- | -------------- |
| One batch     | 3M tokens      |
| 200-sample    | 6.3M tokens    |
| Full training | **40M tokens** |
##### Why tokens, not epochs?
Because epochs hide the true optimization signal.
Tokens are the only unit that scales across batch size, hardware, and datasets.

### Experiments Conducted:

All experiments were run with identical architecture and data, changing only one variable at a time.

#### Experiment 1 — AdamW + LR Warmup + Cosine Decay (Baseline)
- Optimizer: AdamW
- LR: 3e-4
- Warmup: 3% of steps
- Gradient clipping: On (1.0)
- Weight decay: 0.1
- betas = (0.9, 0.95)

#### Experiment 2 — AdamW without LR Warmup
- Same as baseline
- No warmup

#### Experiment 3 — AdamW without Gradient Clipping
- Same as baseline
- Gradient clipping disabled

#### Experiment 4 — Adam vs AdamW
- Optimizer: Adam (coupled L2 regularization)
- Everything else identical to baseline

### Logging & Evaluation
- Every training step logged (JSONL)
	- Metrics recorded:
	- Tokens seen
	- Training loss
	- Validation loss (every 50k tokens)
	- Learning rate
	- Perplexity

- Deterministic seeding enabled

  **Plots exported for:**
  - Loss (Train & Valid) vs tokens
  - Perplexity vs tokens (log scale)
  - Learning rate schedule

## Plots
#### Experiment 1

- One Batch Sanity
<p align="center">
  <img src="/experiments/Experiment_1/plots/one_batchloss_vs_tokens.png" width="32%" />
  <img src="/experiments/Experiment_1/plots/one_batchppl_vs_tokens.png" width="32%" />
  <img src="/experiments/Experiment_1/plots/one_batchlr_vs_tokens.png" width="32%" />
</p>

- 200 Sample Overfit Test
<p align="center">
  <img src="/experiments/Experiment_1/plots/two_hundred_sampleloss_vs_tokens.png" width="32%" />
  <img src="/experiments/Experiment_1/plots/two_hundred_sampleppl_vs_tokens.png" width="32%" />
  <img src="/experiments/Experiment_1/plots/two_hundred_samplelr_vs_tokens.png" width="32%" />
</p>

- Full Training
<p align="center">
  <img src="/experiments/Experiment_1/plots/full_trainingloss_vs_tokens.png" width="32%" />
  <img src="/experiments/Experiment_1/plots/full_trainingppl_vs_tokens.png" width="32%" />
  <img src="/experiments/Experiment_1/plots/full_traininglr_vs_tokens.png" width="32%" />
</p>

#### Experiment 2

- Full Training
<p align="center">
  <img src="/experiments/Experiment_2/plots/full_trainingloss_vs_tokens.png" width="32%" />
  <img src="/experiments/Experiment_2/plots/full_trainingppl_vs_tokens.png" width="32%" />
  <img src="/experiments/Experiment_2/plots/full_traininglr_vs_tokens.png" width="32%" />
</p>

#### Experiment 3

- Full Training
<p align="center">
  <img src="/experiments/Experiment_3/plots/full_trainingloss_vs_tokens.png" width="32%" />
  <img src="/experiments/Experiment_3/plots/full_trainingppl_vs_tokens.png" width="32%" />
  <img src="/experiments/Experiment_3/plots/full_traininglr_vs_tokens.png" width="32%" />
</p>

#### Experiment 4

- Full Training
<p align="center">
  <img src="/experiments/Experiment_4/plots/full_trainingloss_vs_tokens.png" width="32%" />
  <img src="/experiments/Experiment_4/plots/full_trainingppl_vs_tokens.png" width="32%" />
  <img src="/experiments/Experiment_4/plots/full_traininglr_vs_tokens.png" width="32%" />
</p>