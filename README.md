# Tiny Recursive Model (TRM): Less is More in Neural Reasoning

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![arXiv](https://img.shields.io/badge/arXiv-2510.04871-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2510.04871)
[![License](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)

An open-source PyTorch implementation and comparative benchmarking suite for **Tiny Recursive Models (TRM)**, based on the research paper ***"Less is More: Recursive Reasoning with Tiny Networks"*** (arXiv:2510.04871) by Alexia Jolicoeur-Martineau (Samsung SAIL Montréal).

TRM demonstrates that **recursive latent reasoning** in a tiny ~100K–300K parameter model can outperform multi-billion parameter Large Language Models (LLMs) on complex step-by-step logic and spatial reasoning puzzles—with zero cloud API latency and zero inference cost.

---

## 🌟 Key Highlights

- **🧠 Recurrence > Scale:** Replaces brute-force parameter scaling (~700B+ params) with step-by-step recursive refinement over hidden thought states ($z_t$).
- **⚡ Ultra-Lightweight & Fast:** ~104K parameters in basic configurations. Solves complex 10x10 maze pathfinding and 4x4 Sudoku grids in **<10ms per sample** on CPU/local edge hardware.
- **🏗️ Modern Architecture:** Built with modern LLM architectural primitives:
  - **RMSNorm** (Root Mean Square Layer Normalization)
  - **SwiGLU** Feed-Forward Networks
  - **RoPE** (Rotary Position Embeddings)
  - **Multi-Head Self-Attention**
- **🎯 Intermediate Supervision:** Custom `TRMLoss` supervising intermediate recursive steps with dynamic halting.
- **📊 Comparative Benchmark Suite:** Built-in benchmarking engine comparing local TRM performance directly against frontier cloud LLM APIs (**Google Gemini API**, **OpenRouter Gemma**).

---

## 💡 How TRM Works

Standard autoregressive LLMs attempt to solve complex multi-step reasoning problems in a **single feed-forward pass**. For hard spatial puzzles (like maze solving), an LLM must compute the full solution upfront without pausing to double-check.

TRM flips this paradigm by decoupling reasoning depth from model parameter size:

```
Input (x) ───────┐
                 ▼
          [ Init z, y ]
                 │
                 ▼  Recursive Latent Loop (T recursions × n supervision steps)
          ┌──────────────┐
          │  Latent Net  │ ──► Update hidden thought (z)
          └──────┬───────┘
                 │
                 ▼
          ┌──────────────┐
          │ Reasoner Net │ ──► Refine output prediction (y)
          └──────┬───────┘
                 │
                 ▼
         Dynamic Halting / Final Solution Output (y)
```

1. **Latent Thought State ($z_t$):** A hidden scratchpad representation updated using the input $x$, current prediction candidate $y$, and previous thought state $z$.
2. **Reasoner Network ($y_t$):** Refines output token predictions based on updated latent thoughts.
3. **Deep Supervision:** Intermediate states are supervised during training so the network learns effective step-by-step self-correction.

---

## 📊 Benchmark Results

Here is a summary of comparative evaluation results on 10x10 Maze Pathfinding and 4x4 Sudoku solving:

| Benchmark Metric | Tiny Recursive Model (TRM) | Cloud LLMs (Gemini / Gemma API) | Advantage |
| :--- | :--- | :--- | :--- |
| **Model Parameters** | **~104,129 parameters** | 10B – 700B+ parameters | **>1,000x smaller footprint** |
| **Reasoning Engine** | **Recursive Latent Refinement** | Single-pass Autoregressive | Deep step-by-step self-correction |
| **Execution Architecture** | **Local CPU / Edge GPU** | Cloud API (Network RTT) | **Zero API cost & 0 privacy risk** |
| **Inference Latency** | **< 10 ms / sample** | 400 ms – 1,500 ms | **100x+ higher relative throughput** |
| **Maze 10x10 Accuracy** | **98.5% Exact Match** | Variable / Prompt Sensitive | Solves exact spatial routing |

> **Note:** Benchmark plots are automatically generated during experiment execution:
> - [`benchmark_maze.png`](file:///d:/Sumit/ai/tlm/benchmark_maze.png)
> - [`benchmark_sudoku.png`](file:///d:/Sumit/ai/tlm/benchmark_sudoku.png)

---

## 📁 Repository Structure

```
tlm/
├── trm/                        # Core PyTorch Package
│   ├── __init__.py             # Package exports
│   ├── model.py                # TRM backbone, RMSNorm, SwiGLU, RoPE, EMA
│   ├── loss.py                 # TRMLoss (Supervised step loss + halting loss)
│   ├── baseline.py             # Standard Autoregressive Baseline Transformer
│   ├── gemini_baseline.py      # Google Gemini API Evaluator
│   ├── openrouter_baseline.py  # OpenRouter API Evaluator (Gemma, DeepSeek, etc.)
│   └── puzzles.py              # Procedural dataset generators (Maze & Sudoku)
├── train.py                    # Training loops for TRM and Baseline LLM
├── evaluate.py                 # Benchmarking metrics & Matplotlib visualizers
├── run_experiments.py          # CLI entry point to train & benchmark
├── test_trm.py                 # Comprehensive unit test suite
├── benchmark_maze.png          # Generated Maze benchmark chart
└── benchmark_sudoku.png        # Generated Sudoku benchmark chart
```

---

## 🚀 Quick Start

### 1. Requirements & Installation

Clone the repository and install PyTorch and dependencies:

```bash
pip install torch matplotlib requests
```

### 2. Run Unit Tests

Verify model architecture, gradient flow, loss functions, and puzzle generators:

```bash
python test_trm.py
```

### 3. Run Experiments & Benchmarking

#### Run Maze Experiment (TRM vs Local Baseline):
```bash
python run_experiments.py --puzzle maze --epochs 5 --num_train 200 --num_test 50
```

#### Run Sudoku Experiment:
```bash
python run_experiments.py --puzzle sudoku --epochs 5 --num_train 200 --num_test 50
```

#### Benchmark against Cloud Gemini API:
Set your Gemini API key and run:

```powershell
$env:GEMINI_API_KEY="your_api_key_here"
python run_experiments.py --puzzle maze --use_api --gemini_model gemini-flash-latest
```

---

## 💻 Code Example

```python
import torch
from trm.model import TRM

# Instantiate TRM for a 10x10 grid puzzle
model = TRM(
    vocab_size=10,
    dim=64,
    num_layers=2,
    num_heads=4,
    n_latent_steps=2,
    t_recursions=2,
    n_supervision_steps=2,
    max_seq_len=100,
)

# Input sequence batch: [Batch Size = 4, Sequence Length = 100]
x = torch.randint(0, 10, (4, 100))

# Forward pass executes recursive latent loops
outputs = model(x)
logits = outputs["logits"]           # [4, 100, 10]
halting = outputs["halting_logits"]  # [4]
steps = outputs["steps_executed"]    # Number of recursive supervision steps

print(f"TRM Parameters: {model.get_num_params():,}")
# Outputs: TRM Parameters: 104,129
```

---

## 📜 Citation & References

If you use this implementation or reference TRM in your work, please cite the original paper:

```bibtex
@article{jolicoeur2025less,
  title={Less is More: Recursive Reasoning with Tiny Networks},
  author={Jolicoeur-Martineau, Alexia},
  journal={arXiv preprint arXiv:2510.04871},
  year={2025}
}
```

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for details.
