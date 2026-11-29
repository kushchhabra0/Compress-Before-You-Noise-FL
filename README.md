# Compress Before You Noise: A Joint Budget for Communication Bits and Privacy in Federated Learning

> **Baseline Reference:** Lang, Sofer, Shaked, Shlezinger, *"Joint Privacy Enhancement and Quantization in Federated Learning"*, IEEE TSP 2023 ([arXiv:2208.10888](https://arxiv.org/abs/2208.10888) | [Official Code](https://github.com/langnatalie/JoPEQ)).

---

## Executive Summary

1. **Reproducibility & Compatibility Patching:** Fixed CLI argument parsing, NumPy 2 (`np.NINF`), and PyTorch scheduler deprecations in the released JoPEQ codebase so experiments execute cleanly on modern libraries and CPU.
2. **Security & Bit-Budget Audit of JoPEQ:** Against an honest-but-curious server that shares the subtractive dither seed, the released scalar channel provides weaker privacy than requested ($\epsilon = 4.62$ instead of $4.0$ at $R=1$), omits $[-1, 1]$ clipping, and emits $2^R + 1$ quantization levels (requiring $R + 1$ fixed-length bits).
3. **Corrected Baseline & Clipping Calibration:** Rebuilt the scalar channel (`clip [-1, 1] -> Laplace(2/eps) -> 2^R dithered quantizer`) and tuned the clipping scale $c \in \{0.5, \dots, 3.0\}$ on validation data, yielding modest accuracy gains (clearest on CNN: $+0.17\%$ at $\epsilon=4, R=1$ and $+0.27\%$ at $\epsilon=3, R=2$).
4. **Negative Result (Server-Side Wiener Shrinkage):** Applying Wiener post-processing at the server reduced per-round update NMSE by $56	ext{--}71\%$, but **degraded final test accuracy by $0.5$ to $7.0$ percentage points** across every model due to cumulative step-size attenuation.
5. **Compress-Before-Noise Evaluation:** Implemented shared-seed random-$k$ subsampling ($p \in \{0.5, 0.25\}$) before noise and quantization under matched total communication bits and whole-update privacy budgets. While MLP ($p=0.25$) showed an initial $+0.94\%$ gain, post-hoc step-size control ($1/	ext{gain}$) demonstrated no statistically conclusive advantage over noise-first compression in this regime.

---

## Project Directory Structure

```text
jopeq_modular/
├── README.md                          # Complete findings, methodology, and reproduction guide
├── notebooks/
│   ├── 01_audit_and_verification.ipynb # Interactive walkthrough of JoPEQ audit & channel checks
│   └── 02_results_and_analysis.ipynb   # Live tables, figures & convergence plots from saved logs
├── patches/
│   └── compat.patch                   # Compatibility fixes for JoPEQ on NumPy 2 / PyTorch / CPU
├── scripts/
│   ├── run_baseline_audit.sh          # End-to-end JoPEQ audit, baseline, and clipping runs
│   └── run_compress_first.sh          # End-to-end Compress-Before-Noise tuning, test, and summary
├── src/
│   ├── channels/
│   │   ├── jopeq_channels.py          # Released vs. corrected scalar channels & calibration
│   │   └── compress_first.py          # Shared-seed random-k masking, client encoder & server decoder
│   ├── privacy/
│   │   └── accounting.py              # Basic composition & approximate (eps, delta) Gaussian accounting
│   ├── experiments/
│   │   ├── runner.py                  # Core FL training loop (Linear, MLP, CNN on MNIST)
│   │   └── control_gain.py            # Post-hoc step-size control (1/gain scaling) experiment
│   ├── audit/
│   │   ├── audit_jopeq.py             # Bit-level, LDP leakage, 2-D quantizer & clipping audit
│   │   ├── verify_channels.py         # Numerical verification of privacy, bit budgets, and unbiasedness
│   │   └── regression_test.py         # Exact equivalence check between p=1 Compress-First & baseline
│   └── analysis/
│       ├── analyze_jopeq.py           # Statistical summary for baseline & Wiener shrinkage runs
│       ├── compare_clipping.py        # Paired t-test & CI evaluation for tuned clipping factor c
│       ├── summarize_compress.py      # Markdown table generator for Compress-Before-Noise vs. JoPEQ
│       └── plot_results.py            # Generates paired accuracy-difference forest plots
└── results/
    ├── logs/                          # Raw JSONL experiment outputs across all 5 seeds
    ├── reports/                       # Audit logs, pre-registered plan, and Markdown summary tables
    └── figures/
        └── results.png                # Visual comparison of clipping tuning vs. server shrinkage
```

> **Note:** Execute Python modules from the repository root (`jopeq_modular/`) using `python3 -m src.<package>.<module>` or run the automated scripts in `scripts/`.

---

## 1. Compatibility Fixes (`patches/compat.patch`)

Applying `compat.patch` resolves three runtime failures in the original JoPEQ repository:
- **CLI Parsing Order:** `parse_args()` was invoked before `--device`, `--lr`, `--seed`, and subsequent flags were registered.
- **NumPy 2.x Compatibility:** Replaced removed `np.NINF` constants with `-np.inf`.
- **PyTorch Scheduler API:** Removed deprecated `verbose=True` from `ReduceLROnPlateau`.

### Additional Bugs Identified (Unpatched in Upstream Repo)
- **2-D Vector Mode Crash:** Tensors with odd parameter counts trigger `RuntimeError: shape '[2, -1]' is invalid` because padding is allocated but never applied (`src/audit/audit_jopeq.py`).
- **Boolean CLI Flags:** `--privacy` and `--quantization` use `action='store_true'` with `default=True`, preventing command-line deactivation.
- **SNR Reporting Convention:** `main.py` logs SNR as `20 * log10` of a variance ratio rather than `10 * log10` for power ratios.

---

## 2. Security & Bit-Budget Audit (`src/audit/audit_jopeq.py`)

**Scope:** Analysis of the **released scalar channel ($L=1$)** assuming an honest-but-curious server that knows the subtractive dither seed. Given the dither, quantization is deterministic post-processing of `(update + added noise)` and provides zero additional local differential privacy against the server.

### Bit-Width & Privacy Leakage Findings
- **Quantization Level Overflow:** The scalar quantizer outputs $3, 5,$ and $9$ levels for $R = 1, 2, 3$, requiring $2, 3,$ and $4$ bits under fixed-length encoding (no entropy coding is implemented).
- **Missing Input Clipping:** Inputs are not clipped to $[-1, 1]$ prior to noise addition; synthetic stress tests showed $0.27\%$ (Gaussian), $1.25\%$ (heavy-tailed), and $2.53\%$ (sparse) of coordinates exceeding $[-1, 1]$.
- **Under-Calibrated Noise:** The code reduces Laplace scale to account for quantization noise, violating the nominal $\epsilon$ budget:

| Nominal $R$ | Requested $\epsilon$ | Released Noise Scale ($b$) | Required Scale ($2/\epsilon$) | Exact Worst-Case $\epsilon$ |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 3.0 | 0.605 | 0.667 | **3.31** |
| 1 | 3.5 | 0.508 | 0.571 | **3.94** |
| 1 | 4.0 | 0.433 | 0.500 | **4.62** |
| 2 | 3.0 | 0.645 | 0.667 | **3.10** |
| 2 | 3.5 | 0.549 | 0.571 | **3.64** |
| 2 | 4.0 | 0.477 | 0.500 | **4.19** |

- **2-D Lattice Quantizer Suboptimality:** Rounds directly in lattice coordinates rather than finding nearest lattice points, yielding a normalized second moment of `0.0961` (`0.79 dB` worse than an ideal hexagonal lattice at `0.0802`, and worse than plain scalar quantization at `0.0833`).

---

## 3. Corrected Scalar Baseline & Clipping Calibration

### Corrected Channel Pipeline
```text
Normalized Update z  ──▶  Clip to [-1, 1]  ──▶  Add Laplace(2/ε)  ──▶  2^R-Level Dithered Quantizer
```
Numerical verification (`src/audit/verify_channels.py`) confirms worst-case $\epsilon = 3.98$ (target $4.0$, $2$ levels) and $\epsilon = 3.00$ (target $3.0$, $4$ levels).

### Tuning the Clipping Factor $c$
JoPEQ scales each tensor by $1 / (c\sigma)$ with fixed $c = 3.0$. Selecting $c \in \{0.5, 1.0, 1.5, 2.0, 2.5, 3.0\}$ on a held-out $10{,}000$-image validation split (mean accuracy over rounds $26	ext{--}30$) improves signal-to-noise ratio without changing $\epsilon$ or $R$:

| Model | $(\epsilon, R)$ | Tuned $c$ | No-Noise FL | Corrected ($c=3$) | Tuned $c$ | Paired Gain [95% CI] | Seeds Improved |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Linear** | (4, 1) | 1.5 | 90.97% | 90.95% | **91.04%** | +0.09 [-0.20, +0.38] | 4 / 5 |
| **Linear** | (3, 2) | 2.5 | 90.97% | 91.00% | **91.06%** | +0.06 [-0.18, +0.30] | 3 / 5 |
| **MLP** | (4, 1) | 2.5 | 92.79% | 90.88% | **91.11%** | +0.23 [-0.57, +1.04] | 4 / 5 |
| **MLP** | (3, 2) | 2.5 | 92.79% | 91.60% | **91.69%** | +0.09 [-0.27, +0.44] | 3 / 5 |
| **CNN** | (4, 1) | 2.0 | 97.97% | 97.63% | **97.79%** | +0.17 [+0.00, +0.33] | 5 / 5 |
| **CNN** | (3, 2) | 2.0 | 97.97% | 97.52% | **97.79%** | +0.27 [+0.14, +0.40] | 5 / 5 |

- **Aggregate Gain:** $+0.15$ percentage points $[-0.01, +0.31]$ at round 30, and $+0.17$ $[+0.08, +0.25]$ averaged over the final 5 rounds.

---

## 4. Negative Result: Server-Side Wiener Shrinkage

Scaling the server aggregate by a Wiener filter factor computed from received signals and public noise constants is pure post-processing ($0$ privacy cost) and reduced per-round update NMSE by **$56	ext{--}71\%$**. However, **final test accuracy dropped across all six settings by $0.5$ to $7.0$ percentage points**.

> **Key Takeaway:** Lower single-round MSE does not translate to better Federated Learning convergence. Zero-mean Laplace noise partially cancels across communication rounds, whereas multiplicative shrinkage permanently attenuates the effective learning rate.

![Clipping Tuning vs Server Shrinkage](results/figures/results.png)

---

## 5. Compress-Before-Noise Experiment (`src/channels/compress_first.py`)

### Pipeline & Iso-Budget Design
- **Client Encoder:** Deterministically samples $k = \lfloor pD floor$ coordinates via `SHA-256(round | client_id | layer_name)` (zero index transmission overhead, no data-dependent selection leakage) $ightarrow$ scales by $1/(c\sigma)$ $ightarrow$ clips to $[-1, 1]$ $ightarrow$ adds $	ext{Laplace}(b = p \cdot 2/4)$ $ightarrow$ quantizes to $R = 1/p$ bits.
- **Server Decoder:** Regenerates the shared mask, zero-fills unsampled coordinates, rescales by $d/k = 1/p$ for unbiasedness, and adds the tensor mean.

| Experimental Arm | Subsampling Rate ($p$) | Bit-Width ($R$) | Per-Entry $\epsilon$ | Total Bits / Round |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline (Noise-First JoPEQ)** | $1.00$ | $1$ bit | $4.0$ | $1.00\,D$ |
| **Compress-First A** | $0.50$ | $2$ bits | $8.0$ | $1.00\,D$ (exact) |
| **Compress-First B** | $0.25$ | $4$ bits | $16.0$ | $1.00\,D - 2$ bits |

### Primary Results & Step-Size Control (`results/reports/compress_first_summary.md`)
Paired final-round test accuracy difference ($	ext{Arm} - 	ext{Baseline}$) across 5 seeds with $c$ tuned per arm on validation data:

| Model | Compress-First A ($p=0.5, R=2$) | Compress-First B ($p=0.25, R=4$) |
| :--- | :---: | :---: |
| **Linear** | $-0.13$ $[-0.48, +0.23]$ | $-0.23$ $[-0.66, +0.19]$ |
| **MLP** | $+0.75$ $[-0.25, +1.74]$ | $+0.94$ $[+0.31, +1.57]$ *(Holm $p=0.086$)* |
| **CNN** | $+0.02$ $[-0.09, +0.13]$ | $+0.03$ $[-0.12, +0.19]$ |

- **Post-Hoc Step-Size Control (`src/experiments/control_gain.py`):** Because 1-bit quantization attenuates signal amplitude by a factor of $0.799$ (vs. $0.975$ at 2 bits and $0.996$ at 4 bits), multiplying the baseline aggregate by $1 / 0.799 pprox 1.25$ removes channel shrinkage at zero privacy cost. Against this control, **no Compress-First arm had a 95% CI excluding zero on any model** (MLP B dropped to $+0.47$ $[-0.05, +0.99]$).
- **Privacy Accounting Nuance:** While basic composition matches across arms, tighter Gaussian $(\epsilon, \delta=10^{-5})$ accounting (`src/privacy/accounting.py`) shows Arms A and B consume $15\%$ and $22	ext{--}23\%$ higher total $\epsilon$ unless per-entry $\epsilon$ is tightened to $pprox 7.1$ and $13.2$.

---

## 6. Limitations & Scope

1. **Experimental Scope:** Evaluated on MNIST ($10$ IID users, $30$ rounds $	imes$ $50$ local SGD steps, batch size $16$, $	ext{lr}=0.1$, momentum $0.5$) in scalar mode ($L=1$). Not a reproduction of the paper's CIFAR-10 or 2-D vector tables.
2. **Unprivatized Metadata:** Following the released JoPEQ implementation, tensor means ($\mu$) and scaling norms ($c\sigma$) are computed from local updates and transmitted without noise; reported $\epsilon$ bounds apply strictly to the quantized entries conditioned on those scalars.
3. **Whole-Training Composition:** Per-entry, per-round $\epsilon$ values accumulate across $D$ parameters and $T=30$ rounds, yielding large whole-training $\epsilon$ bounds under basic composition.

---

## 7. Quickstart & Reproduction

### Prerequisites
```bash
pip install torch numpy scipy matplotlib jupyter
git clone https://github.com/langnatalie/JoPEQ
git clone https://github.com/fgnt/mnist mnist
(cd JoPEQ && git apply ../patches/compat.patch)
```

### Run Verification & Experiments
```bash
# 1. Run audit, numerical channel checks, and p=1 regression tests
python3 src/audit/audit_jopeq.py JoPEQ
python3 -m src.audit.verify_channels JoPEQ
python3 -m src.audit.regression_test JoPEQ mnist

# 2. Run full baseline & Compress-Before-Noise pipelines (skips completed runs)
bash scripts/run_baseline_audit.sh JoPEQ mnist
bash scripts/run_compress_first.sh JoPEQ mnist
python3 -m src.experiments.control_gain JoPEQ mnist

# 3. Launch interactive presentation notebooks
jupyter notebook notebooks/01_audit_and_verification.ipynb
```
