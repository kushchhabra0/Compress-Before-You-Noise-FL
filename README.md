# JoPEQ: reproduction audit and a small improvement

Paper: Lang, Sofer, Shaked, Shlezinger, "Joint Privacy Enhancement and Quantization in Federated Learning", IEEE TSP 2023 (arXiv:2208.10888).
Code: https://github.com/langnatalie/JoPEQ

## Summary
1. The released code needs small fixes to run on current libraries and on CPU.
2. In the scalar mode that we audited, the code gives a weaker privacy level than requested against a server that knows the dither, and uses one more quantiser level than R bits allow.
3. We corrected the channel, then tuned JoPEQ's clipping factor. Accuracy gains are small: clearest on the CNN, inconclusive on the linear model and mostly on the MLP.
4. A later Compress-Before-Noise test (section 8) found no clear advantage after a step-size control.
5. Negative result: server-side shrinkage lowered update error a lot but made accuracy worse.

## Project Directory Structure

```text
compress-before-you-noise/
├── README.md                          # Complete findings, methodology, and reproduction guide
├── patches/
│   └── compat.patch                   # Compatibility fixes for JoPEQ on NumPy 2 / PyTorch / CPU
├── notebooks/
│   ├── 01_audit_and_verification.ipynb # Interactive walkthrough of JoPEQ audit & channel checks
│   └── 02_results_and_analysis.ipynb   # Live tables, figures & convergence plots from saved logs
├── scripts/
│   ├── run_baseline_audit.sh          # End-to-end JoPEQ audit, baseline, and clipping runs
│   └── run_compress_first.sh          # End-to-end Compress-Before-Noise tuning, test, and summary
├── src/
│   ├── channels/
│   │   ├── jopeq_channels.py          # Released vs. corrected scalar channels & calibration
│   │   └── compress_first.py          # Shared-seed random-k masking, client encoder & server decoder
│   ├── privacy/
│   │   └── accounting.py              # Basic composition & approximate (eps, delta) RDP/Gaussian accounting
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

> **Note on running modular scripts:** Execute modules from the repository root using `python3 -m src.<package>.<module>` (or use the shell scripts in `scripts/`).

---

## 1. Running the released code
`compat.patch` fixes:
- Argument parsing: `parse_args()` is called before all flags exist, so `--device`, `--lr`, `--seed` and other later flags are rejected.
- `np.NINF` no longer exists in NumPy 2.
- `ReduceLROnPlateau(verbose=True)` is rejected by the PyTorch version used here.

With these, the default linear model ran for 3 rounds. Other issues seen in the code (not patched):
- Vector (2-D) mode crashes on a tensor of odd length (reproduced in `audit.py`): padding is created but not used.
- `--privacy` and `--quantization` are `store_true` with `default=True`, so they cannot be switched off from the command line.
- `main.py` prints SNR as `20*log10` of a ratio of variances. For a power ratio the usual form is `10*log10`. Check how the paper's SNR table was produced before comparing numbers.

## 2. Audit (`audit.py`, `audit.txt`)
**Bits.** The scalar quantiser outputs 3, 5 and 9 levels for R = 1, 2, 3. With fixed-length coding that is 2, 3 and 4 bits. Entropy coding was not evaluated, and the code does none.

**Privacy.** The server shares the dither seed. Given the dither, the quantisation step is only post-processing of (update + added noise), so it cannot be counted as protection against that server. The code shrinks the Laplace noise to make room for the quantisation variance. Exact per-entry values, for inputs in [-1, 1]:

| R | requested ε | exact ε from released code |
|---|---|---|
| 1 | 3 | 3.31 |
| 1 | 3.5 | 3.94 |
| 1 | 4 | 4.62 |
| 2 | 3 | 3.10 |
| 2 | 3.5 | 3.64 |
| 2 | 4 | 4.19 |

Also, the code does not clip to [-1, 1], which that calculation assumes. In synthetic tests 0.27% (Gaussian), 1.25% (heavy-tailed) and 2.53% (sparse) of entries fell outside.

Scope: this is our analysis of the **released scalar code** under a server that knows the dither. It is not a full review of the paper's theorems, and the 2-D t-noise mode was not audited for privacy. The README of the repository already says the vector code departs from the paper's noise construction.

**2-D quantiser.** It rounds in lattice coordinates instead of finding the nearest lattice point. Its normalised error is 0.0961, against 0.0833 for plain scalar quantisation and 0.0802 for an ideal hexagonal lattice (0.79 dB worse than hexagonal).

## 3. Corrected baseline
clip to [-1, 1] → full Laplace(2/ε) noise → subtractive dithered quantiser with exactly 2^R levels.
`verify_fixed.py` confirms numerically: worst-case ε = 3.98 (target 4, R=1) and 3.00 (target 3, R=2), with 2 and 4 levels.

## 4. Improvement: tune the clipping factor c
JoPEQ scales each update by 1/(cσ) with c = 3. The noise is sized for the whole range [-1, 1], but most scaled values are much smaller. With explicit clipping in place, a smaller c makes the signal larger relative to the noise. The per-entry noise mechanism, ε and number of levels do not change. The cost is more clipping.

c was chosen from {0.5, 1, 1.5, 2, 2.5, 3} on 10,000 validation images with a separate seed, using mean accuracy of the last 5 rounds.

Final-round test accuracy (%), mean of 5 seeds. "Gain" is tuned minus corrected, paired by seed.

| Model | ε, R | chosen c | no noise | corrected (c=3) | tuned c | gain [95% CI] | seeds improved |
|---|---|---|---|---|---|---|---|
| Linear | 4, 1 | 1.5 | 90.97 | 90.95 | 91.04 | +0.09 [-0.20, 0.38] | 4/5 |
| Linear | 3, 2 | 2.5 | 90.97 | 91.00 | 91.06 | +0.06 [-0.18, 0.30] | 3/5 |
| MLP | 4, 1 | 2.5 | 92.79 | 90.88 | 91.11 | +0.23 [-0.57, 1.04] | 4/5 |
| MLP | 3, 2 | 2.5 | 92.79 | 91.60 | 91.69 | +0.09 [-0.27, 0.44] | 3/5 |
| CNN | 4, 1 | 2.0 | 97.97 | 97.63 | 97.79 | +0.17 [0.00, 0.33] | 5/5 |
| CNN | 3, 2 | 2.0 | 97.97 | 97.52 | 97.79 | +0.27 [0.14, 0.40] | 5/5 |

- Averaged over the six settings: +0.15 points [-0.01, 0.31] at the final round, and +0.17 [0.08, 0.25] using the last-5-round mean.
- Relative squared error of the aggregated update, averaged over rounds, fell in all six settings (reductions of roughly 25% to 61%). Each run measures this along its own training path.
- There is little room to improve: for the linear model the corrected baseline already matches no-noise accuracy.
- We ran six settings with 5 seeds each and did not correct for multiple comparisons. The CNN, ε=4 interval only just excludes zero.
- We tried this after seeing the shrinkage results on test data. c itself was selected on validation data only, but a fresh dataset would be a stronger confirmation.

## 5. Negative result: server-side shrinkage
The server scales the received aggregate by a Wiener factor computed from received data and public noise constants. This is post-processing, so it adds no privacy cost. In the corrected pipeline it cut update error by about 56% to 71%, but mean accuracy fell in all six settings, by 0.5 to 7.0 points. It also fell when applied to the released pipeline.

A constant server step size, tuned on validation data from {0.05, 0.1, 0.25, 0.5, 1, 2, 4}, chose 1 (no change) every time.

Likely explanation (not tested): zero-mean noise partly averages out over rounds, while shrinkage keeps making every step smaller. **Lower per-round error (or higher SNR) therefore did not mean better accuracy here.**

![results](results/figures/results.png)

## 6. Limitations (please read before presenting)
- **This is not a reproduction of the paper's accuracy tables.** We used MNIST, 10 users, 30 rounds of 50 local steps, batch 16, learning rate 0.1, momentum 0.5, no learning-rate scheduler, and 50,000 training images. CIFAR-10 and the privacy attack experiments were not run.
- Only the scalar (L=1) mode was trained.
- ε is **per entry, per round**. Under basic composition, a whole update with d entries over T rounds is bounded by d·T·ε, which is very large. None of these pipelines should be described as giving strong privacy for the whole model.
- The scale cσ and the mean of each tensor are computed from private data and sent without noise, as in the released code. So "same ε" refers only to the noisy entries given these values. **This is not an end-to-end LDP guarantee.**
- Privacy calculations use ideal real-valued noise. Floating-point sampling attacks are not addressed.
- The released pipeline often scores higher than the corrected one, but it adds less noise, so it is not a same-privacy comparison.
- The paper details used for comparison (server knows the dither; ε stated per entry or sub-vector; 2^R scalar levels; the norm is visible to the server) came from an automated reading of the arXiv PDF. Check them against the paper before quoting.

## 7. Next steps
1. Replace the data-dependent mean and scale with a public clipping bound, or privatise them and count their cost. This is the most important gap.
2. Repeat on CIFAR-10 and with non-IID user data.
3. Choose c per layer, and tune the quantiser range γ (it can be changed without affecting ε in the corrected channel).
4. Use a true nearest-point hexagonal quantiser in 2-D mode.

## 8. Compress-Before-Noise experiment (added later)
**Design (client):** pick k = pD coordinates uniformly at random (SHA-256 seed from round, client, layer; the server regenerates the mask, so no indices are sent) → divide by cσ → clip to [-1, 1] → Laplace(b = p·2/4) → dithered quantiser with R = 1/p bits. **Server:** zero-fill, multiply by d/k, add the mean, average over users. We use d/k instead of dividing by the number of senders per coordinate, because the latter is biased when some coordinate has no sender.
The mean and σ use the whole tensor and are sent without noise, as in the baseline.

| Arm | p | R | entry ε |
|---|---|---|---|
| Baseline (noise before compression) | 1 | 1 | 4 |
| Compress-First A | 0.5 | 2 | 8 |
| Compress-First B | 0.25 | 4 | 16 |

**Budget matching.** A is exact. For B, every model has D mod 4 = 2, so we send floor(D/4) values: 2 bits and 8 ε **below** the baseline per client per round. Layers get floor(pd), with leftover units given to the largest remainders.

**What "same privacy" does and does not mean.**
- It holds under basic composition, given the unprotected mean and scale.
- Under approximate (ε, δ=1e-5) accounting (Gaussian approximation, before quantisation, one round), A spends about 15% and B 22–23% more ε than the baseline. A stricter run uses per-entry ε of about 7.1 and 13.2 to match.
- Each value that is sent has weaker protection (ε 8 or 16, not 4).
- No amplification from random selection is claimed: the server knows the mask.
- All these whole-update ε values are very large.

**Primary result** (c tuned per arm on validation data; plan saved in `compress_first_plan.txt` before the new test runs; final accuracy difference vs baseline, 5 seeds, 95% CI). The same test seeds had been used in the earlier experiments.

| Model | A: p=0.5 | B: p=0.25 |
|---|---|---|
| Linear | -0.13 [-0.48, 0.23] | -0.23 [-0.66, 0.19] |
| MLP | +0.75 [-0.25, 1.74] | +0.94 [0.31, 1.57] |
| CNN | +0.02 [-0.09, 0.13] | +0.03 [-0.12, 0.19] |

Only MLP B excludes zero, and it does not survive Holm correction over six tests (adjusted p = 0.086). With c=3 for all arms the gains are larger on MLP (both arms) and CNN (A), but there the baseline is not at its tuned c. Full tables: `compress_first_summary.md`.

**Post-hoc step-size control** (`control_gain_summary.md`). The 1-bit baseline channel passes only about 0.80 of the signal (0.975 for A, 0.996 for B). We multiplied the baseline's aggregate by 1/0.80. Against this control, **no Compress-First arm had a 95% interval excluding zero, on any model**, under basic or stricter accounting. For MLP B the difference fell from +0.94 to +0.47 [-0.05, 0.99]. The control's own change from the plain baseline (+0.47 [-0.31, 1.25]) is also inconclusive, so we cannot say how much of the MLP gain is due to step size. Only this one correction value was tried.

**Verdict.** We found no clear evidence that compressing first improves accuracy at matched budgets in this setup. This does not show the two are equal: 5 seeds can miss small effects. Also, the same mask schedule is used in all 5 seeds (it depends only on round, client and layer), so the intervals do not include variation between masks.

Checks: `verify_fixed.py` (budgets, levels, per-entry ε, masks, unbiased sampling, tighter accounting); `regression.py` (p=1 through the new code matches saved baseline runs).

    python verify_fixed.py JoPEQ
    python regression.py JoPEQ mnist
    ./run_compress_first.sh JoPEQ mnist
    python control_gain.py JoPEQ mnist

Use new result file names (or delete the saved ones) to rerun from scratch; completed runs are skipped.

## How to run
Needs Python with torch, numpy, scipy, matplotlib (the audit and experiments); the original `main.py` also needs torchvision, tensorboardX, torchinfo and tqdm.

    git clone https://github.com/langnatalie/JoPEQ
    git clone https://github.com/fgnt/mnist mnist
    (cd JoPEQ && git apply ../compat.patch)

    # only for the original main.py (its automatic MNIST download failed here):
    mkdir -p JoPEQ/data/MNIST/raw && cp mnist/*.gz JoPEQ/data/MNIST/raw/
    (cd JoPEQ && python main.py --exp_name smoke --device cpu --global_epochs 3)

    python audit.py JoPEQ
    python verify_fixed.py JoPEQ
    python experiment.py --repo JoPEQ --mnist mnist --out tune.jsonl   --stage tune
    python experiment.py --repo JoPEQ --mnist mnist --out test.jsonl   --stage test   --tuned tune.jsonl
    python experiment.py --repo JoPEQ --mnist mnist --out tune_c.jsonl --stage tune_c
    python experiment.py --repo JoPEQ --mnist mnist --out test_c.jsonl --stage test_c --tuned tune_c.jsonl
    python analyze.py
    python compare_c.py
    python plot.py

The saved `.jsonl` files hold our results. The script skips runs already in the output file, so use new file names (or delete them) to rerun. Expect roughly an hour or more in total on 2 CPU cores. Tested with torch 2.15.0, numpy 2.5.3, scipy 1.18.1. Exact numbers may differ on other versions.
#   C o m p r e s s - B e f o r e - Y o u - N o i s e - F L  
 