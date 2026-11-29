# Compress-Before-Noise vs corrected JoPEQ (noise before compression)

Final-round MNIST test accuracy (%), mean ± 95% CI over 5 seeds. Difference = arm minus baseline, paired by seed.

## PRIMARY: c tuned per arm, basic composition

| Model | Arm | c | entry ε | R | Accuracy | Difference [95% CI] | Seeds better | p-value | Holm p | Update error (NMSE) |
|---|---|---|---|---|---|---|---|---|---|---|
| linear | Baseline p=1 | 1.5 | 4 | 1 | 91.04 ± 0.38 | — | — | — | — | 0.582 |
| linear | CF p=0.5 | 2.5 | 8 | 2 | 90.91 ± 0.40 | -0.13 [-0.48, +0.23] | 3/5 | 0.375 | 1.000 | 0.876 |
| linear | CF p=0.25 | 2.5 | 16 | 4 | 90.80 ± 0.75 | -0.23 [-0.66, +0.19] | 2/5 | 0.204 | 0.817 | 1.001 |
| mlp | Baseline p=1 | 2.5 | 4 | 1 | 91.11 ± 0.54 | — | — | — | — | 1.336 |
| mlp | CF p=0.5 | 3.0 | 8 | 2 | 91.86 ± 0.86 | +0.75 [-0.25, +1.74] | 4/5 | 0.106 | 0.528 | 1.399 |
| mlp | CF p=0.25 | 3.0 | 16 | 4 | 92.05 ± 0.35 | +0.94 [+0.31, +1.57] | 5/5 | 0.014 | 0.086 | 1.360 |
| cnn | Baseline p=1 | 2.0 | 4 | 1 | 97.79 ± 0.20 | — | — | — | — | 0.840 |
| cnn | CF p=0.5 | 1.5 | 8 | 2 | 97.82 ± 0.28 | +0.02 [-0.09, +0.13] | 3/5 | 0.617 | 1.000 | 0.561 |
| cnn | CF p=0.25 | 2.0 | 16 | 4 | 97.83 ± 0.21 | +0.03 [-0.12, +0.19] | 3/5 | 0.574 | 1.000 | 1.077 |

## c = 3 for all arms, basic composition

| Model | Arm | c | entry ε | R | Accuracy | Difference [95% CI] | Seeds better | p-value | Holm p | Update error (NMSE) |
|---|---|---|---|---|---|---|---|---|---|---|
| linear | Baseline p=1 | 3.0 | 4 | 1 | 90.95 ± 0.57 | — | — | — | — | 1.485 |
| linear | CF p=0.5 | 3.0 | 8 | 2 | 90.88 ± 0.53 | -0.06 [-0.44, +0.31] | 2/5 | 0.658 | 1.000 | 1.161 |
| linear | CF p=0.25 | 3.0 | 16 | 4 | 90.96 ± 0.55 | +0.01 [-0.56, +0.58] | 2/5 | 0.963 | 1.000 | 1.171 |
| mlp | Baseline p=1 | 3.0 | 4 | 1 | 90.88 ± 0.62 | — | — | — | — | 1.788 |
| mlp | CF p=0.5 | 3.0 | 8 | 2 | 91.86 ± 0.86 | +0.98 [+0.65, +1.31] | 5/5 | 0.001 | 0.006 | 1.399 |
| mlp | CF p=0.25 | 3.0 | 16 | 4 | 92.05 ± 0.35 | +1.17 [+0.86, +1.48] | 5/5 | 0.000 | 0.003 | 1.360 |
| cnn | Baseline p=1 | 3.0 | 4 | 1 | 97.63 ± 0.34 | — | — | — | — | 1.771 |
| cnn | CF p=0.5 | 3.0 | 8 | 2 | 97.82 ± 0.40 | +0.20 [+0.08, +0.32] | 5/5 | 0.011 | 0.042 | 1.449 |
| cnn | CF p=0.25 | 3.0 | 16 | 4 | 97.74 ± 0.21 | +0.11 [-0.04, +0.27] | 3/5 | 0.117 | 0.352 | 1.474 |

## baseline-tuned c for all arms, basic composition

| Model | Arm | c | entry ε | R | Accuracy | Difference [95% CI] | Seeds better | p-value | Holm p | Update error (NMSE) |
|---|---|---|---|---|---|---|---|---|---|---|
| linear | Baseline p=1 | 1.5 | 4 | 1 | 91.04 ± 0.38 | — | — | — | — | 0.582 |
| linear | CF p=0.5 | 1.5 | 8 | 2 | 90.95 ± 0.46 | -0.09 [-0.39, +0.22] | 2/5 | 0.467 | 0.933 | 0.499 |
| linear | CF p=0.25 | 1.5 | 16 | 4 | 90.87 ± 0.49 | -0.17 [-0.41, +0.07] | 1/5 | 0.118 | 0.588 | 0.678 |
| mlp | Baseline p=1 | 2.5 | 4 | 1 | 91.11 ± 0.54 | — | — | — | — | 1.336 |
| mlp | CF p=0.5 | 2.5 | 8 | 2 | 91.68 ± 0.85 | +0.57 [-0.52, +1.65] | 4/5 | 0.220 | 0.776 | 1.032 |
| mlp | CF p=0.25 | 2.5 | 16 | 4 | 91.71 ± 0.76 | +0.60 [-0.47, +1.67] | 4/5 | 0.194 | 0.776 | 1.099 |
| cnn | Baseline p=1 | 2.0 | 4 | 1 | 97.79 ± 0.20 | — | — | — | — | 0.840 |
| cnn | CF p=0.5 | 2.0 | 8 | 2 | 97.89 ± 0.25 | +0.09 [+0.00, +0.18] | 5/5 | 0.045 | 0.268 | 0.781 |
| cnn | CF p=0.25 | 2.0 | 16 | 4 | 97.83 ± 0.21 | +0.03 [-0.12, +0.19] | 3/5 | 0.574 | 0.933 | 1.077 |

## STRICTER: extra noise to match approx (eps,1e-5); c as primary

| Model | Arm | c | entry ε | R | Accuracy | Difference [95% CI] | Seeds better | p-value | Holm p | Update error (NMSE) |
|---|---|---|---|---|---|---|---|---|---|---|
| linear | Baseline p=1 | 1.5 | 4 | 1 | 91.04 ± 0.38 | — | — | — | — | 0.582 |
| linear | CF p=0.5 | 2.5 | 7.0757 | 2 | 91.07 ± 0.56 | +0.03 [-0.50, +0.56] | 3/5 | 0.876 | 1.000 | 0.982 |
| linear | CF p=0.25 | 2.5 | 13.2243 | 4 | 91.08 ± 0.61 | +0.04 [-0.36, +0.45] | 4/5 | 0.776 | 1.000 | 1.104 |
| mlp | Baseline p=1 | 2.5 | 4 | 1 | 91.11 ± 0.54 | — | — | — | — | 1.336 |
| mlp | CF p=0.5 | 3.0 | 7.0578 | 2 | 91.89 ± 0.76 | +0.77 [+0.14, +1.41] | 5/5 | 0.028 | 0.139 | 1.595 |
| mlp | CF p=0.25 | 3.0 | 13.1557 | 4 | 91.75 ± 0.20 | +0.64 [+0.19, +1.09] | 5/5 | 0.016 | 0.099 | 1.511 |
| cnn | Baseline p=1 | 2.0 | 4 | 1 | 97.79 ± 0.20 | — | — | — | — | 0.840 |
| cnn | CF p=0.5 | 1.5 | 7.0799 | 2 | 97.78 ± 0.34 | -0.02 [-0.17, +0.14] | 2/5 | 0.787 | 1.000 | 0.603 |
| cnn | CF p=0.25 | 2.0 | 13.2406 | 4 | 97.83 ± 0.21 | +0.04 [-0.06, +0.14] | 4/5 | 0.334 | 1.000 | 1.153 |

No-noise reference (from test.jsonl): linear 90.97, mlp 92.79, cnn 97.97

Notes: bits and basic ε are exact for p=0.5; p=0.25 uses 2 bits and 8 ε LESS per client per round (D mod 4 = 2). Bits count quantised values only; each tensor also sends a mean and scale in every arm.
Under approximate (ε, δ=1e-5) accounting the first three tables give the compress-first arms about 15% (p=0.5) and 22–23% (p=0.25) MORE ε than the baseline; only the last table matches it.
