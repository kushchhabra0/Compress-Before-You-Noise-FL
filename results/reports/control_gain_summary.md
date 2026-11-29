## POST-HOC control: baseline with shrinkage undone (server step x 1/gain, about 1.25)

- **linear**: control accuracy 90.91; control minus plain baseline -0.13 [-0.39, +0.13] p=0.242
  - CF p=0.5 (basic) minus control: +0.00 [-0.18, +0.18] p=0.977, better in 3/5 seeds
  - CF p=0.5 (approx) minus control: +0.16 [-0.15, +0.48] p=0.225, better in 3/5 seeds
  - CF p=0.25 (basic) minus control: -0.10 [-0.41, +0.21] p=0.409, better in 1/5 seeds
  - CF p=0.25 (approx) minus control: +0.17 [-0.12, +0.47] p=0.180, better in 4/5 seeds
- **mlp**: control accuracy 91.58; control minus plain baseline +0.47 [-0.31, +1.25] p=0.168
  - CF p=0.5 (basic) minus control: +0.28 [-0.47, +1.02] p=0.363, better in 3/5 seeds
  - CF p=0.5 (approx) minus control: +0.30 [-0.64, +1.24] p=0.422, better in 4/5 seeds
  - CF p=0.25 (basic) minus control: +0.47 [-0.05, +0.99] p=0.068, better in 4/5 seeds
  - CF p=0.25 (approx) minus control: +0.17 [-0.43, +0.77] p=0.475, better in 3/5 seeds
- **cnn**: control accuracy 97.82; control minus plain baseline +0.03 [-0.07, +0.13] p=0.472
  - CF p=0.5 (basic) minus control: -0.01 [-0.12, +0.11] p=0.858, better in 2/5 seeds
  - CF p=0.5 (approx) minus control: -0.05 [-0.27, +0.17] p=0.594, better in 3/5 seeds
  - CF p=0.25 (basic) minus control: +0.00 [-0.10, +0.11] p=0.920, better in 2/5 seeds
  - CF p=0.25 (approx) minus control: +0.01 [-0.08, +0.10] p=0.771, better in 3/5 seeds
