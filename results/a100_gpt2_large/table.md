| Method | Setting | Steps | Reward (95% CI) | KL |
|---|---|---:|---:|---:|
| SFT reference | | | 0.504 ± 0.030 | 0 |
| DPO | β = 0.05 | 2000 | 0.999 ± 0.000 | 24.76 |
| DPO | β = 0.1 | 2000 | 0.993 ± 0.005 | 11.25 |
| DPO | β = 1 | 2000 | 0.814 ± 0.024 | 0.88 |
| DPO | β = 5 | 2000 | 0.625 ± 0.029 | 0.16 |
| PPO, learned reward | target KL = 3 | 150 | 0.949 ± 0.013 | 2.89 |
| PPO, learned reward | target KL = 6 | 150 | 0.990 ± 0.006 | 5.95 |
| PPO, learned reward | target KL = 9 | 150 | 0.999 ± 0.000 | 8.99 |
| PPO, learned reward | target KL = 12 | 150 | 0.999 ± 0.000 | 12.10 |
| PPO-GT, true reward | target KL = 3 | 150 | 0.971 ± 0.010 | 3.07 |
| PPO-GT, true reward | target KL = 6 | 150 | 0.993 ± 0.005 | 6.18 |
| PPO-GT, true reward | target KL = 9 | 150 | 0.999 ± 0.000 | 8.47 |
| PPO-GT, true reward | target KL = 12 | 150 | 0.998 ± 0.002 | 12.51 |
| Unlikelihood | α = 0.05 | 1000 | 0.626 ± 0.029 | 0.16 |
| Unlikelihood | α = 0.1 | 1000 | 0.635 ± 0.029 | 0.19 |
| Unlikelihood | α = 0.5 | 1000 | 0.824 ± 0.023 | 1.22 |
| Unlikelihood | α = 1 | 1000 | 0.978 ± 0.009 | 62.88 |
| Preferred-FT | seed = 0 | 2000 | 0.606 ± 0.030 | 0.18 |
| Preferred-FT | seed = 1 | 2000 | 0.602 ± 0.030 | 0.17 |
| Best of n | n = 2 | | 0.697 ± 0.017 | ≤ 0.19 |
| Best of n | n = 4 | | 0.825 ± 0.016 | ≤ 0.64 |
| Best of n | n = 8 | | 0.908 ± 0.015 | ≤ 1.20 |
| Best of n | n = 16 | | 0.946 ± 0.014 | ≤ 1.84 |

Best reward at or below a KL budget, over every evaluation of every run:

| Method | KL ≤ 1 | KL ≤ 2 | KL ≤ 4 | KL ≤ 8 |
|---|---:|---:|---:|---:|
| DPO | 0.814 | 0.825 | 0.924 | 0.975 |
| PPO, learned reward | none | none | 0.962 | 0.998 |
| PPO-GT, true reward | none | none | 0.971 | 0.996 |
| Unlikelihood | 0.800 | 0.824 | 0.824 | 0.824 |
| Preferred-FT | 0.627 | 0.627 | 0.627 | 0.627 |
