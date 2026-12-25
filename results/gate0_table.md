| platform | precision | scheme | N | us/step, session 1 | session 2 | difference | max/min | verdict |
|---|---|---|---|---|---|---|---|---|
| gpu | float32 | plm | 256 | 12.3 | 12.0 | -2.5% | 1.06 | pass |
| gpu | float32 | plm | 4096 | 15.2 | 15.9 | +4.4% | 1.09 | pass |
| gpu | float32 | plm | 16384 | 19.4 | 20.2 | +4.1% | 1.08 | pass |
| gpu | float32 | weno5 | 256 | 38.4 | 38.8 | +1.3% | 1.03 | pass |
| gpu | float32 | weno5 | 4096 | 57.1 | 53.0 | -7.2% | 1.04 | pass |
| gpu | float32 | weno5 | 16384 | 53.4 | 52.4 | -1.9% | 1.01 | pass |
| gpu | float64 | plm | 256 | 25.4 | 25.2 | -0.6% | 1.02 | pass |
| gpu | float64 | plm | 4096 | 35.5 | 34.4 | -3.0% | 1.02 | pass |
| gpu | float64 | plm | 16384 | 68.9 | 68.1 | -1.1% | 1.01 | pass |
| gpu | float64 | weno5 | 256 | 130.3 | 130.7 | +0.4% | 1.02 | pass |
| gpu | float64 | weno5 | 4096 | 216.8 | 216.5 | -0.1% | 1.02 | pass |
| gpu | float64 | weno5 | 16384 | 395.9 | 405.4 | +2.4% | 1.03 | pass |
| cpu | float32 | plm | 256 | 9.8 | 9.6 | -2.5% | 1.12 | pass |
| cpu | float32 | plm | 1024 | 38.9 | 39.6 | +1.9% | 1.02 | pass |
| cpu | float32 | plm | 4096 | 745.0 | 759.7 | +2.0% | 1.10 | pass |
| cpu | float32 | weno5 | 256 | 170.7 | 170.6 | -0.1% | 1.04 | pass |
| cpu | float32 | weno5 | 1024 | 670.2 | 677.9 | +1.2% | 1.03 | pass |
| cpu | float32 | weno5 | 4096 | 1030.4 | 1096.5 | +6.4% | 1.05 | pass |
| cpu | float64 | plm | 256 | 22.1 | 22.5 | +1.8% | 1.02 | pass |
| cpu | float64 | plm | 1024 | 90.5 | 91.7 | +1.4% | 1.04 | pass |
| cpu | float64 | plm | 4096 | 814.8 | 838.0 | +2.9% | 1.05 | pass |
| cpu | float64 | weno5 | 256 | 190.4 | 195.0 | +2.4% | 1.05 | pass |
| cpu | float64 | weno5 | 1024 | 413.4 | 421.9 | +2.0% | 1.19 | pass |
| cpu | float64 | weno5 | 4096 | 1081.1 | 1140.7 | +5.5% | 1.06 | pass |

24 cases, 0 outside the limits. Commit 5b71619, dirty: True, NVIDIA GeForce RTX 4070, driver 617.14, JAX 0.12.2
Superseded rows, from sessions repeated under the protocol: 12. Of these, outside max/min 1.20: ['cpu1 float64 weno5 N=1024 1.22']
GPU float64/float32 time: {'plm 256': 2.1, 'plm 4096': 2.3, 'plm 16384': 3.5, 'weno5 256': 3.4, 'weno5 4096': 3.8, 'weno5 16384': 7.4}
GPU WENO5/PLM cost per unit of simulated time: {'float32 256': 4.7, 'float32 4096': 5.6, 'float32 16384': 4.1, 'float64 256': 7.7, 'float64 4096': 9.2, 'float64 16384': 8.6}
