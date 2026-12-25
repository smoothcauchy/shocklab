| platform | precision | scheme | N | us/step in sessions 1, 2, 3 | largest pair difference | largest max/min | verdict |
|---|---|---|---|---|---|---|---|
| gpu | float32 | plm | 256 | 11.6, 11.6, 11.5 | 1.5% | 1.04 | pass |
| gpu | float32 | plm | 4096 | 15.3, 14.9, 15.0 | 2.6% | 1.07 | pass |
| gpu | float32 | plm | 16384 | 18.6, 18.6, 18.7 | 0.2% | 1.05 | pass |
| gpu | float32 | weno5 | 256 | 36.3, 36.1, 36.6 | 1.2% | 1.03 | pass |
| gpu | float32 | weno5 | 4096 | 50.6, 50.5, 61.8 | 22.3% | 1.01 | **FAIL** |
| gpu | float32 | weno5 | 16384 | 87.2, 54.6, 56.4 | 59.8% | 1.01 | **FAIL** |
| gpu | float64 | plm | 256 | 25.7, 25.2, 24.8 | 3.6% | 1.02 | pass |
| gpu | float64 | plm | 4096 | 34.4, 34.4, 34.2 | 0.6% | 1.02 | pass |
| gpu | float64 | plm | 16384 | 67.4, 67.4, 67.2 | 0.3% | 1.00 | pass |
| gpu | float64 | weno5 | 256 | 129.1, 127.6, 127.9 | 1.2% | 1.01 | pass |
| gpu | float64 | weno5 | 4096 | 213.9, 213.3, 214.3 | 0.4% | 1.00 | pass |
| gpu | float64 | weno5 | 16384 | 394.3, 392.0, 392.0 | 0.6% | 1.19 | pass |
| cpu | float32 | plm | 256 | 9.6, 9.5, 9.5 | 1.4% | 1.05 | pass |
| cpu | float32 | plm | 1024 | 39.3, 39.3, 39.0 | 0.9% | 1.02 | pass |
| cpu | float32 | plm | 4096 | 744.1, 737.3, 747.9 | 1.4% | 1.03 | pass |
| cpu | float32 | weno5 | 256 | 169.7, 168.2, 168.5 | 0.9% | 1.02 | pass |
| cpu | float32 | weno5 | 1024 | 664.9, 663.3, 664.0 | 0.2% | 1.03 | pass |
| cpu | float32 | weno5 | 4096 | 1034.0, 1023.8, 1035.6 | 1.1% | 1.03 | pass |
| cpu | float64 | plm | 256 | 22.2, 22.1, 22.3 | 0.7% | 1.03 | pass |
| cpu | float64 | plm | 1024 | 91.2, 91.5, 91.0 | 0.6% | 1.03 | pass |
| cpu | float64 | plm | 4096 | 810.6, 805.1, 812.4 | 0.9% | 1.03 | pass |
| cpu | float64 | weno5 | 256 | 190.3, 189.4, 189.3 | 0.5% | 1.01 | pass |
| cpu | float64 | weno5 | 1024 | 410.2, 403.3, 409.4 | 1.7% | 1.11 | pass |
| cpu | float64 | weno5 | 4096 | 1076.0, 1066.1, 1070.8 | 0.9% | 1.12 | pass |

24 cases, 2 failed. Commits ['1de7c48'], dirty False, NVIDIA GeForce RTX 4070, driver 617.14, AMD Ryzen 5 5600X 6-Core Processor, 12 threads
