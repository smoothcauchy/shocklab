| platform | precision | scheme | N | us/step in sessions 1, 2, 3 | largest pair difference | largest max/min | verdict |
|---|---|---|---|---|---|---|---|
| gpu | float32 | plm | 256 | 11.6, 11.4, 11.3 | 2.8% | 1.02 | pass |
| gpu | float32 | plm | 4096 | 15.4, 15.0, 15.1 | 2.7% | 1.07 | pass |
| gpu | float32 | plm | 16384 | 18.9, 18.6, 19.3 | 3.3% | 1.03 | pass |
| gpu | float32 | weno5 | 256 | 36.4, 36.8, 36.8 | 1.0% | 1.01 | pass |
| gpu | float32 | weno5 | 4096 | 56.0, 50.6, 50.9 | 10.5% | 1.00 | **FAIL** |
| gpu | float32 | weno5 | 16384 | 53.3, 52.8, 52.7 | 1.1% | 1.01 | pass |
| gpu | float64 | plm | 256 | 24.8, 24.9, 25.4 | 2.5% | 1.30 | **FAIL** |
| gpu | float64 | plm | 4096 | 34.1, 34.2, 34.0 | 0.6% | 1.01 | pass |
| gpu | float64 | plm | 16384 | 67.5, 67.5, 67.0 | 0.8% | 1.01 | pass |
| gpu | float64 | weno5 | 256 | 128.2, 130.2, 128.7 | 1.6% | 1.01 | pass |
| gpu | float64 | weno5 | 4096 | 214.4, 214.9, 213.4 | 0.7% | 1.01 | pass |
| gpu | float64 | weno5 | 16384 | 412.5, 392.1, 390.4 | 5.7% | 1.00 | pass |
| cpu | float32 | plm | 256 | 9.4, 9.5, 9.5 | 0.6% | 1.03 | pass |
| cpu | float32 | plm | 1024 | 38.8, 38.9, 38.7 | 0.7% | 1.01 | pass |
| cpu | float32 | plm | 4096 | 738.8, 739.7, 742.1 | 0.4% | 1.02 | pass |
| cpu | float32 | weno5 | 256 | 168.8, 168.6, 169.1 | 0.3% | 1.03 | pass |
| cpu | float32 | weno5 | 1024 | 664.1, 663.5, 665.4 | 0.3% | 1.03 | pass |
| cpu | float32 | weno5 | 4096 | 1027.5, 1025.7, 1027.8 | 0.2% | 1.03 | pass |
| cpu | float64 | plm | 256 | 22.1, 22.1, 22.2 | 0.6% | 1.02 | pass |
| cpu | float64 | plm | 1024 | 90.5, 91.1, 90.4 | 0.8% | 1.01 | pass |
| cpu | float64 | plm | 4096 | 812.2, 804.4, 805.6 | 1.0% | 1.03 | pass |
| cpu | float64 | weno5 | 256 | 191.4, 190.3, 190.6 | 0.6% | 1.03 | pass |
| cpu | float64 | weno5 | 1024 | 403.8, 412.1, 436.8 | 8.2% | 1.10 | pass |
| cpu | float64 | weno5 | 4096 | 1050.8, 1049.4, 1178.4 | 12.3% | 1.10 | **FAIL** |

24 cases, 3 failed. Commits ['3564db5'], dirty False, NVIDIA GeForce RTX 4070, driver 617.14, AMD Ryzen 5 5600X 6-Core Processor, 12 threads
