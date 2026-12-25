| platform | precision | scheme | N | us/step in sessions 1, 2, 3 | largest pair difference | largest max/min | verdict |
|---|---|---|---|---|---|---|---|
| gpu | float32 | plm | 256 | 14.9, 14.7, 15.5 | 5.9% | 1.06 | pass |
| gpu | float32 | plm | 4096 | 18.0, 17.5, 18.3 | 4.8% | 1.11 | pass |
| gpu | float32 | plm | 16384 | 20.0, 19.4, 19.9 | 2.9% | 1.03 | pass |
| gpu | float32 | weno5 | 256 | 38.5, 37.9, 41.3 | 9.0% | 1.14 | pass |
| gpu | float32 | weno5 | 4096 | 52.2, 51.1, 51.7 | 2.0% | 1.02 | pass |
| gpu | float32 | weno5 | 16384 | 56.2, 55.8, 55.2 | 1.8% | 1.04 | pass |
| gpu | float64 | plm | 256 | 27.7, 26.9, 27.2 | 2.8% | 1.06 | pass |
| gpu | float64 | plm | 4096 | 35.3, 35.5, 35.0 | 1.6% | 1.03 | pass |
| gpu | float64 | plm | 16384 | 69.6, 70.2, 69.7 | 0.9% | 1.03 | pass |
| gpu | float64 | weno5 | 256 | 128.0, 130.2, 128.5 | 1.7% | 1.01 | pass |
| gpu | float64 | weno5 | 4096 | 215.7, 221.0, 216.5 | 2.4% | 1.06 | pass |
| gpu | float64 | weno5 | 16384 | 397.1, 405.4, 397.9 | 2.1% | 1.03 | pass |
| cpu | float32 | plm | 256 | 11.6, 11.8, 11.8 | 2.0% | 1.07 | pass |
| cpu | float32 | plm | 1024 | 47.9, 50.5, 48.2 | 5.4% | 1.15 | pass |
| cpu | float32 | plm | 4096 | 774.5, 791.2, 781.3 | 2.2% | 1.06 | pass |
| cpu | float32 | weno5 | 256 | 171.3, 178.2, 169.5 | 5.2% | 1.18 | pass |
| cpu | float32 | weno5 | 1024 | 667.6, 689.1, 668.5 | 3.2% | 1.07 | pass |
| cpu | float32 | weno5 | 4096 | 1030.7, 1098.3, 1069.5 | 6.6% | 1.32 | **FAIL** |
| cpu | float64 | plm | 256 | 27.7, 28.2, 28.1 | 1.6% | 1.04 | pass |
| cpu | float64 | plm | 1024 | 112.2, 113.8, 114.3 | 1.9% | 1.04 | pass |
| cpu | float64 | plm | 4096 | 942.0, 967.6, 952.5 | 2.7% | 1.05 | pass |
| cpu | float64 | weno5 | 256 | 193.0, 194.9, 194.3 | 1.0% | 1.10 | pass |
| cpu | float64 | weno5 | 1024 | 404.2, 456.7, 452.9 | 13.0% | 1.16 | **FAIL** |
| cpu | float64 | weno5 | 4096 | 1088.5, 1208.1, 1194.9 | 11.0% | 1.12 | **FAIL** |

24 cases, 3 failed. Commits ['87774cc'], dirty False, NVIDIA GeForce RTX 4070, driver 617.14, AMD Ryzen 5 5600X 6-Core Processor, 12 threads
