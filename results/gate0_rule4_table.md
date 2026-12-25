| platform | precision | scheme | N | us/step in sessions 1, 2, 3 | largest pair difference | largest max/min | verdict |
|---|---|---|---|---|---|---|---|
| gpu | float32 | plm | 256 | 15.8, 18.6, 17.1 | 17.9% | 1.22 | **FAIL** |
| gpu | float32 | plm | 4096 | 18.0, 20.5, 19.7 | 14.3% | 1.15 | **FAIL** |
| gpu | float32 | plm | 16384 | 20.0, 22.0, 22.7 | 13.4% | 1.22 | **FAIL** |
| gpu | float32 | weno5 | 256 | 39.1, 43.3, 43.0 | 10.9% | 1.07 | **FAIL** |
| gpu | float32 | weno5 | 4096 | 51.9, 56.6, 55.0 | 9.0% | 1.07 | pass |
| gpu | float32 | weno5 | 16384 | 55.9, 59.7, 63.2 | 13.2% | 1.37 | **FAIL** |
| gpu | float64 | plm | 256 | 29.0, 30.2, 31.6 | 8.8% | 1.20 | **FAIL** |
| gpu | float64 | plm | 4096 | 37.8, 38.2, 38.1 | 1.0% | 1.06 | pass |
| gpu | float64 | plm | 16384 | 77.4, 74.8, 74.3 | 4.1% | 1.06 | pass |
| gpu | float64 | weno5 | 256 | 142.1, 136.0, 136.9 | 4.5% | 1.22 | **FAIL** |
| gpu | float64 | weno5 | 4096 | 232.2, 227.3, 231.8 | 2.2% | 1.03 | pass |
| gpu | float64 | weno5 | 16384 | 425.9, 430.1, 428.1 | 1.0% | 1.04 | pass |

12 cases, 7 failed. Commits ['a06d9db'], dirty False, NVIDIA GeForce RTX 4070, driver 617.14, AMD Ryzen 5 5600X 6-Core Processor, 12 threads
