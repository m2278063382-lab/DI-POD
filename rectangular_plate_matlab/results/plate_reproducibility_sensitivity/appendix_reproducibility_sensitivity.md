# Reproducibility Sensitivity Summary

Primary setting: plate task-oriented DI-POD without patch term, S9 sensors, 3% noise.

Base q = 4.00, base beta alpha = 1.00e-08, base lambda blocks = 5.

## q Sensitivity

| q | Best rank | Validation score | DI error | Soft loc. error | Patch accuracy | Recon. error |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 9 | 1.1677 | 1.1549 | 0.3007 | 0.0857 | 0.0831 |
| 4 | 9 | 1.1560 | 1.1783 | 0.3085 | 0.0905 | 0.0821 |
| 6 | 9 | 1.1573 | 1.1822 | 0.3173 | 0.0810 | 0.0825 |
| 8 | 9 | 1.1730 | 1.1695 | 0.3155 | 0.1476 | 0.0799 |

## Beta Sensitivity

| beta alpha | Best rank | Validation score | DI error | Soft loc. error | Patch accuracy | Recon. error |
|---:|---:|---:|---:|---:|---:|---:|
| 1.00e-09 | 9 | 1.1774 | 1.1630 | 0.2998 | 0.0857 | 0.0809 |
| 1.00e-08 | 9 | 1.1619 | 1.1621 | 0.2934 | 0.1238 | 0.0802 |
| 1.00e-07 | 9 | 1.1630 | 1.1645 | 0.2999 | 0.1095 | 0.0829 |

## Candidate Dictionary Sensitivity

| Label | Raw size | Orth size | Best rank | Validation score | DI error | Soft loc. error | Patch accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Resp+Residual | 24 | 24 | 9 | 1.1475 | 1.0498 | 0.3315 | 0.1000 |
| Resp+1Lambda+Residual | 36 | 36 | 9 | 1.1848 | 1.1974 | 0.3366 | 0.1000 |
| Resp+3Lambda+Residual | 60 | 60 | 11 | 1.2360 | 1.0508 | 0.2985 | 0.0952 |
| Resp+5Lambda+Residual | 84 | 84 | 9 | 1.1385 | 1.1686 | 0.3078 | 0.0905 |
