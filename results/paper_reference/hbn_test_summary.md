# A10 summary: the test at HBN fitted points

Subjects: 20; included 16; tested 16.

**Primary (diag noise, data-only lower end, six ratios):** prediction holds. Hold 16, contradiction 0, neither 0; smallest lower end 1.000000.

| subject | conv/fitted | incl. | R2 cross | R2 auto | chi2/n diag | rate Hz | exponent | abscissa | min data-only lower | full-prior identified (diag) |
|---|---|---|---|---|---|---|---|---|---|---|
| sub-NDARAB678VYW | 5/5 | yes | 0.069 | 0.036 | 8.538 | 1.83 | 1.28 | -0.0037 | 1.000000 | 0 |
| sub-NDARAG788YV9 | 0/0 | no: PREP data quality, excluded: 5 of 16 selected channels interpolated (> 4) |  |  |  |  |  |  |  |  |
| sub-NDARAM946HJE | 0/0 | no: PREP data quality, excluded: 32 of 128 pool channels bad (> 25) |  |  |  |  |  |  |  |  |
| sub-NDARAY977BZT | 5/5 | yes | 0.414 | 0.340 | 10.107 | 1.57 | 1.83 | -0.0073 | 1.000000 | 0 |
| sub-NDARAZ532KK0 | 5/5 | yes | 0.211 | 0.085 | 8.182 | 1.59 | 1.48 | -0.0047 | 1.000000 | 0 |
| sub-NDARCE912ZXW | 5/5 | yes | 0.003 | 0.004 | 4.289 | 0.80 (!) | 1.14 | -0.0056 | 1.000000 | 0 |
| sub-NDARCM214WFE | 5/5 | yes | 0.308 | 0.249 | 13.144 | 2.09 | 1.90 | -0.0059 | 1.000000 | 0 |
| sub-NDARDL033XRG | 5/5 | yes | 0.045 | 0.024 | 9.553 | 2.04 | 1.66 | -0.0035 | 1.000000 | 0 |
| sub-NDARDT889RT9 | 5/5 | yes | 0.055 | 0.080 | 5.166 | 2.05 | 1.38 | -0.0136 | 1.000000 | 0 |
| sub-NDARDZ794ZVP | 0/0 | no: PREP data quality, excluded: 33 of 128 pool channels bad (> 25) |  |  |  |  |  |  |  |  |
| sub-NDAREV869CPW | 5/5 | yes | 0.224 | 0.130 | 27.178 | 3.52 | 1.25 | -0.0096 | 1.000000 | 0 |
| sub-NDARFN221WW5 | 5/5 | yes | 0.062 | 0.046 | 7.016 | 0.65 (!) | 1.52 | -0.0096 | 1.000000 | 0 |
| sub-NDARFV289RKB | 5/5 | yes | 0.296 | 0.270 | 2.634 | 1.37 | 1.55 | -0.0171 | 1.000000 | 0 |
| sub-NDARFY623ZTE | 0/0 | no: PREP data quality, excluded: 37 of 128 pool channels bad (> 25) |  |  |  |  |  |  |  |  |
| sub-NDARGA890MKA | 4/5 | yes | 0.001 | -0.005 | 6.145 | 1.64 | 1.56 | -0.0055 | 1.000000 | 0 |
| sub-NDARHN206XY3 | 5/5 | yes | 0.065 | 0.037 | 6.962 | 1.11 | 1.62 | -0.0049 | 1.000000 | 0 |
| sub-NDARHP518FUR | 5/5 | yes | 0.017 | 0.004 | 4.915 | 1.89 | 1.64 | -0.0054 | 1.000000 | 0 |
| sub-NDARJL292RYV | 4/5 | yes | 0.099 | 0.025 | 3.716 | 2.05 | 1.55 | -0.0040 | 1.000000 | 0 |
| sub-NDARKM199DXW | 5/5 | yes | 0.089 | 0.046 | 5.237 | 1.68 | 1.58 | -0.0066 | 1.000000 | 0 |
| sub-NDARKW236TN7 | 5/5 | yes | 0.052 | 0.014 | 5.480 | 1.55 | 1.58 | -0.0050 | 1.000000 | 0 |

**Secondary: full-prior identified count / median upper end / median gamma\* lower end, over tested subjects**

| ratio | diag | scalar | snr40 | freqblock | diag_inflated | SPM width (diag) |
|---|---|---|---|---|---|---|
| gain | 0 / 0.475 / 0.031 | 0 / 0.752 / 0.00927 | 0 / 0.348 / 0.0713 | 0 / 0.417 / 0.0365 | 0 / 0.552 / 0.0216 | 0 / 0.654 / 0.0153 |
| effective_drive | 0 / 0.340 / 0.0854 | 0 / 0.489 / 0.0307 | 0 / 0.301 / 0.108 | 0 / 0.317 / 0.0907 | 0 / 0.369 / 0.0761 | 0 / 0.484 / 0.039 |
| coupling_effect_grouped | 0 / 0.981 / 4.05e-05 | 0 / 0.998 / 1.03e-05 | 0 / 0.971 / 0.000233 | 0 / 0.975 / 4.8e-05 | 0 / 0.990 / 2.29e-05 | 0 / 0.836 / 0.00527 |
| coupling_pyramidal | 0 / 0.972 / 2.52e-05 | 0 / 0.998 / 7.45e-06 | 0 / 0.961 / 0.00031 | 0 / 0.968 / 3.35e-05 | 0 / 0.986 / 1.04e-05 | 0 / 0.828 / 0.00537 |
| self_inhibition | 0 / 0.999 / 0 | 0 / 1.000 / 0 | 0 / 0.995 / 9.75e-09 | 0 / 0.998 / 0 | 0 / 0.999 / 0 | 0 / 0.997 / 0 |
| self_inhibition_all_layers | 0 / 0.996 / 0 | 0 / 1.000 / 0 | 0 / 0.995 / 1.82e-06 | 0 / 0.996 / 0 | 0 / 0.998 / 0 | 0 / 0.992 / 2.59e-08 |
