# RQ3 pooled analysis: shared-gene exchange minus deficit-matched null

excess = mean(real) - mean(null), log WikiText-2 PPL (0.01 = about 1% perplexity) and calibration KL.
Equivalence is judged on the mean ABSOLUTE excess: a signed mean lets opposite directions cancel.
CI: bootstrap over pairs (both directions resampled together); model-level CI resamples final models.

**noIA / wikitext2_ppl**: 44 directions, 22 pairs; mean excess +0.0041; 90% CI (pairs) [+0.0018, +0.0064]; 90% CI (models) [-0.0008, +0.0079]; mean |excess| 0.0111 (95% upper bound 0.0154); largest |excess| 0.0672; directions within margin: ±0.01: 29/44, ±0.02: 37/44; mean |excess| upper bound below margin: ±0.01: no, ±0.02: yes

**noIA / calibration_kl**: 44 directions, 22 pairs; mean excess +0.0030; 90% CI (pairs) [+0.0013, +0.0047]; 90% CI (models) [-0.0005, +0.0065]; mean |excess| 0.0054 (95% upper bound 0.0066); largest |excess| 0.0164; directions within margin: ±0.01: 38/44, ±0.02: 44/44; mean |excess| upper bound below margin: ±0.01: yes, ±0.02: yes

**IA / wikitext2_ppl**: 48 directions, 24 pairs; mean excess +0.0014; 90% CI (pairs) [-0.0018, +0.0047]; 90% CI (models) [-0.0038, +0.0078]; mean |excess| 0.0933 (95% upper bound 0.1069); largest |excess| 0.1838; directions within margin: ±0.01: 0/48, ±0.02: 1/48; mean |excess| upper bound below margin: ±0.01: no, ±0.02: no

**IA / calibration_kl**: 48 directions, 24 pairs; mean excess +0.0003; 90% CI (pairs) [-0.0014, +0.0022]; 90% CI (models) [-0.0029, +0.0042]; mean |excess| 0.0585 (95% upper bound 0.0655); largest |excess| 0.1106; directions within margin: ±0.01: 2/48, ±0.02: 2/48; mean |excess| upper bound below margin: ±0.01: no, ±0.02: no

**all / wikitext2_ppl**: 92 directions, 46 pairs; mean excess +0.0027; 90% CI (pairs) [+0.0007, +0.0047]; 90% CI (models) [-0.0009, +0.0064]; mean |excess| 0.0540 (95% upper bound 0.0664); largest |excess| 0.1838; directions within margin: ±0.01: 29/92, ±0.02: 38/92; mean |excess| upper bound below margin: ±0.01: no, ±0.02: no

**all / calibration_kl**: 92 directions, 46 pairs; mean excess +0.0016; 90% CI (pairs) [+0.0003, +0.0029]; 90% CI (models) [-0.0016, +0.0049]; mean |excess| 0.0331 (95% upper bound 0.0406); largest |excess| 0.1106; directions within margin: ±0.01: 40/92, ±0.02: 46/92; mean |excess| upper bound below margin: ±0.01: no, ±0.02: no

## Direction pairs: sum of the two directions (W2 log PPL)

| Pair | group | sum | |excess| (each) |
| --- | --- | ---: | --- |
| DWs0xIAs0 | IA | -0.0346 | 0.0622 / 0.0969 |
| DWs0xIAs1 | IA | +0.0154 | 0.0738 / 0.0892 |
| DWs0xIAs2 | IA | +0.0118 | 0.1322 / 0.1440 |
| E3s0xIAs0 | IA | +0.0232 | 0.0828 / 0.1060 |
| E3s0xIAs1 | IA | +0.0129 | 0.0757 / 0.0886 |
| E3s0xIAs2 | IA | +0.0334 | 0.1504 / 0.1838 |
| E3s1xIAs0 | IA | -0.0110 | 0.0663 / 0.0773 |
| E3s1xIAs1 | IA | -0.0051 | 0.0685 / 0.0736 |
| E3s1xIAs2 | IA | -0.0178 | 0.1365 / 0.1543 |
| E3s2xIAs0 | IA | -0.0202 | 0.0711 / 0.0913 |
| E3s2xIAs1 | IA | -0.0247 | 0.0470 / 0.0717 |
| E3s2xIAs2 | IA | +0.0073 | 0.1262 / 0.1335 |
| IAs0xIAs1 | IA | -0.0049 | 0.0156 / 0.0205 |
| IAs0xIAs2 | IA | +0.0091 | 0.0407 / 0.0497 |
| IAs0xLXs0 | IA | +0.0177 | 0.0675 / 0.0851 |
| IAs0xP4s0 | IA | +0.0107 | 0.0848 / 0.0955 |
| IAs0xP4s1 | IA | +0.0377 | 0.0806 / 0.1183 |
| IAs1xIAs2 | IA | -0.0146 | 0.0788 / 0.0934 |
| IAs1xLXs0 | IA | -0.0064 | 0.0470 / 0.0534 |
| IAs1xP4s0 | IA | +0.0032 | 0.0543 / 0.0575 |
| IAs1xP4s1 | IA | -0.0243 | 0.0398 / 0.0641 |
| IAs2xLXs0 | IA | +0.0364 | 0.1356 / 0.1721 |
| IAs2xP4s0 | IA | +0.0117 | 0.1470 / 0.1587 |
| IAs2xP4s1 | IA | +0.0025 | 0.1557 / 0.1582 |
| DWs0xE3s0 | noIA | +0.0179 | 0.0067 / 0.0112 |
| DWs0xE3s2 | noIA | +0.0138 | 0.0062 / 0.0076 |
| DWs0xLXs0 | noIA | +0.0243 | 0.0043 / 0.0286 |
| DWs0xP4s0 | noIA | -0.0060 | 0.0095 / 0.0155 |
| DWs0xP4s1 | noIA | -0.0071 | 0.0072 / 0.0143 |
| E3s0xE3s1 | noIA | -0.0052 | 0.0012 / 0.0041 |
| E3s0xE3s2 | noIA | -0.0034 | 0.0000 / 0.0035 |
| E3s0xLXs0 | noIA | +0.0092 | 0.0008 / 0.0084 |
| E3s0xP4s0 | noIA | -0.0006 | 0.0095 / 0.0101 |
| E3s0xP4s1 | noIA | -0.0088 | 0.0003 / 0.0085 |
| E3s1xE3s2 | noIA | +0.0113 | 0.0042 / 0.0071 |
| E3s1xLXs0 | noIA | +0.0220 | 0.0022 / 0.0199 |
| E3s1xP4s0 | noIA | +0.0004 | 0.0060 / 0.0064 |
| E3s1xP4s1 | noIA | -0.0067 | 0.0023 / 0.0091 |
| E3s2xLXs0 | noIA | +0.0101 | 0.0110 / 0.0210 |
| E3s2xP4s0 | noIA | +0.0246 | 0.0003 / 0.0243 |
| E3s2xP4s1 | noIA | +0.0304 | 0.0095 / 0.0209 |
| J12s0xJ12s2 | noIA | -0.0071 | 0.0010 / 0.0061 |
| J12s1xJ12s2 | noIA | +0.0225 | 0.0446 / 0.0672 |
| LXs0xP4s0 | noIA | +0.0235 | 0.0106 / 0.0128 |
| LXs0xP4s1 | noIA | +0.0211 | 0.0099 / 0.0310 |
| P4s0xP4s1 | noIA | -0.0052 | 0.0014 / 0.0038 |
