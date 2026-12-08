# ml-wind benchmark (synthetic)

Synthetic benchmark. Nothing here was measured on a real vehicle; the quantum model is a classical simulation trained on the ground and no quantum advantage is claimed.

## Estimators on held-out random-manoeuvre flights (RMSE, m/s, 95% CI over flights)

| model | air vel. | wind (level) | wind change / 10 s | params | MAC/sample | infer, us | train, s |
|---|---|---|---|---|---|---|---|
| VDM-literature | 1.01 [0.94, 1.08] | 3.24 [2.76, 3.71] | 0.46 [0.39, 0.53] | 2 | 4 | 12 | 0.0 |
| VDM-fit (LS on train logs) | 0.24 [0.21, 0.27] | 3.24 [2.76, 3.71] | 0.46 [0.39, 0.53] | 2 | 4 | 12 | 0.0 |
| Prior (train mean) | 3.88 [3.69, 4.08] | 3.24 [2.76, 3.71] | 0.46 [0.39, 0.53] | 0 | 0 | 1 | 0.0 |
| MLP-64 | 0.49 [0.46, 0.53] | 3.27 [2.80, 3.71] | 0.44 [0.39, 0.50] | 6662 | 6528 | 10 | 8.2 |
| TT-MLP-64 (r=4) | 0.38 [0.35, 0.41] | 3.24 [2.76, 3.67] | 0.44 [0.39, 0.50] | 1414 | 6528 | 70 | 47.5 |
| MLP-256 | 0.36 [0.33, 0.38] | 3.24 [2.76, 3.68] | 0.44 [0.38, 0.50] | 75782 | 75264 | 20 | 33.4 |
| TT-MLP-256 (r=8) | 0.31 [0.28, 0.34] | 3.23 [2.75, 3.68] | 0.44 [0.38, 0.50] | 7686 | 79360 | 83 | 173.5 |
| MLP-PCA4-h8 | 0.91 [0.87, 0.96] | 3.23 [2.75, 3.69] | 0.46 [0.39, 0.53] | 94 | 80 | 11 | 3.0 |
| MLP-PCA4-h32 | 0.87 [0.82, 0.91] | 3.24 [2.75, 3.69] | 0.46 [0.39, 0.53] | 358 | 320 | 9 | 3.1 |
| MLP-PCA6-h8 | 0.84 [0.80, 0.88] | 3.23 [2.75, 3.68] | 0.46 [0.39, 0.52] | 110 | 96 | 10 | 2.4 |
| MLP-PCA6-h32 | 0.77 [0.72, 0.81] | 3.23 [2.75, 3.68] | 0.46 [0.39, 0.52] | 422 | 384 | 10 | 3.9 |
| MLP-PCA8-h8 | 0.80 [0.77, 0.84] | 3.24 [2.75, 3.69] | 0.46 [0.39, 0.52] | 126 | 112 | 10 | 2.5 |
| MLP-PCA8-h32 | 0.82 [0.78, 0.86] | 3.23 [2.74, 3.69] | 0.46 [0.39, 0.52] | 486 | 448 | 10 | 1.7 |
| VQC-4q-L3 | 2.65 [2.47, 2.83] | 3.22 [2.74, 3.66] | 0.46 [0.39, 0.53] | 54 | n/a | 886 | 47.5 |
| VQC-6q-L3 | 2.41 [2.24, 2.57] | 3.23 [2.75, 3.69] | 0.46 [0.39, 0.53] | 78 | n/a | 1347 | 98.7 |
| VQC-8q-L3 | 2.32 [2.14, 2.50] | 3.23 [2.74, 3.69] | 0.46 [0.39, 0.53] | 102 | n/a | 1888 | 753.1 |

## 36 km out-and-back, 30 runs (median position error, m, 95% bootstrap CI)

Leg 1800 s at 10 m/s commanded air speed. Mean wind 4.5 m/s. Air path 32.6 km, ground path 36.0 km (means).

### heading error: OU 0.5 deg (time-varying)

| variant | turn-around (t = 1800 s) | home (t = 3599 s) |
|---|---|---|
| oracle: true air velocity, no wind estimate | 8342 [4939, 11508] | 16577 [9791, 22783] |
| oracle: true air velocity + true wind | 52 [42, 79] | 58 [29, 99] |
| oracle: true air velocity + wind with 1% scale error | 75 [57, 115] | 148 [120, 227] |
| oracle: true air velocity + wind with 3% scale error | 250 [168, 319] | 493 [303, 636] |
| oracle: true air velocity + wind with 10% scale error | 841 [518, 1088] | 1635 [984, 2199] |
| oracle: true air velocity + wind with 30% scale error | 2443 [1500, 3418] | 4956 [2941, 6773] |
| VDM-literature | no wind estimate | 10082 [7385, 11401] | 16554 [9783, 22754] |
| VDM-literature | + TRUE wind (oracle anchor) | 4511 [4196, 4677] | 85 [49, 134] |
| VDM-fit (LS on train logs) | no wind estimate | 8479 [5403, 11505] | 16567 [9791, 22776] |
| VDM-fit (LS on train logs) | + TRUE wind (oracle anchor) | 470 [294, 604] | 61 [37, 97] |
| Prior (train mean) | no wind estimate | 11093 [8795, 14414] | 16596 [9808, 22833] |
| Prior (train mean) | + TRUE wind (oracle anchor) | 9749 [9724, 9780] | 29 [19, 36] |
| MLP-64 | no wind estimate | 8164 [5224, 11351] | 16702 [10365, 22356] |
| MLP-64 | + TRUE wind (oracle anchor) | 549 [422, 667] | 613 [562, 638] |
| MLP-64 | + model wind | 8303 [5607, 11078] | 17222 [10912, 21863] |
| TT-MLP-64 (r=4) | no wind estimate | 8827 [5280, 11419] | 16615 [9673, 22683] |
| TT-MLP-64 (r=4) | + TRUE wind (oracle anchor) | 648 [541, 787] | 389 [321, 480] |
| TT-MLP-64 (r=4) | + model wind | 9226 [5886, 10956] | 16551 [10133, 22586] |
| MLP-256 | no wind estimate | 8187 [5481, 11248] | 16424 [9444, 23014] |
| MLP-256 | + TRUE wind (oracle anchor) | 708 [591, 793] | 500 [473, 521] |
| MLP-256 | + model wind | 8560 [5935, 10698] | 16608 [10523, 21996] |
| TT-MLP-256 (r=8) | no wind estimate | 8394 [5326, 11454] | 16507 [9660, 22892] |
| TT-MLP-256 (r=8) | + TRUE wind (oracle anchor) | 404 [327, 478] | 255 [238, 279] |
| TT-MLP-256 (r=8) | + model wind | 8144 [5615, 11109] | 16818 [10536, 22412] |
| MLP-PCA4-h8 | no wind estimate | 8064 [5254, 11450] | 16574 [9914, 22783] |
| MLP-PCA4-h8 | + TRUE wind (oracle anchor) | 638 [474, 944] | 147 [96, 171] |
| MLP-PCA4-h8 | + model wind | 8497 [5378, 11566] | 16842 [10144, 22500] |
| MLP-PCA4-h32 | no wind estimate | 8339 [5430, 11513] | 16580 [9912, 22778] |
| MLP-PCA4-h32 | + TRUE wind (oracle anchor) | 487 [347, 659] | 144 [95, 169] |
| MLP-PCA4-h32 | + model wind | 8748 [5793, 11416] | 17001 [10614, 22245] |
| MLP-PCA6-h8 | no wind estimate | 8213 [5367, 11505] | 16496 [9619, 22902] |
| MLP-PCA6-h8 | + TRUE wind (oracle anchor) | 464 [362, 803] | 254 [225, 277] |
| MLP-PCA6-h8 | + model wind | 8729 [5392, 11609] | 16714 [9680, 22416] |
| MLP-PCA6-h32 | no wind estimate | 8006 [5250, 11408] | 16616 [9746, 22645] |
| MLP-PCA6-h32 | + TRUE wind (oracle anchor) | 665 [548, 817] | 282 [260, 309] |
| MLP-PCA6-h32 | + model wind | 8385 [5243, 11564] | 16748 [9969, 22474] |
| MLP-PCA8-h8 | no wind estimate | 8443 [5324, 11560] | 16584 [9833, 22693] |
| MLP-PCA8-h8 | + TRUE wind (oracle anchor) | 505 [295, 581] | 213 [192, 228] |
| MLP-PCA8-h8 | + model wind | 8621 [5253, 11646] | 16578 [9680, 22577] |
| MLP-PCA8-h32 | no wind estimate | 8274 [5283, 11522] | 16669 [10189, 22579] |
| MLP-PCA8-h32 | + TRUE wind (oracle anchor) | 453 [388, 777] | 431 [392, 472] |
| MLP-PCA8-h32 | + model wind | 8599 [5258, 11653] | 16575 [10087, 22633] |
| VQC-4q-L3 | no wind estimate | 8968 [7123, 10820] | 16688 [9799, 22617] |
| VQC-4q-L3 | + TRUE wind (oracle anchor) | 4707 [4630, 4790] | 325 [313, 344] |
| VQC-4q-L3 | + model wind | 8868 [7539, 11337] | 16761 [9183, 22476] |
| VQC-6q-L3 | no wind estimate | 7536 [6127, 11984] | 16741 [10252, 22513] |
| VQC-6q-L3 | + TRUE wind (oracle anchor) | 1887 [1603, 2438] | 530 [497, 591] |
| VQC-6q-L3 | + model wind | 8111 [5670, 11456] | 17281 [11013, 22322] |
| VQC-8q-L3 | no wind estimate | 7997 [5920, 11679] | 16730 [10132, 22542] |
| VQC-8q-L3 | + TRUE wind (oracle anchor) | 2393 [2288, 2571] | 517 [484, 561] |
| VQC-8q-L3 | + model wind | 8114 [5911, 11765] | 17030 [10349, 22369] |

### heading error: constant 0.5 deg

| variant | turn-around (t = 1800 s) | home (t = 3599 s) |
|---|---|---|
| oracle: true air velocity, no wind estimate | 8417 [4946, 11482] | 16600 [9781, 22877] |
| oracle: true air velocity + true wind | 142 [141, 142] | 9 [9, 9] |
| oracle: true air velocity + wind with 1% scale error | 149 [117, 188] | 163 [95, 229] |
| oracle: true air velocity + wind with 3% scale error | 267 [192, 306] | 495 [288, 689] |
| oracle: true air velocity + wind with 10% scale error | 823 [597, 1108] | 1657 [973, 2292] |
| oracle: true air velocity + wind with 30% scale error | 2519 [1549, 3374] | 4978 [2931, 6867] |
| VDM-literature | no wind estimate | 10139 [7417, 11470] | 16584 [9768, 22871] |
| VDM-literature | + TRUE wind (oracle anchor) | 4517 [4200, 4680] | 23 [19, 28] |
| VDM-fit (LS on train logs) | no wind estimate | 8542 [5415, 11480] | 16591 [9780, 22867] |
| VDM-fit (LS on train logs) | + TRUE wind (oracle anchor) | 479 [310, 623] | 13 [9, 17] |
| Prior (train mean) | no wind estimate | 11106 [8826, 14404] | 16604 [9804, 22871] |
| Prior (train mean) | + TRUE wind (oracle anchor) | 9754 [9722, 9774] | 23 [23, 23] |
| MLP-64 | no wind estimate | 8227 [5229, 11328] | 16727 [10357, 22382] |
| MLP-64 | + TRUE wind (oracle anchor) | 561 [415, 682] | 614 [592, 638] |
| MLP-64 | + model wind | 8218 [5648, 11054] | 17183 [10965, 21888] |
| TT-MLP-64 (r=4) | no wind estimate | 8902 [5298, 11373] | 16639 [9660, 22777] |
| TT-MLP-64 (r=4) | + TRUE wind (oracle anchor) | 659 [502, 801] | 353 [318, 398] |
| TT-MLP-64 (r=4) | + model wind | 9296 [5846, 10988] | 16575 [10120, 22680] |
| MLP-256 | no wind estimate | 8098 [5485, 11226] | 16445 [9432, 23102] |
| MLP-256 | + TRUE wind (oracle anchor) | 736 [537, 807] | 486 [480, 498] |
| MLP-256 | + model wind | 8534 [6047, 10788] | 16628 [10511, 22016] |
| TT-MLP-256 (r=8) | no wind estimate | 8456 [5336, 11429] | 16529 [9648, 22926] |
| TT-MLP-256 (r=8) | + TRUE wind (oracle anchor) | 427 [321, 515] | 236 [222, 257] |
| TT-MLP-256 (r=8) | + model wind | 8057 [5694, 11084] | 16802 [10570, 22437] |
| MLP-PCA4-h8 | no wind estimate | 8126 [5294, 11427] | 16598 [9904, 22836] |
| MLP-PCA4-h8 | + TRUE wind (oracle anchor) | 648 [445, 948] | 135 [128, 146] |
| MLP-PCA4-h8 | + model wind | 8557 [5392, 11542] | 16865 [10133, 22531] |
| MLP-PCA4-h32 | no wind estimate | 8401 [5442, 11489] | 16604 [9902, 22840] |
| MLP-PCA4-h32 | + TRUE wind (oracle anchor) | 514 [390, 658] | 127 [123, 144] |
| MLP-PCA4-h32 | + model wind | 8807 [5823, 11461] | 17025 [10603, 22271] |
| MLP-PCA6-h8 | no wind estimate | 8275 [5377, 11481] | 16518 [9607, 22993] |
| MLP-PCA6-h8 | + TRUE wind (oracle anchor) | 475 [399, 795] | 240 [235, 256] |
| MLP-PCA6-h8 | + model wind | 8766 [5407, 11573] | 16736 [9684, 22532] |
| MLP-PCA6-h32 | no wind estimate | 8068 [5258, 11386] | 16639 [9735, 22731] |
| MLP-PCA6-h32 | + TRUE wind (oracle anchor) | 696 [527, 822] | 285 [278, 295] |
| MLP-PCA6-h32 | + model wind | 8446 [5254, 11541] | 16771 [9958, 22584] |
| MLP-PCA8-h8 | no wind estimate | 8505 [5336, 11535] | 16608 [9821, 22783] |
| MLP-PCA8-h8 | + TRUE wind (oracle anchor) | 529 [348, 597] | 196 [179, 207] |
| MLP-PCA8-h8 | + model wind | 8611 [5269, 11610] | 16602 [9668, 22668] |
| MLP-PCA8-h32 | no wind estimate | 8336 [5294, 11498] | 16695 [10180, 22605] |
| MLP-PCA8-h32 | + TRUE wind (oracle anchor) | 472 [411, 785] | 439 [415, 454] |
| MLP-PCA8-h32 | + model wind | 8588 [5275, 11616] | 16600 [10078, 22659] |
| VQC-4q-L3 | no wind estimate | 8876 [7120, 10687] | 16708 [9791, 22687] |
| VQC-4q-L3 | + TRUE wind (oracle anchor) | 4690 [4617, 4802] | 315 [308, 326] |
| VQC-4q-L3 | + model wind | 8780 [7436, 11226] | 16770 [9185, 22546] |
| VQC-6q-L3 | no wind estimate | 7586 [6158, 11975] | 16766 [10244, 22535] |
| VQC-6q-L3 | + TRUE wind (oracle anchor) | 1832 [1598, 2487] | 540 [471, 606] |
| VQC-6q-L3 | + model wind | 8107 [5791, 11484] | 17305 [11014, 22412] |
| VQC-8q-L3 | no wind estimate | 7846 [6057, 11671] | 16752 [10124, 22618] |
| VQC-8q-L3 | + TRUE wind (oracle anchor) | 2418 [2283, 2571] | 506 [472, 539] |
| VQC-8q-L3 | + model wind | 8036 [6018, 11756] | 17052 [10341, 22387] |

### heading error: no heading error

| variant | turn-around (t = 1800 s) | home (t = 3599 s) |
|---|---|---|
| oracle: true air velocity, no wind estimate | 8427 [4912, 11518] | 16600 [9781, 22877] |
| oracle: true air velocity + true wind | 0 [0, 0] | 9 [9, 9] |
| oracle: true air velocity + wind with 1% scale error | 84 [49, 115] | 163 [95, 230] |
| oracle: true air velocity + wind with 3% scale error | 253 [147, 346] | 495 [289, 689] |
| oracle: true air velocity + wind with 10% scale error | 843 [491, 1152] | 1658 [974, 2292] |
| oracle: true air velocity + wind with 30% scale error | 2528 [1474, 3456] | 4978 [2931, 6867] |
| VDM-literature | no wind estimate | 10131 [7361, 11493] | 16584 [9769, 22871] |
| VDM-literature | + TRUE wind (oracle anchor) | 4511 [4196, 4678] | 23 [19, 28] |
| VDM-fit (LS on train logs) | no wind estimate | 8503 [5375, 11515] | 16591 [9780, 22867] |
| VDM-fit (LS on train logs) | + TRUE wind (oracle anchor) | 455 [259, 594] | 13 [9, 17] |
| Prior (train mean) | no wind estimate | 11089 [8799, 14411] | 16604 [9804, 22871] |
| Prior (train mean) | + TRUE wind (oracle anchor) | 9751 [9725, 9779] | 23 [23, 23] |
| MLP-64 | no wind estimate | 8188 [5197, 11360] | 16725 [10355, 22381] |
| MLP-64 | + TRUE wind (oracle anchor) | 512 [410, 704] | 614 [592, 638] |
| MLP-64 | + model wind | 8293 [5628, 11088] | 17187 [10961, 21886] |
| TT-MLP-64 (r=4) | no wind estimate | 8918 [5252, 11464] | 16641 [9661, 22777] |
| TT-MLP-64 (r=4) | + TRUE wind (oracle anchor) | 649 [546, 753] | 353 [318, 398] |
| TT-MLP-64 (r=4) | + model wind | 9314 [5840, 10995] | 16577 [10122, 22680] |
| MLP-256 | no wind estimate | 8178 [5454, 11257] | 16446 [9434, 23103] |
| MLP-256 | + TRUE wind (oracle anchor) | 668 [580, 795] | 486 [480, 498] |
| MLP-256 | + model wind | 8548 [5936, 10784] | 16629 [10513, 22017] |
| TT-MLP-256 (r=8) | no wind estimate | 8417 [5298, 11463] | 16529 [9649, 22926] |
| TT-MLP-256 (r=8) | + TRUE wind (oracle anchor) | 402 [271, 476] | 236 [222, 258] |
| TT-MLP-256 (r=8) | + model wind | 8134 [5620, 11120] | 16799 [10572, 22437] |
| MLP-PCA4-h8 | no wind estimate | 8087 [5264, 11459] | 16598 [9903, 22836] |
| MLP-PCA4-h8 | + TRUE wind (oracle anchor) | 637 [453, 943] | 135 [127, 146] |
| MLP-PCA4-h8 | + model wind | 8519 [5351, 11576] | 16865 [10133, 22531] |
| MLP-PCA4-h32 | no wind estimate | 8363 [5403, 11523] | 16604 [9901, 22839] |
| MLP-PCA4-h32 | + TRUE wind (oracle anchor) | 471 [336, 657] | 127 [123, 144] |
| MLP-PCA4-h32 | + model wind | 8770 [5782, 11492] | 17025 [10603, 22271] |
| MLP-PCA6-h8 | no wind estimate | 8237 [5339, 11514] | 16519 [9608, 22991] |
| MLP-PCA6-h8 | + TRUE wind (oracle anchor) | 446 [351, 802] | 240 [235, 256] |
| MLP-PCA6-h8 | + model wind | 8752 [5364, 11559] | 16736 [9683, 22530] |
| MLP-PCA6-h32 | no wind estimate | 8029 [5223, 11417] | 16640 [9735, 22733] |
| MLP-PCA6-h32 | + TRUE wind (oracle anchor) | 669 [527, 813] | 285 [278, 295] |
| MLP-PCA6-h32 | + model wind | 8409 [5216, 11573] | 16772 [9958, 22584] |
| MLP-PCA8-h8 | no wind estimate | 8467 [5296, 11570] | 16609 [9821, 22784] |
| MLP-PCA8-h8 | + TRUE wind (oracle anchor) | 491 [279, 578] | 196 [180, 207] |
| MLP-PCA8-h8 | + model wind | 8707 [5225, 11596] | 16602 [9668, 22669] |
| MLP-PCA8-h32 | no wind estimate | 8298 [5255, 11532] | 16694 [10178, 22605] |
| MLP-PCA8-h32 | + TRUE wind (oracle anchor) | 442 [359, 777] | 439 [415, 454] |
| MLP-PCA8-h32 | + model wind | 8684 [5231, 11602] | 16600 [10076, 22658] |
| VQC-4q-L3 | no wind estimate | 8900 [7123, 10778] | 16708 [9791, 22689] |
| VQC-4q-L3 | + TRUE wind (oracle anchor) | 4714 [4631, 4763] | 315 [308, 326] |
| VQC-4q-L3 | + model wind | 8801 [7538, 11295] | 16770 [9186, 22548] |
| VQC-6q-L3 | no wind estimate | 7577 [6114, 11981] | 16766 [10241, 22535] |
| VQC-6q-L3 | + TRUE wind (oracle anchor) | 1850 [1619, 2447] | 540 [471, 606] |
| VQC-6q-L3 | + model wind | 8107 [5677, 11428] | 17305 [11015, 22416] |
| VQC-8q-L3 | no wind estimate | 7955 [5957, 11685] | 16753 [10121, 22622] |
| VQC-8q-L3 | + TRUE wind (oracle anchor) | 2384 [2274, 2572] | 506 [472, 539] |
| VQC-8q-L3 | + model wind | 8110 [5909, 11771] | 17052 [10338, 22387] |

## Statevector scaling (ground side)

| qubits | layers | statevector, GiB | circuit params | Aer 1 circuit, s | grad step est. (batch 32), s |
|---|---|---|---|---|---|
| 4 | 3 | 2.384e-07 | 24 | 0.000997 | 1.53 |
| 8 | 3 | 3.815e-06 | 48 | 0.00222 | 6.81 |
| 12 | 3 | 6.104e-05 | 72 | 0.00399 | 18.4 |
| 16 | 3 | 0.0009766 | 96 | 0.0163 | 100 |
| 20 | 3 | 0.01562 | 120 | 0.283 | 2.17e+03 |
| 22 | 3 | 0.0625 | 132 | 1.29 | 1.09e+04 |
| 24 | 3 | 0.25 | 144 | 5.33 | 4.91e+04 |
