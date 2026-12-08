# refs/: external documents (links, not copies)

The PNI Sensor files (RM3100 User Manual and Sales Sheet) are **not included** in the repository: the manual states “© Copyright 2013 PNI Sensor. All Rights Reserved. Reproduction, adaptation, or translation without prior written permission is prohibited”, and the Sales Sheet has no separate redistribution licence. Download them from the links below (checked 08.12.2026, Yekaterinburg time, UTC+5).

| Document | Numbers taken for `likelihood-rm3100.md` | URL |
|---|---|---|
| PNI RM3100 & RM2100 User Manual (the file is titled V16.0, the URL says V11.0) | Table 3-1: noise 30/20/15 nT at cycle count 50/100/200; 1.2 nT/√Hz; range ±800 µT; linearity 0.5 % over ±200 µT | https://www.pnisensor.com/wp-content/uploads/RM3100-RM2100-Sensor-Suite-User-Manual-V11.0.pdf |
| PNI RM3100 Sales Sheet (2020) | range ±1100 µT; max 3-axis rate 534/284/147 Hz (differs from the User Manual in the range) | https://www.pnisensor.com/wp-content/uploads/PNI-Sensor-RM3100-Sales-Sheet.pdf |
| PNI RM3100 Breakout Board User Manual r07 | useful cycle-count range | https://www.pnisensor.com/wp-content/uploads/RM3100-Breakout-Board-User-Manual-r07.pdf |
| PNI product page | “noise floor 4 pT/√Hz at 1 Hz”: **not used**, contradicts the User Manual | https://www.pnisensor.com/rm3100/ |
| QST QMC5883L Datasheet Rev. B | field resolution 2 mG = 200 nT | https://www.qstcorp.com/upload/pdf/202512/13-52-04%20QMC5883L%20Datasheet%20Rev.%20B.pdf |

The sources for the physics part (sensors, maps, MagNav, Qiskit/IBM) are numbered [S1]..[S68]; in this repository they are cited directly in the text of the documents.
