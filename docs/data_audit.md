# Data audit — SWELL-KW

Source : `data/raw/0_SWELL/3 - Feature dataset/per sensor/` (questionnaires exclus à ce stade).
Table `load_swell_data` : 3 139 × 158 (4 clés + 154 features, 25 participants).

## Fichiers (`io.py`)
- Retenus (`PP`, `Condition`, départ `13:16` pour `PP1` bloc 1) : `A-Sheet_1`, `B-sheet_1`, `C-sheet_2`, `D-final`.
- Écartés : `A-Sheet_3` (`SnMouseDistance` dupliquée), `B-sheet_2` (pas de `Condition`, départ `13:14`), `C-sheet_1` (pas de `Condition`, démarre à `PP18`), `C-sheet_3` (`=A1/3` en ligne 1, pas de `Condition`), `C-sheet_4` (`Condition` vide, départ `13:15`).

## Anomalies & nettoyage
- `A` (Ulog) : `#VALUE!` (2 cellules `SnMouseDistance`), `999` (31 lignes `PP11`/`PP16`), `Unnamed:*` → `na_values=["#VALUE!", "999"]` et drop.
- `B` (FaceReader) : `;` / décimale `,`, `999`, `Unnamed:*` → `sep=";"`, `decimal=","`, `na_values=[999]` et drop.
- `C` (Kinect) : mois décalé sur `timestamp` (`20120818` vs `20120918`), colonne `Added` → concat par position après vérif de `["PP", "Blok", "Condition"]` et drop.
- `D` (Physio) : `C` → `Blok`, `999` + `Unnamed:*`, 7 timestamps tronqués (`...T162`) paddés à 18 car., 1 ligne orpheline vide (`PP3`, `20120924T112700000`) écartée par `how="left"`.
- Point ouvert : 42 écarts d'heure `A` vs `C` à partir de `PP23` (index 2758).

## Impacts modélisation
- `Condition` : N=1 028, I=996, T=664, R=451 (décision sur `R` déportée dans le YAML).
- `NaN` : HR/RMSSD ~52,5 % (`PP8`/`PP11` à 100 %), SCL ~17,9 % (`PP23` ~95 %), Kinect ~13–20 %, FaceReader 183 lignes (~5,8 %), Ulog 31 lignes (~1 %) → pas de `.dropna()`, imputation dans le `Pipeline`.
- Validation groupée par `PP`, en rapportant moyenne et dispersion sur les 25 sujets.
