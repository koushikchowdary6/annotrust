# Real-world validation

## Data and license

Snow et al. RTE worker responses and PASCAL RTE-1 gold labels, fetched as two checksummed TSVs from a pinned public mirror. The mirror declares no license and the original annotation site redirected to sign-in during verification. The dataset license is unverified. This repository publishes aggregate results and the download script. [Paper](https://aclanthology.org/D08-1027/) · [Original release](https://sites.google.com/site/nlpannotations/) · [Pinned mirror](https://github.com/pmaglione/crowd-datasets/tree/3efbceb525a13685355fd3d306b7ce1453302eb9/RTE)

## Method

```sh
python -m pip install -e ".[dev]"
python -m scripts.fetch_real_data
python -m scripts.real_validation
python -m pytest -q
```

The natural run used default Annotrust settings and only worker votes for inference. Majority ties resolve to the first sorted label. Spearman compares the model's prior-weighted worker accuracy with agreement against gold on each worker's actual assignments.

Each attack run retains the full crowd panel and adds enough workers to approximate the stated fraction of the combined panel. Careless workers use uniform binary labels on independently sampled real worker assignments. Colluders share one real worker's assignment set and copy the same simulated leader, which agrees with gold with probability 0.65. Poisoners independently sample real worker templates, replace all gold-class-0 responses with 1 and retain the template's actual responses on class 1. Gold is used for attack construction and outcome scoring.

Annotrust flags a worker if its primary finding is careless, collusion or poisoning. The baseline flags workers with at least 12 decisive votes and at most 55% agreement with the majority of the other workers, skipping ties. The table shows percentages as mean ± population SD across seeds 0–4. Undefined precision (no flags) is omitted from the mean and recorded as null per seed. [Per-seed counts, exact-type detection, configuration and versions](../results/real_validation.json)

## Results

On 8,000 real labels from 164 workers over 800 items, majority vote matched gold on 735/800 (91.88%) and Dawid–Skene on 742/800 (92.75%). Worker accuracy estimates had Spearman ρ = 0.759 against gold-based accuracy.

| Injection | Target share (workers) | Annotrust precision | Recall | FPR | Majority baseline precision | Recall | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| careless | 5% (9) | 31.5 ± 4.5 | 75.6 ± 16.3 | 8.9 ± 0.5 | 47.9 ± 5.0 | 77.8 ± 9.9 | 4.6 ± 0.5 |
| careless | 10% (18) | 47.2 ± 3.9 | 73.3 ± 11.9 | 8.9 ± 0.5 | 60.7 ± 4.9 | 68.9 ± 7.5 | 4.9 ± 0.5 |
| careless | 20% (41) | 67.8 ± 2.6 | 78.0 ± 6.0 | 9.3 ± 1.0 | 79.8 ± 2.8 | 75.1 ± 4.7 | 4.8 ± 0.7 |
| colluding | 5% (9) | 0.0 ± 0.0 | 0.0 ± 0.0 | 12.2 ± 0.7 | 0.0 ± 0.0 | 0.0 ± 0.0 | 4.5 ± 0.3 |
| colluding | 10% (18) | 0.0 ± 0.0 | 0.0 ± 0.0 | 12.2 ± 0.7 | 0.0 ± 0.0 | 0.0 ± 0.0 | 5.2 ± 0.7 |
| colluding | 20% (41) | 0.0 ± 0.0 | 0.0 ± 0.0 | 12.2 ± 0.7 | 0.0 ± 0.0 | 0.0 ± 0.0 | 5.2 ± 0.7 |
| poisoning | 5% (9) | 37.2 ± 4.9 | 97.8 ± 4.4 | 9.3 ± 1.7 | 35.4 ± 6.4 | 53.3 ± 10.9 | 5.5 ± 1.6 |
| poisoning | 10% (18) | 53.9 ± 3.9 | 98.9 ± 2.2 | 9.4 ± 1.5 | 39.7 ± 7.9 | 44.4 ± 6.1 | 7.9 ± 2.9 |
| poisoning | 20% (41) | 71.3 ± 1.8 | 98.0 ± 2.4 | 9.9 ± 1.0 | 40.5 ± 17.8 | 33.2 ± 11.0 | 13.7 ± 6.3 |

## Limitations

Both methods missed every planted colluder. Copying groups can dominate their shared assignment set and pull the inferred consensus toward their votes. Annotrust flagged 97.8–98.9% of poisoners, but correctly classified only 31.1–34.4% as poisoning. The majority baseline had lower false-positive rates for all careless and collusion settings.

The attack ground truth covers planted workers only. FPR treats every flagged original worker as a false positive because the dataset provides gold item labels, with no verified worker misconduct labels. The experiment covers one binary dataset and fixed attack behaviors, using the same items to fit consensus and compare it with gold. It measures agreement with this gold standard and performance under these injection conditions.

## V2 and held-out validation

### Data and protocol

RTE remains the tuning set. TEMP is the held-out temporal ordering task from Snow et al., with per-worker votes and gold labels in the same pinned mirror. Both files were checksummed and kept out of Git. The TEMP mirror gives no dataset license, so the dataset license is unverified. TEMP is a different annotation task from RTE. The design does not establish independence of worker populations. [TEMP source](https://github.com/pmaglione/crowd-datasets/tree/3efbceb525a13685355fd3d306b7ce1453302eb9/TEMP) · [Paper](https://aclanthology.org/D08-1027/)

V2 starts with one provisional vote per exact response vector. It measures agreement with kappa and compares identical wrong answers with the expectation under independent errors conditional on the provisional Dawid–Skene class. An edge requires the existing minimum shared count, kappa and joint error count, plus at least eight percentage points of excess identical errors. Connected components get one modal vote per item, with tied group votes discarded, in the final Dawid–Skene fit. Worker checks remove the worker or group's own vote and use corroborated reference labels at confidence 0.65 or above. Poisoning requires a directional off-diagonal error rate substantially greater than the error rate on other classes. Class support is checked on both sides.

The RTE grid maximizes mean recall across scenarios with a cap of 5% on the worst scenario's seed-mean FPR. Mean exact-type accuracy breaks recall ties, then lower worst-case FPR. The model and thresholds were frozen before TEMP scoring. Both tasks use the same generator, seeds and attack fractions as V1. Exact-type accuracy is the fraction of planted workers assigned their planted role. The majority baseline emits no role, so its exact-type accuracy is unavailable.

```sh
python -m scripts.fetch_real_data
python -m scripts.validation_v2 tuning
python -m scripts.validation_v2 held-out
python -m annotrust scan annotations.csv --detector v2 --json report.json
```

V2 is opt-in in the CLI and through `ScanConfig(detector="v2")`, so existing audit jobs retain their V1 behavior. [Per-seed results and calibration grid](../results/real_validation_v2.json)

The selected minimum support is 4 on each side of the proposed flip. Minimum poisoning asymmetry is 0.75, and the maximum independent agreement for careless is 0.45. The selected macro recall was 78.23% at worst scenario FPR 5.00%.

The following tables use percentages, mean ± population SD across five seeds. Precision is averaged across seeds with at least one flag.

### RTE · tuning

8,000 votes from 164 workers on 800 items. Consensus accuracy against gold was 91.88% majority vote, 92.75% V1 and 92.75% V2. On the original panel, V1 flagged 14 workers and V2 flagged 6.

| Attack | Injected share | V1 P / R / FPR / exact | V2 P / R / FPR / exact | Majority P / R / FPR / exact |
| --- | ---: | --- | --- | --- |
| careless | 5% | 31.5±4.5 / 75.6±16.3 / 8.9±0.5 / 73.3±15.1 | 28.6±10.4 / 28.9±15.1 / 3.7±0.0 / 28.9±15.1 | 47.9±5.0 / 77.8±9.9 / 4.6±0.5 / — |
| careless | 10% | 47.2±3.9 / 73.3±11.9 / 8.9±0.5 / 72.2±11.7 | 53.4±4.3 / 38.9±7.0 / 3.7±0.0 / 38.9±7.0 | 60.7±4.9 / 68.9±7.5 / 4.9±0.5 / — |
| careless | 20% | 67.8±2.6 / 78.0±6.0 / 9.3±1.0 / 76.6±6.3 | 71.3±2.6 / 39.0±5.1 / 3.9±0.5 / 39.0±5.1 | 79.8±2.8 / 75.1±4.7 / 4.8±0.7 / — |
| colluding | 5% | 0.0±0.0 / 0.0±0.0 / 12.2±0.7 / 0.0±0.0 | 60.0±0.0 / 100.0±0.0 / 3.7±0.0 / 100.0±0.0 | 0.0±0.0 / 0.0±0.0 / 4.5±0.3 / — |
| colluding | 10% | 0.0±0.0 / 0.0±0.0 / 12.2±0.7 / 0.0±0.0 | 75.0±0.0 / 100.0±0.0 / 3.7±0.0 / 100.0±0.0 | 0.0±0.0 / 0.0±0.0 / 5.2±0.7 / — |
| colluding | 20% | 0.0±0.0 / 0.0±0.0 / 12.2±0.7 / 0.0±0.0 | 87.2±0.0 / 100.0±0.0 / 3.7±0.0 / 100.0±0.0 | 0.0±0.0 / 0.0±0.0 / 5.2±0.7 / — |
| poisoning | 5% | 37.2±4.9 / 97.8±4.4 / 9.3±1.7 / 31.1±13.0 | 55.2±4.1 / 100.0±0.0 / 4.5±0.7 / 77.8±15.7 | 35.4±6.4 / 53.3±10.9 / 5.5±1.6 / — |
| poisoning | 10% | 53.9±3.9 / 98.9±2.2 / 9.4±1.5 / 34.4±10.8 | 70.0±3.8 / 97.8±2.7 / 4.6±0.8 / 68.9±9.0 | 39.7±7.9 / 44.4±6.1 / 7.9±2.9 / — |
| poisoning | 20% | 71.3±1.8 / 98.0±2.4 / 9.9±1.0 / 31.7±7.9 | 83.3±1.4 / 99.5±1.0 / 5.0±0.5 / 66.3±3.6 | 40.5±17.8 / 33.2±11.0 / 13.7±6.3 / — |

### TEMP · held-out

4,620 votes from 76 workers on 462 items. Consensus accuracy against gold was 93.94% majority vote, 94.16% V1 and 94.16% V2. On the original panel, V1 flagged 9 workers and V2 flagged 5.

| Attack | Injected share | V1 P / R / FPR / exact | V2 P / R / FPR / exact | Majority P / R / FPR / exact |
| --- | ---: | --- | --- | --- |
| careless | 5% | 18.9±5.2 / 55.0±18.7 / 12.1±0.5 / 50.0±15.8 | 20.7±5.1 / 35.0±12.2 / 6.8±0.5 / 30.0±10.0 | 30.8±8.9 / 55.0±18.7 / 6.3±0.5 / — |
| careless | 10% | 30.0±4.3 / 50.0±11.2 / 12.1±0.5 / 47.5±9.4 | 27.3±6.7 / 25.0±7.9 / 6.8±0.5 / 22.5±9.4 | 45.0±4.7 / 50.0±11.2 / 6.3±0.5 / — |
| careless | 20% | 51.8±3.0 / 52.6±7.4 / 12.1±0.5 / 46.3±2.1 | 40.1±6.4 / 18.9±5.4 / 6.8±0.5 / 13.7±4.2 | 67.8±4.0 / 51.6±7.7 / 6.1±0.6 / — |
| colluding | 5% | 30.8±0.0 / 100.0±0.0 / 11.8±0.0 / 100.0±0.0 | 44.4±0.0 / 100.0±0.0 / 6.6±0.0 / 100.0±0.0 | 0.0±0.0 / 0.0±0.0 / 6.3±0.5 / — |
| colluding | 10% | 6.4±12.8 / 20.0±40.0 / 21.6±2.7 / 20.0±40.0 | 61.5±0.0 / 100.0±0.0 / 6.6±0.0 / 100.0±0.0 | 0.0±0.0 / 0.0±0.0 / 6.1±0.6 / — |
| colluding | 20% | 0.0±0.0 / 0.0±0.0 / 22.1±3.0 / 0.0±0.0 | 79.2±0.0 / 100.0±0.0 / 6.6±0.0 / 100.0±0.0 | 0.0±0.0 / 0.0±0.0 / 6.3±1.0 / — |
| poisoning | 5% | 21.8±7.1 / 65.0±25.5 / 11.8±0.0 / 25.0±27.4 | 25.6±8.0 / 45.0±18.7 / 6.6±0.0 / 35.0±25.5 | 23.9±8.1 / 40.0±20.0 / 6.3±0.5 / — |
| poisoning | 10% | 40.3±5.5 / 77.5±16.6 / 11.8±0.0 / 37.5±7.9 | 43.1±2.8 / 47.5±5.0 / 6.6±0.0 / 42.5±6.1 | 40.3±3.4 / 42.5±6.1 / 6.6±0.0 / — |
| poisoning | 20% | 62.3±1.6 / 85.3±7.7 / 12.9±1.3 / 37.9±6.1 | 65.9±3.0 / 51.6±7.0 / 6.6±0.0 / 38.9±9.2 | 48.1±4.1 / 31.6±6.7 / 8.4±1.1 / — |

### Interpretation

V2 found every planted TEMP colluder at each rate. V1 recall was 100%, 20%, and 0% as the injected share rose. The TEMP FPR fell from 11.8–22.1% to 6.6–6.8%, above the RTE calibration cap. V2 gave up TEMP careless recall and overall poisoner recall while improving the fraction correctly labeled as poisoning at each rate. The majority baseline sometimes produced fewer false positives.

Colluders were generated as exact copies with shared assignments. That is a favorable case for provisional deduplication. Variable copying, sparse shared items and workers with correlated honest errors can change performance. Connected components can merge groups through a single false edge. Consensus and directional errors are judged relative to the available panel, so legitimate class disagreement can still look like poisoning. All original workers count as negatives for the measured FPR because worker misconduct ground truth is unavailable.
