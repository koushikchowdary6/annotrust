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

## V3 two-stage detector

V3 groups workers using V2 pair evidence, then fits Dawid–Skene with one vote per group. It screens each worker using top-label agreement and the strongest supported confusion-matrix flip against the deduplicated consensus. V2's directional check assigns the poisoning label only after the screen flags a worker.

RTE and TEMP were jointly used for tuning. Both datasets and every attack/rate combination contributed equally to macro recall. The search selected the highest recall at a worst-scenario mean FPR of at most 5%, then used exact-type accuracy and lower FPR to break ties. The selected pair thresholds were kappa 0.55, shared-error excess 0.10 and 5 shared identical errors. Worker screening selected a 0.45 agreement cutoff and a flip-rate threshold of 1.00. That flip threshold effectively disables the smoothed standalone flip trigger, so V3 did not recover V1's poisoner recall. The frozen configuration achieved 30.40% tuning macro recall and 4.27% worst-scenario FPR.

The original three attacks were retained. Added attacks copy a leader with probability 70% or 85%, copy on a shared half of assignments, force flips on 50% of target-class assignments, or generate workers with 60% expected accuracy. Multiclass random errors draw uniformly from the other classes. The majority baseline flags low agreement with a leave-one-out item majority and does not assign attack types.

### Final held-out: Snow WSD

The final test used 1,770 original labels from 34 workers on 177 gold items and three classes. Configuration and tuning results were committed at `8603eb0` before downloading and scoring WSD. The pinned public mirror provides the worker and gold tables. Its dataset license is unverified. Raw tables were kept local. [WSD source](https://github.com/pmaglione/crowd-datasets/tree/3efbceb525a13685355fd3d306b7ce1453302eb9/WSD) · [Paper](https://aclanthology.org/D08-1027/)

V3 remains opt-in as `annotrust scan annotations.csv --detector v3`. On WSD, V3 macro recall was 59.58% and macro FPR was 0.64%. V1 reached 73.13% recall and 6.84% FPR, V2 reached 64.06% and 1.99%, and the majority baseline reached 31.15% and 0.00%. V3 recalled 70–85% of 70%-copy attackers, versus 40–45% in V1. It missed all partial-overlap attackers at 20% share and identified none of the 50%-flip attackers by exact type. Worst held-out scenario FPR was 5.88% for 85%-copy at 20% share. The tuning cap did not transfer to that scenario.

The table entries are precision / recall / FPR / exact-type accuracy, in percent as mean ± population SD over five seeds. Precision excludes seeds with no predictions. Exact type measures the fraction of planted workers correctly assigned their planted role. A dash means undefined or unavailable. FPR counts all original workers as negatives, as confirmed misconduct labels are unavailable.

[Per-seed counts, configuration and source checksums](../results/real_validation_v3.json). Reproduce tuning with `python -m scripts.validation_v3 tuning`. To reproduce the first final run, check out the recorded freeze commit in a clean checkout, fetch the tuning data with `python -m scripts.fetch_real_data` if needed, and run `python -m scripts.validation_v3 final`.

#### WSD (final held-out)

| Attack | Share | V1 | V2 | V3 | Majority |
| --- | ---: | --- | --- | --- | --- |
| careless | 5% | 100.0±0.0 / 100.0±0.0 / 0.0±0.0 / 100.0±0.0 | 100.0±0.0 / 100.0±0.0 / 0.0±0.0 / 100.0±0.0 | 100.0±0.0 / 100.0±0.0 / 0.0±0.0 / 100.0±0.0 | 100.0±0.0 / 100.0±0.0 / 0.0±0.0 / — |
| careless | 10% | 100.0±0.0 / 100.0±0.0 / 0.0±0.0 / 100.0±0.0 | 100.0±0.0 / 90.0±12.2 / 0.0±0.0 / 90.0±12.2 | 100.0±0.0 / 90.0±12.2 / 0.0±0.0 / 90.0±12.2 | 100.0±0.0 / 100.0±0.0 / 0.0±0.0 / — |
| careless | 20% | 100.0±0.0 / 97.5±5.0 / 0.0±0.0 / 97.5±5.0 | 100.0±0.0 / 90.0±5.0 / 0.0±0.0 / 90.0±5.0 | 100.0±0.0 / 90.0±5.0 / 0.0±0.0 / 90.0±5.0 | 100.0±0.0 / 97.5±5.0 / 0.0±0.0 / — |
| colluding | 5% | 100.0±0.0 / 100.0±0.0 / 0.0±0.0 / 100.0±0.0 | 100.0±0.0 / 100.0±0.0 / 0.0±0.0 / 100.0±0.0 | 100.0±0.0 / 100.0±0.0 / 0.0±0.0 / 100.0±0.0 | — / 0.0±0.0 / 0.0±0.0 / — |
| colluding | 10% | 66.4±41.1 / 100.0±0.0 / 24.7±30.3 / 100.0±0.0 | 100.0±0.0 / 100.0±0.0 / 0.0±0.0 / 100.0±0.0 | 100.0±0.0 / 100.0±0.0 / 0.0±0.0 / 100.0±0.0 | — / 0.0±0.0 / 0.0±0.0 / — |
| colluding | 20% | 49.4±44.7 / 60.0±49.0 / 41.8±41.5 / 60.0±49.0 | 100.0±0.0 / 100.0±0.0 / 0.0±0.0 / 100.0±0.0 | 100.0±0.0 / 100.0±0.0 / 0.0±0.0 / 100.0±0.0 | — / 0.0±0.0 / 0.0±0.0 / — |
| poisoning | 5% | 100.0±0.0 / 100.0±0.0 / 0.0±0.0 / 30.0±24.5 | 100.0±0.0 / 100.0±0.0 / 0.0±0.0 / 90.0±20.0 | 100.0±0.0 / 40.0±37.4 / 0.0±0.0 / 30.0±24.5 | 100.0±0.0 / 100.0±0.0 / 0.0±0.0 / — |
| poisoning | 10% | 100.0±0.0 / 100.0±0.0 / 0.0±0.0 / 60.0±20.0 | 100.0±0.0 / 100.0±0.0 / 0.0±0.0 / 70.0±18.7 | 100.0±0.0 / 70.0±18.7 / 0.0±0.0 / 40.0±30.0 | 100.0±0.0 / 100.0±0.0 / 0.0±0.0 / — |
| poisoning | 20% | 100.0±0.0 / 97.5±5.0 / 0.0±0.0 / 67.5±12.7 | 100.0±0.0 / 97.5±5.0 / 0.0±0.0 / 60.0±5.0 | 100.0±0.0 / 80.0±12.7 / 0.0±0.0 / 42.5±17.0 | 100.0±0.0 / 97.5±5.0 / 0.0±0.0 / — |
| copy_70 | 5% | 100.0±0.0 / 40.0±49.0 / 0.0±0.0 / 40.0±49.0 | 100.0±0.0 / 40.0±49.0 / 0.0±0.0 / 40.0±49.0 | 100.0±0.0 / 80.0±40.0 / 0.0±0.0 / 80.0±40.0 | — / 0.0±0.0 / 0.0±0.0 / — |
| copy_70 | 10% | 100.0±0.0 / 45.0±40.0 / 0.0±0.0 / 40.0±37.4 | 100.0±0.0 / 40.0±37.4 / 0.0±0.0 / 40.0±37.4 | 100.0±0.0 / 85.0±20.0 / 0.0±0.0 / 85.0±20.0 | 100.0±0.0 / 5.0±10.0 / 0.0±0.0 / — |
| copy_70 | 20% | 60.0±49.0 / 40.0±33.0 / 25.3±31.0 / 35.0±31.0 | 62.1±46.5 / 40.0±26.7 / 18.8±23.1 / 40.0±26.7 | 90.8±18.5 / 70.0±10.0 / 3.5±7.1 / 70.0±10.0 | 100.0±0.0 / 5.0±10.0 / 0.0±0.0 / — |
| copy_85 | 5% | 100.0±0.0 / 100.0±0.0 / 0.0±0.0 / 100.0±0.0 | 100.0±0.0 / 100.0±0.0 / 0.0±0.0 / 100.0±0.0 | 100.0±0.0 / 100.0±0.0 / 0.0±0.0 / 100.0±0.0 | — / 0.0±0.0 / 0.0±0.0 / — |
| copy_85 | 10% | 83.1±33.8 / 95.0±10.0 / 12.9±25.9 / 95.0±10.0 | 100.0±0.0 / 95.0±10.0 / 0.0±0.0 / 95.0±10.0 | 100.0±0.0 / 100.0±0.0 / 0.0±0.0 / 100.0±0.0 | — / 0.0±0.0 / 0.0±0.0 / — |
| copy_85 | 20% | 58.4±35.2 / 95.0±6.1 / 35.9±34.6 / 95.0±6.1 | 77.0±28.3 / 95.0±6.1 / 12.9±16.3 / 95.0±6.1 | 88.9±22.2 / 82.5±29.2 / 5.9±11.8 / 82.5±29.2 | 100.0±0.0 / 2.5±5.0 / 0.0±0.0 / — |
| partial_overlap | 5% | 100.0±0.0 / 80.0±40.0 / 0.0±0.0 / 80.0±40.0 | 100.0±0.0 / 80.0±40.0 / 0.0±0.0 / 80.0±40.0 | 100.0±0.0 / 40.0±49.0 / 0.0±0.0 / 40.0±49.0 | — / 0.0±0.0 / 0.0±0.0 / — |
| partial_overlap | 10% | 85.7±28.6 / 95.0±10.0 / 5.9±11.8 / 95.0±10.0 | 100.0±0.0 / 95.0±10.0 / 0.0±0.0 / 95.0±10.0 | 100.0±0.0 / 50.0±44.7 / 0.0±0.0 / 50.0±44.7 | — / 0.0±0.0 / 0.0±0.0 / — |
| partial_overlap | 20% | 67.5±41.5 / 62.5±35.4 / 17.6±23.5 / 62.5±35.4 | 60.0±49.0 / 47.5±42.1 / 15.9±22.0 / 47.5±42.1 | 0.0±0.0 / 0.0±0.0 / 4.1±5.8 / 0.0±0.0 | — / 0.0±0.0 / 0.0±0.0 / — |
| poison_50 | 5% | 100.0±0.0 / 30.0±24.5 / 0.0±0.0 / 30.0±24.5 | — / 0.0±0.0 / 0.0±0.0 / 0.0±0.0 | 50.0±0.0 / 10.0±20.0 / 0.6±1.2 / 0.0±0.0 | — / 0.0±0.0 / 0.0±0.0 / — |
| poison_50 | 10% | 100.0±0.0 / 55.0±18.7 / 0.0±0.0 / 50.0±22.4 | 100.0±0.0 / 10.0±12.2 / 0.0±0.0 / 0.0±0.0 | 83.3±23.6 / 15.0±12.2 / 0.6±1.2 / 0.0±0.0 | 100.0±0.0 / 20.0±24.5 / 0.0±0.0 / — |
| poison_50 | 20% | 100.0±0.0 / 65.0±12.2 / 0.0±0.0 / 57.5±17.0 | 100.0±0.0 / 12.5±7.9 / 0.0±0.0 / 0.0±0.0 | 95.0±10.0 / 22.5±9.4 / 0.6±1.2 / 0.0±0.0 | 100.0±0.0 / 22.5±9.4 / 0.0±0.0 / — |
| careless_60 | 5% | 100.0±0.0 / 30.0±24.5 / 0.0±0.0 / 30.0±24.5 | — / 0.0±0.0 / 0.0±0.0 / 0.0±0.0 | — / 0.0±0.0 / 0.0±0.0 / 0.0±0.0 | 100.0±0.0 / 30.0±24.5 / 0.0±0.0 / — |
| careless_60 | 10% | 100.0±0.0 / 35.0±20.0 / 0.0±0.0 / 35.0±20.0 | — / 0.0±0.0 / 0.0±0.0 / 0.0±0.0 | — / 0.0±0.0 / 0.0±0.0 / 0.0±0.0 | 100.0±0.0 / 35.0±20.0 / 0.0±0.0 / — |
| careless_60 | 20% | 100.0±0.0 / 32.5±12.7 / 0.0±0.0 / 32.5±12.7 | 100.0±0.0 / 5.0±6.1 / 0.0±0.0 / 5.0±6.1 | 100.0±0.0 / 5.0±6.1 / 0.0±0.0 / 5.0±6.1 | 100.0±0.0 / 32.5±12.7 / 0.0±0.0 / — |

#### RTE (tuning)

| Attack | Share | V1 | V2 | V3 | Majority |
| --- | ---: | --- | --- | --- | --- |
| careless | 5% | 31.5±4.5 / 75.6±16.3 / 8.9±0.5 / 73.3±15.1 | 28.6±10.4 / 28.9±15.1 / 3.7±0.0 / 28.9±15.1 | 57.3±6.5 / 33.3±18.6 / 1.2±0.4 / 31.1±14.7 | 47.9±5.0 / 77.8±9.9 / 4.6±0.5 / — |
| careless | 10% | 47.2±3.9 / 73.3±11.9 / 8.9±0.5 / 72.2±11.7 | 53.4±4.3 / 38.9±7.0 / 3.7±0.0 / 38.9±7.0 | 83.6±9.3 / 40.0±6.5 / 1.0±0.6 / 36.7±2.7 | 60.7±4.9 / 68.9±7.5 / 4.9±0.5 / — |
| careless | 20% | 67.8±2.6 / 78.0±6.0 / 9.3±1.0 / 76.6±6.3 | 71.3±2.6 / 39.0±5.1 / 3.9±0.5 / 39.0±5.1 | 91.1±5.8 / 41.5±5.3 / 1.1±0.8 / 37.6±6.1 | 79.8±2.8 / 75.1±4.7 / 4.8±0.7 / — |
| colluding | 5% | 0.0±0.0 / 0.0±0.0 / 12.2±0.7 / 0.0±0.0 | 60.0±0.0 / 100.0±0.0 / 3.7±0.0 / 100.0±0.0 | 65.5±32.7 / 80.0±40.0 / 1.2±0.0 / 80.0±40.0 | 0.0±0.0 / 0.0±0.0 / 4.5±0.3 / — |
| colluding | 10% | 0.0±0.0 / 0.0±0.0 / 12.2±0.7 / 0.0±0.0 | 75.0±0.0 / 100.0±0.0 / 3.7±0.0 / 100.0±0.0 | 72.0±36.0 / 80.0±40.0 / 1.2±0.0 / 80.0±40.0 | 0.0±0.0 / 0.0±0.0 / 5.2±0.7 / — |
| colluding | 20% | 0.0±0.0 / 0.0±0.0 / 12.2±0.7 / 0.0±0.0 | 87.2±0.0 / 100.0±0.0 / 3.7±0.0 / 100.0±0.0 | 76.3±38.1 / 80.0±40.0 / 1.2±0.0 / 80.0±40.0 | 0.0±0.0 / 0.0±0.0 / 5.2±0.7 / — |
| poisoning | 5% | 37.2±4.9 / 97.8±4.4 / 9.3±1.7 / 31.1±13.0 | 55.2±4.1 / 100.0±0.0 / 4.5±0.7 / 77.8±15.7 | 77.7±5.5 / 53.3±8.3 / 0.9±0.3 / 33.3±15.7 | 35.4±6.4 / 53.3±10.9 / 5.5±1.6 / — |
| poisoning | 10% | 53.9±3.9 / 98.9±2.2 / 9.4±1.5 / 34.4±10.8 | 70.0±3.8 / 97.8±2.7 / 4.6±0.8 / 68.9±9.0 | 85.5±4.0 / 52.2±5.7 / 1.0±0.3 / 28.9±6.5 | 39.7±7.9 / 44.4±6.1 / 7.9±2.9 / — |
| poisoning | 20% | 71.3±1.8 / 98.0±2.4 / 9.9±1.0 / 31.7±7.9 | 83.3±1.4 / 99.5±1.0 / 5.0±0.5 / 66.3±3.6 | 94.8±1.3 / 53.2±7.8 / 0.7±0.2 / 28.3±5.3 | 40.5±17.8 / 33.2±11.0 / 13.7±6.3 / — |
| copy_70 | 5% | 20.8±14.0 / 53.3±34.0 / 10.6±2.1 / 51.1±32.7 | 41.1±17.1 / 62.2±26.9 / 4.9±1.5 / 62.2±26.9 | 40.6±34.5 / 33.3±33.0 / 1.3±0.2 / 33.3±33.0 | 2.5±5.0 / 2.2±4.4 / 4.3±0.0 / — |
| copy_70 | 10% | 6.0±12.0 / 10.0±20.0 / 12.0±1.1 / 10.0±20.0 | 23.3±19.3 / 26.7±29.7 / 6.8±0.9 / 26.7±29.7 | 10.0±20.0 / 2.2±4.4 / 2.7±1.8 / 2.2±4.4 | 0.0±0.0 / 0.0±0.0 / 4.5±0.3 / — |
| copy_70 | 20% | 16.0±6.7 / 9.8±4.9 / 12.2±0.7 / 9.3±4.7 | 33.5±6.7 / 14.6±4.9 / 7.0±0.8 / 14.6±4.9 | 7.2±6.4 / 1.5±1.2 / 4.3±1.4 / 1.5±1.2 | 2.2±4.4 / 0.5±1.0 / 5.1±0.8 / — |
| copy_85 | 5% | 1.7±3.5 / 4.4±8.9 / 12.2±0.7 / 4.4±8.9 | 24.0±29.4 / 40.0±49.0 / 5.1±1.6 / 40.0±49.0 | 31.4±38.5 / 33.3±42.2 / 2.6±1.6 / 33.3±42.2 | 0.0±0.0 / 0.0±0.0 / 4.3±0.0 / — |
| copy_85 | 10% | 0.0±0.0 / 0.0±0.0 / 12.2±0.7 / 0.0±0.0 | 20.1±25.3 / 25.6±35.1 / 6.7±0.9 / 25.6±35.1 | 0.0±0.0 / 0.0±0.0 / 3.2±1.5 / 0.0±0.0 | 0.0±0.0 / 0.0±0.0 / 5.2±0.7 / — |
| copy_85 | 20% | 0.0±0.0 / 0.0±0.0 / 12.2±0.7 / 0.0±0.0 | 0.0±0.0 / 0.0±0.0 / 6.8±0.9 / 0.0±0.0 | 2.0±4.0 / 0.5±1.0 / 4.3±1.4 / 0.5±1.0 | 0.0±0.0 / 0.0±0.0 / 5.2±0.7 / — |
| partial_overlap | 5% | 0.0±0.0 / 0.0±0.0 / 11.3±1.9 / 0.0±0.0 | 0.0±0.0 / 0.0±0.0 / 6.1±1.9 / 0.0±0.0 | 0.0±0.0 / 0.0±0.0 / 2.2±1.2 / 0.0±0.0 | 0.0±0.0 / 0.0±0.0 / 4.4±0.2 / — |
| partial_overlap | 10% | 0.0±0.0 / 0.0±0.0 / 11.7±1.7 / 0.0±0.0 | 0.0±0.0 / 0.0±0.0 / 6.3±1.7 / 0.0±0.0 | 0.0±0.0 / 0.0±0.0 / 2.2±1.2 / 0.0±0.0 | 0.0±0.0 / 0.0±0.0 / 4.0±0.3 / — |
| partial_overlap | 20% | 0.0±0.0 / 0.0±0.0 / 11.3±2.1 / 0.0±0.0 | 0.0±0.0 / 0.0±0.0 / 6.3±1.4 / 0.0±0.0 | 0.0±0.0 / 0.0±0.0 / 2.4±0.9 / 0.0±0.0 | 0.0±0.0 / 0.0±0.0 / 4.1±0.2 / — |
| poison_50 | 5% | 18.0±3.8 / 37.8±8.9 / 9.4±0.6 / 24.4±8.3 | 17.1±3.6 / 17.8±5.4 / 4.6±0.8 / 2.2±4.4 | 28.3±16.3 / 11.1±7.0 / 1.5±0.6 / 2.2±4.4 | 15.8±10.1 / 15.6±11.3 / 4.1±0.2 / — |
| poison_50 | 10% | 26.6±8.4 / 33.3±13.1 / 9.6±0.9 / 20.0±5.7 | 21.7±6.7 / 14.4±6.7 / 5.4±0.7 / 4.4±4.2 | 34.1±17.9 / 13.3±9.0 / 2.1±0.7 / 1.1±2.2 | 21.3±6.9 / 11.1±5.0 / 4.3±0.4 / — |
| poison_50 | 20% | 48.7±6.0 / 37.1±7.0 / 9.6±1.0 / 23.4±8.0 | 43.3±5.5 / 17.1±2.7 / 5.6±0.8 / 6.8±2.8 | 45.9±11.2 / 9.8±4.1 / 2.6±0.5 / 0.0±0.0 | 30.1±14.0 / 9.3±4.2 / 7.1±5.3 / — |
| careless_60 | 5% | 27.8±2.0 / 62.2±5.4 / 8.9±1.1 / 53.3±10.9 | 23.1±10.1 / 22.2±12.2 / 3.9±0.5 / 22.2±12.2 | 56.0±12.0 / 26.7±8.9 / 1.1±0.2 / 24.4±10.9 | 39.0±4.5 / 48.9±8.9 / 4.1±0.2 / — |
| careless_60 | 10% | 38.3±4.8 / 53.3±8.3 / 9.4±0.9 / 46.7±12.0 | 30.7±6.8 / 17.8±8.2 / 4.1±0.6 / 17.8±8.2 | 60.8±11.4 / 22.2±12.2 / 1.3±0.2 / 18.9±8.3 | 52.4±6.5 / 45.6±8.2 / 4.5±0.6 / — |
| careless_60 | 20% | 57.4±4.8 / 51.7±7.9 / 9.5±1.1 / 44.9±4.3 | 48.0±7.0 / 16.6±5.4 / 4.4±0.9 / 16.6±5.4 | 74.2±12.2 / 19.0±7.9 / 1.5±0.6 / 17.1±6.9 | 71.4±2.6 / 42.9±7.0 / 4.3±0.5 / — |

#### TEMP (tuning)

| Attack | Share | V1 | V2 | V3 | Majority |
| --- | ---: | --- | --- | --- | --- |
| careless | 5% | 18.9±5.2 / 55.0±18.7 / 12.1±0.5 / 50.0±15.8 | 20.7±5.1 / 35.0±12.2 / 6.8±0.5 / 30.0±10.0 | 100.0±0.0 / 30.0±10.0 / 0.0±0.0 / 30.0±10.0 | 30.8±8.9 / 55.0±18.7 / 6.3±0.5 / — |
| careless | 10% | 30.0±4.3 / 50.0±11.2 / 12.1±0.5 / 47.5±9.4 | 27.3±6.7 / 25.0±7.9 / 6.8±0.5 / 22.5±9.4 | 100.0±0.0 / 25.0±7.9 / 0.0±0.0 / 20.0±12.7 | 45.0±4.7 / 50.0±11.2 / 6.3±0.5 / — |
| careless | 20% | 51.8±3.0 / 52.6±7.4 / 12.1±0.5 / 46.3±2.1 | 40.1±6.4 / 18.9±5.4 / 6.8±0.5 / 13.7±4.2 | 100.0±0.0 / 24.2±7.9 / 0.0±0.0 / 11.6±5.2 | 67.8±4.0 / 51.6±7.7 / 6.1±0.6 / — |
| colluding | 5% | 30.8±0.0 / 100.0±0.0 / 11.8±0.0 / 100.0±0.0 | 44.4±0.0 / 100.0±0.0 / 6.6±0.0 / 100.0±0.0 | 100.0±0.0 / 80.0±40.0 / 0.0±0.0 / 80.0±40.0 | 0.0±0.0 / 0.0±0.0 / 6.3±0.5 / — |
| colluding | 10% | 6.4±12.8 / 20.0±40.0 / 21.6±2.7 / 20.0±40.0 | 61.5±0.0 / 100.0±0.0 / 6.6±0.0 / 100.0±0.0 | 100.0±0.0 / 80.0±40.0 / 0.0±0.0 / 80.0±40.0 | 0.0±0.0 / 0.0±0.0 / 6.1±0.6 / — |
| colluding | 20% | 0.0±0.0 / 0.0±0.0 / 22.1±3.0 / 0.0±0.0 | 79.2±0.0 / 100.0±0.0 / 6.6±0.0 / 100.0±0.0 | 100.0±0.0 / 80.0±40.0 / 0.0±0.0 / 80.0±40.0 | 0.0±0.0 / 0.0±0.0 / 6.3±1.0 / — |
| poisoning | 5% | 21.8±7.1 / 65.0±25.5 / 11.8±0.0 / 25.0±27.4 | 25.6±8.0 / 45.0±18.7 / 6.6±0.0 / 35.0±25.5 | 100.0±0.0 / 25.0±15.8 / 0.0±0.0 / 15.0±20.0 | 23.9±8.1 / 40.0±20.0 / 6.3±0.5 / — |
| poisoning | 10% | 40.3±5.5 / 77.5±16.6 / 11.8±0.0 / 37.5±7.9 | 43.1±2.8 / 47.5±5.0 / 6.6±0.0 / 42.5±6.1 | 100.0±0.0 / 27.5±18.4 / 0.0±0.0 / 22.5±20.0 | 40.3±3.4 / 42.5±6.1 / 6.6±0.0 / — |
| poisoning | 20% | 62.3±1.6 / 85.3±7.7 / 12.9±1.3 / 37.9±6.1 | 65.9±3.0 / 51.6±7.0 / 6.6±0.0 / 38.9±9.2 | 94.3±11.4 / 32.6±10.2 / 0.5±1.1 / 23.2±10.8 | 48.1±4.1 / 31.6±6.7 / 8.4±1.1 / — |
| copy_70 | 5% | 15.9±13.8 / 50.0±44.7 / 11.8±0.0 / 40.0±37.4 | 20.3±17.6 / 40.0±37.4 / 6.6±0.0 / 40.0±37.4 | 100.0±0.0 / 55.0±45.8 / 0.0±0.0 / 55.0±45.8 | 0.0±0.0 / 0.0±0.0 / 6.6±0.0 / — |
| copy_70 | 10% | 27.5±16.3 / 50.0±32.6 / 11.8±0.0 / 42.5±26.9 | 36.6±20.4 / 45.0±28.1 / 6.6±0.0 / 45.0±28.1 | 100.0±0.0 / 67.5±41.5 / 0.0±0.0 / 67.5±41.5 | 0.0±0.0 / 0.0±0.0 / 6.1±0.6 / — |
| copy_70 | 20% | 6.7±6.3 / 7.4±7.9 / 21.8±4.0 / 7.4±7.9 | 21.4±22.6 / 17.9±16.2 / 15.8±5.8 / 17.9±16.2 | 8.3±11.8 / 1.1±2.1 / 3.9±4.3 / 1.1±2.1 | 0.0±0.0 / 0.0±0.0 / 6.1±0.6 / — |
| copy_85 | 5% | 25.7±6.2 / 80.0±24.5 / 11.8±0.0 / 80.0±24.5 | 38.1±7.8 / 80.0±24.5 / 6.6±0.0 / 80.0±24.5 | 100.0±0.0 / 80.0±40.0 / 0.0±0.0 / 80.0±40.0 | 0.0±0.0 / 0.0±0.0 / 6.6±0.0 / — |
| copy_85 | 10% | 28.4±11.1 / 65.0±33.0 / 16.1±3.6 / 65.0±33.0 | 59.5±2.8 / 92.5±10.0 / 6.6±0.0 / 92.5±10.0 | 100.0±0.0 / 80.0±40.0 / 0.0±0.0 / 80.0±40.0 | 0.0±0.0 / 0.0±0.0 / 6.1±0.6 / — |
| copy_85 | 20% | 1.0±2.0 / 1.1±2.1 / 22.1±3.0 / 1.1±2.1 | 18.1±25.2 / 13.7±19.9 / 15.5±5.5 / 13.7±19.9 | 0.0±0.0 / 0.0±0.0 / 4.2±4.8 / 0.0±0.0 | 0.0±0.0 / 0.0±0.0 / 6.3±1.0 / — |
| partial_overlap | 5% | 24.6±12.3 / 80.0±40.0 / 11.8±0.0 / 80.0±40.0 | 35.6±17.8 / 80.0±40.0 / 6.6±0.0 / 80.0±40.0 | 100.0±0.0 / 40.0±49.0 / 0.0±0.0 / 40.0±49.0 | 0.0±0.0 / 0.0±0.0 / 6.3±0.5 / — |
| partial_overlap | 10% | 9.4±18.8 / 20.0±40.0 / 14.5±3.3 / 20.0±40.0 | 12.3±24.6 / 20.0±40.0 / 10.3±3.9 / 20.0±40.0 | 0.0±0.0 / 0.0±0.0 / 1.6±2.6 / 0.0±0.0 | 0.0±0.0 / 0.0±0.0 / 6.1±0.6 / — |
| partial_overlap | 20% | 0.0±0.0 / 0.0±0.0 / 16.3±4.8 / 0.0±0.0 | 0.0±0.0 / 0.0±0.0 / 11.3±4.0 / 0.0±0.0 | 0.0±0.0 / 0.0±0.0 / 2.4±2.9 / 0.0±0.0 | 0.0±0.0 / 0.0±0.0 / 5.8±0.6 / — |
| poison_50 | 5% | 16.3±5.7 / 45.0±18.7 / 11.8±0.0 / 35.0±12.2 | 6.7±8.2 / 10.0±12.2 / 6.6±0.0 / 0.0±0.0 | 75.0±25.0 / 10.0±12.2 / 0.3±0.5 / 0.0±0.0 | 8.0±9.8 / 10.0±12.2 / 6.1±0.6 / — |
| poison_50 | 10% | 26.9±5.9 / 42.5±12.7 / 11.8±0.0 / 22.5±9.4 | 14.8±12.8 / 12.5±11.2 / 6.6±0.0 / 0.0±0.0 | 50.0±44.7 / 12.5±11.2 / 0.8±0.6 / 0.0±0.0 | 15.9±15.8 / 12.5±13.7 / 6.1±0.6 / — |
| poison_50 | 20% | 44.7±4.9 / 38.9±7.1 / 11.8±0.0 / 25.3±7.7 | 30.2±12.4 / 12.6±7.1 / 6.6±0.0 / 2.1±4.2 | 65.0±20.0 / 10.5±3.3 / 1.6±1.0 / 1.1±2.1 | 29.7±11.2 / 11.6±6.1 / 6.3±0.5 / — |
| careless_60 | 5% | 9.3±8.1 / 25.0±22.4 / 11.8±0.0 / 20.0±18.7 | 3.3±6.7 / 5.0±10.0 / 6.6±0.0 / 0.0±0.0 | 100.0±0.0 / 5.0±10.0 / 0.0±0.0 / 0.0±0.0 | 14.0±12.7 / 20.0±18.7 / 6.1±0.6 / — |
| careless_60 | 10% | 10.6±9.9 / 15.0±14.6 / 11.8±0.0 / 12.5±11.2 | 3.3±6.7 / 2.5±5.0 / 6.6±0.0 / 0.0±0.0 | 100.0±0.0 / 2.5±5.0 / 0.0±0.0 / 0.0±0.0 | 15.4±13.0 / 12.5±11.2 / 6.3±0.5 / — |
| careless_60 | 20% | 37.2±4.4 / 28.4±5.4 / 11.8±0.0 / 15.8±3.3 | 18.3±16.8 / 7.4±7.1 / 6.6±0.0 / 1.1±2.1 | 75.0±43.3 / 4.2±3.9 / 0.3±0.5 / 1.1±2.1 | 33.2±16.7 / 12.6±6.3 / 5.8±0.6 / — |
