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
