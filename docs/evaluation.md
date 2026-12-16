# Crowd annotation evaluation

The evaluation uses disjoint development and test workers. The [split manifests](../evals/test/) were committed in `9f20f37` before detector calibration. Each manifest contains worker identifiers that select the labels from a checksum-verified source. Gold and raw annotations stay in the local data directory.

## Sources

| Dataset | Sample and reference | License |
|---|---|---|
| [CIFAR-10H](https://github.com/jcpeterson/cifar-10h/tree/389f22d9d300ec71a4c44735d46f550c94b957ab) | Peterson, Battleday, Griffiths and Russakovsky. Human category choices and original CIFAR class. Exclude attention checks. Select 1200 random image IDs before sampling workers. | [CC BY-NC-SA 4.0](https://github.com/jcpeterson/cifar-10h/blob/389f22d9d300ec71a4c44735d46f550c94b957ab/LICENSE.txt). Research evaluation only. |
| [NetEaseCrowd](https://github.com/fuxiAIlab/NetEaseCrowd-Dataset/tree/2c3d461d8cfac70623da86110282876f6555121c) | Official first CSV shard. Task set 7375 has the largest worker pool in that shard. Use its answer and truth columns. Keep the first submitted row per worker and item. | [CC BY-SA 4.0](https://github.com/fuxiAIlab/NetEaseCrowd-Dataset/blob/2c3d461d8cfac70623da86110282876f6555121c/LICENSE). |
| [Snow WSD](https://github.com/pmaglione/crowd-datasets/tree/3efbceb525a13685355fd3d306b7ce1453302eb9/WSD) | Previously evaluated dataset, included for historical comparison after freezing configuration. | See the [original validation and provenance](REAL_VALIDATION.md). |

A fixed NumPy seed of 20261216 samples 120 workers from each new release and divides them equally. The same items can occur in both splits. Results measure transfer to different workers within each panel. RTE and TEMP were previously used. LabelMe-AMT was not needed for the two-dataset protocol.

## Protocol

Each method receives the same annotation rows. Clean panels contain only original workers. The attack experiment adds workers at a 0.20 share, rounded by the existing generator. Worker assignments come from real workers. The careless condition samples the gold class with probability 0.60. Partial copiers share half a real assignment and copy the same leader’s votes there. Elsewhere they label independently with probability 0.85 of a correct vote. For poisoning, a worker inherits a donor’s votes and flips half the first class into the second, in expectation. [Seeded generator](../scripts/attacks_v3.py)

Development uses seeds 0 and 1. Test uses seeds 0 through 4. Calibration selects the best average recall under a maximum mean scenario FPR of 0.02, with clean panels included in the constraint. V3 calibrates its detector settings and then its risk cutoff. CROWDLAB independently selects its cutoff on the same development panels. Evaluation never uses gold as a model feature.

CROWDLAB uses the official Cleanlab 2.9.0 implementation. Five item folds estimate worker reliability from agreement with other workers on the training items. Smoothed reliability-weighted votes on each validation item supply its class probabilities. These probabilities and CROWDLAB share annotation evidence. An independent image or text classifier could change its results. CROWDLAB estimates annotator quality and does not assign attack types.

Original workers count as negatives for injected-attack FPR. Their actual intentions are unknown. Precision is zero for an attacked panel with no alerts. Clean recall, clean AUROC and exact type for CROWDLAB are undefined. AUROC uses native binary flags for V1 and old V3, and continuous risk scores for new V3 and CROWDLAB. Binary-score AUROC averages sensitivity and specificity and discards differences between tied workers.

The macro estimate gives equal weight to each dataset and attack. Percentile intervals resample whole seed runs with replacement, paired across methods. Clean FPR intervals instead resample workers conditional on their observed decisions. Five test seeds yield coarse intervals and do not capture uncertainty from selecting other tasks or other real datasets. Assignment overlap in the injection generator can make copying easier to identify. The CIFAR worker and item subsample also limits the independent votes available for rare classes.

## Reproduction

From the repository root, use the pinned worker manifests and frozen development calibration.

```sh
python -m pip install -e ".[dev]"
python -m scripts.crowd_datasets
python -m scripts.evaluate_crowd test
python -m scripts.summarize_crowd
```

The test harness resumes completed panels from its local checkpoint. For development calibration, run `python -m scripts.evaluate_crowd dev` and then `python -m scripts.calibrate_worker_risk` before any test evaluation.
