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

The test harness resumes completed panels from its local checkpoint. The published run used the equivalent per-dataset option on three independent processes. Settings and development scores were frozen in commit `f2591dd`. For development calibration, run `python -m scripts.evaluate_crowd dev` and then `python -m scripts.calibrate_worker_risk` before any test evaluation.

## Final comparison

Values are fractions. Brackets show bootstrap 95% intervals. The clean panels are shown separately. [Panel measurements](../benchmarks/results/test-crowd.json) · [Summary](../benchmarks/results/crowd-summary.json)

### Attacked panels across datasets

| Method | Recall | FPR | Precision | AUROC | Exact type |
|---|---:|---:|---:|---:|---:|
| V1 | 0.29037037037037033 [0.2345925925925926, 0.3287037037037037] | 0.05553376906318084 [0.030740740740740742, 0.08032679738562092] | 0.5172330755664089 [0.4633570750237417, 0.5643085382301068] | 0.6174183006535947 [0.579161220043573, 0.6452777777777777] | 0.2598148148148148 [0.20570833333333335, 0.292037037037037] |
| V3 old | 0.07944444444444444 [0.06777777777777777, 0.08851851851851852] | 0.03559912854030502 [0.022047930283224403, 0.05191721132897602] | 0.34207163207163205 [0.27213675213675215, 0.43964183964183967] | 0.5219226579520696 [0.5135403050108932, 0.5304357298474944] | 0.02185185185185185 [0.013148148148148148, 0.029444444444444447] |
| V3 new | 0.08388888888888887 [0.054629629629629625, 0.1174074074074074] | 0.006579520697167755 [0.004814814814814815, 0.007973856209150327] | 0.26488977072310405 [0.21456790123456787, 0.31778273809523805] | 0.8337156862745096 [0.7820562817719681, 0.8792866739288308] | 0.07796296296296297 [0.0487037037037037, 0.1085185185185185] |
| CROWDLAB | 0.0044444444444444444 [0.0, 0.01037037037037037] | 0.0 [0.0, 0.0] | 0.06666666666666667 [0.0, 0.15555555555555553] | 0.6954992737835874 [0.6847102396514162, 0.7068496732026144] | — |

V1 had the highest recall. New V3 gained recall over old V3 on NetEase partial copying but flagged none of the CIFAR-10H attacks. On Snow WSD, CROWDLAB had the highest AUROC and issued no alerts at its frozen cutoff. The small macro recall gain does not support a default change. The old Snow headline covered a different attack mix and worker shares.

### CIFAR-10H

**Clean workers**

| Method | Recall | FPR | Precision | AUROC | Exact type |
|---|---:|---:|---:|---:|---:|
| V1 | — | 0.08333333333333333 [0.016666666666666666, 0.15] | 0.0 [0.0, 0.0] | — | — |
| V3 old | — | 0.05 [0.0, 0.11666666666666667] | 0.0 [0.0, 0.0] | — | — |
| V3 new | — | 0.0 [0.0, 0.0] | — | — | — |
| CROWDLAB | — | 0.0 [0.0, 0.0] | — | — | — |

**Attacked macro**

| Method | Recall | FPR | Precision | AUROC | Exact type |
|---|---:|---:|---:|---:|---:|
| V1 | 0.13333333333333336 [0.10222222222222221, 0.16444444444444445] | 0.052222222222222225 [0.038888888888888896, 0.06444444444444444] | 0.24767195767195765 [0.1994708994708995, 0.2958730158730159] | 0.5405555555555555 [0.5277777777777778, 0.5538888888888888] | 0.11111111111111112 [0.09333333333333335, 0.1288888888888889] |
| V3 old | 0.05333333333333333 [0.017777777777777778, 0.08444444444444445] | 0.04111111111111111 [0.025555555555555554, 0.056666666666666664] | 0.18793650793650793 [0.06, 0.3238095238095238] | 0.5061111111111111 [0.49388888888888893, 0.5183333333333333] | 0.03111111111111111 [0.0044444444444444444, 0.057777777777777775] |
| V3 new | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.8548518518518519 [0.8257407407407408, 0.8839629629629631] | 0.0 [0.0, 0.0] |
| CROWDLAB | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.5774814814814815 [0.5683703703703704, 0.5865925925925926] | — |

**Careless workers**

| Method | Recall | FPR | Precision | AUROC | Exact type |
|---|---:|---:|---:|---:|---:|
| V1 | 0.3333333333333333 [0.27999999999999997, 0.3866666666666666] | 0.06 [0.05333333333333333, 0.06666666666666667] | 0.5796825396825398 [0.5650793650793651, 0.5942857142857143] | 0.6366666666666666 [0.6133333333333334, 0.6599999999999999] | 0.3333333333333333 [0.27999999999999997, 0.3866666666666666] |
| V3 old | 0.09333333333333334 [0.013333333333333332, 0.17333333333333334] | 0.030000000000000006 [0.01, 0.05] | 0.4 [0.1, 0.7] | 0.5316666666666666 [0.4966666666666667, 0.5666666666666667] | 0.09333333333333334 [0.013333333333333332, 0.17333333333333334] |
| V3 new | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.9145555555555556 [0.8895361111111111, 0.9395555555555555] | 0.0 [0.0, 0.0] |
| CROWDLAB | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.9924444444444445 [0.9824444444444446, 0.9986666666666666] | — |

**Partial copying**

| Method | Recall | FPR | Precision | AUROC | Exact type |
|---|---:|---:|---:|---:|---:|
| V1 | 0.0 [0.0, 0.0] | 0.043333333333333335 [0.01666666666666667, 0.07333333333333333] | 0.0 [0.0, 0.0] | 0.47833333333333333 [0.46333333333333326, 0.4916666666666667] | 0.0 [0.0, 0.0] |
| V3 old | 0.0 [0.0, 0.0] | 0.04 [0.01, 0.06999999999999999] | 0.0 [0.0, 0.0] | 0.48 [0.465, 0.495] | 0.0 [0.0, 0.0] |
| V3 new | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.9400000000000001 [0.8766666666666667, 0.9940000000000001] | 0.0 [0.0, 0.0] |
| CROWDLAB | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.23066666666666663 [0.1953333333333333, 0.26599999999999996] | — |

**Class-targeted poisoning**

| Method | Recall | FPR | Precision | AUROC | Exact type |
|---|---:|---:|---:|---:|---:|
| V1 | 0.06666666666666667 [0.013333333333333332, 0.12] | 0.05333333333333333 [0.023333333333333334, 0.08333333333333333] | 0.16333333333333333 [0.03333333333333333, 0.29333333333333333] | 0.5066666666666666 [0.49000000000000005, 0.5266666666666666] | 0.0 [0.0, 0.0] |
| V3 old | 0.06666666666666668 [0.013333333333333332, 0.12] | 0.05333333333333333 [0.026666666666666665, 0.07333333333333333] | 0.1638095238095238 [0.04, 0.28761904761904755] | 0.5066666666666666 [0.48999999999999994, 0.5249999999999999] | 0.0 [0.0, 0.0] |
| V3 new | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.71 [0.6914444444444444, 0.7300083333333333] | 0.0 [0.0, 0.0] |
| CROWDLAB | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.5093333333333333 [0.49288888888888893, 0.5265555555555556] | — |

### NetEaseCrowd

**Clean workers**

| Method | Recall | FPR | Precision | AUROC | Exact type |
|---|---:|---:|---:|---:|---:|
| V1 | — | 0.016666666666666666 [0.0, 0.05] | 0.0 [0.0, 0.0] | — | — |
| V3 old | — | 0.0 [0.0, 0.0] | — | — | — |
| V3 new | — | 0.016666666666666666 [0.0, 0.05] | 0.0 [0.0, 0.0] | — | — |
| CROWDLAB | — | 0.0 [0.0, 0.0] | — | — | — |

**Attacked macro**

| Method | Recall | FPR | Precision | AUROC | Exact type |
|---|---:|---:|---:|---:|---:|
| V1 | 0.20444444444444443 [0.16444444444444445, 0.2711111111111111] | 0.055555555555555546 [0.03666666666666667, 0.07333333333333333] | 0.41236060236060235 [0.3491345256051138, 0.482089827383945] | 0.5744444444444444 [0.5511111111111111, 0.6088888888888889] | 0.15999999999999998 [0.13777777777777775, 0.19111111111111112] |
| V3 old | 0.09333333333333334 [0.07555555555555556, 0.11555555555555555] | 0.05 [0.024444444444444442, 0.08222222222222222] | 0.38827838827838834 [0.2435897435897436, 0.48571428571428577] | 0.5216666666666666 [0.5033333333333333, 0.5383333333333333] | 0.017777777777777778 [0.008888888888888889, 0.022222222222222223] |
| V3 new | 0.16 [0.06222222222222222, 0.30666666666666664] | 0.017777777777777778 [0.014444444444444444, 0.021111111111111115] | 0.4746693121693122 [0.32222222222222224, 0.6684523809523808] | 0.7661481481481481 [0.6742962962962962, 0.8478518518518519] | 0.14222222222222222 [0.05333333333333333, 0.2755555555555555] |
| CROWDLAB | 0.013333333333333332 [0.0, 0.03111111111111111] | 0.0 [0.0, 0.0] | 0.2 [0.0, 0.4666666666666666] | 0.5112222222222222 [0.47851851851851845, 0.5508888888888889] | — |

**Careless workers**

| Method | Recall | FPR | Precision | AUROC | Exact type |
|---|---:|---:|---:|---:|---:|
| V1 | 0.21333333333333332 [0.17333333333333334, 0.2533333333333333] | 0.016666666666666666 [0.006666666666666666, 0.026666666666666665] | 0.7633333333333334 [0.6566666666666666, 0.8933333333333333] | 0.5983333333333333 [0.575, 0.6216666666666667] | 0.21333333333333332 [0.17333333333333334, 0.2533333333333333] |
| V3 old | 0.05333333333333333 [0.026666666666666665, 0.06666666666666667] | 0.0 [0.0, 0.0] | 0.8 [0.4, 1.0] | 0.5266666666666666 [0.5133333333333333, 0.5333333333333333] | 0.05333333333333333 [0.026666666666666665, 0.06666666666666667] |
| V3 new | 0.06666666666666668 [0.026666666666666665, 0.10666666666666666] | 0.013333333333333332 [0.006666666666666666, 0.016666666666666666] | 0.5333333333333333 [0.2333333333333333, 0.8] | 0.8476666666666667 [0.8119722222222222, 0.8857833333333317] | 0.06666666666666668 [0.026666666666666665, 0.10666666666666666] |
| CROWDLAB | 0.013333333333333332 [0.0, 0.04] | 0.0 [0.0, 0.0] | 0.2 [0.0, 0.6] | 0.8544444444444446 [0.8284444444444444, 0.8865638888888887] | — |

**Partial copying**

| Method | Recall | FPR | Precision | AUROC | Exact type |
|---|---:|---:|---:|---:|---:|
| V1 | 0.0 [0.0, 0.0] | 0.04 [0.02333333333333333, 0.056666666666666664] | 0.0 [0.0, 0.0] | 0.48 [0.4716666666666667, 0.4883333333333333] | 0.0 [0.0, 0.0] |
| V3 old | 0.0 [0.0, 0.0] | 0.04333333333333333 [0.003333333333333333, 0.10666666666666666] | 0.0 [0.0, 0.0] | 0.47833333333333333 [0.44666666666666666, 0.49833333333333335] | 0.0 [0.0, 0.0] |
| V3 new | 0.2 [0.0, 0.6] | 0.016666666666666666 [0.016666666666666666, 0.016666666666666666] | 0.1875 [0.0, 0.5625] | 0.7276666666666667 [0.41188888888888886, 0.9782222222222222] | 0.2 [0.0, 0.6] |
| CROWDLAB | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.17377777777777775 [0.1448888888888889, 0.20533333333333328] | — |

**Class-targeted poisoning**

| Method | Recall | FPR | Precision | AUROC | Exact type |
|---|---:|---:|---:|---:|---:|
| V1 | 0.4 [0.26666666666666666, 0.5733333333333334] | 0.10999999999999999 [0.07333333333333333, 0.15] | 0.47374847374847373 [0.3807369101486749, 0.5738562091503269] | 0.6449999999999999 [0.5866666666666667, 0.7316666666666667] | 0.2666666666666667 [0.21333333333333332, 0.33333333333333337] |
| V3 old | 0.22666666666666666 [0.17333333333333334, 0.27999999999999997] | 0.10666666666666666 [0.06999999999999999, 0.14666666666666667] | 0.3648351648351648 [0.2681318681318682, 0.4615384615384615] | 0.5599999999999999 [0.5283333333333333, 0.595] | 0.0 [0.0, 0.0] |
| V3 new | 0.21333333333333332 [0.10666666666666666, 0.3466666666666667] | 0.023333333333333334 [0.01, 0.03666666666666667] | 0.7031746031746031 [0.5619047619047619, 0.8666666666666666] | 0.723111111111111 [0.6531111111111111, 0.814111111111111] | 0.16 [0.07999999999999999, 0.28] |
| CROWDLAB | 0.026666666666666665 [0.0, 0.05333333333333333] | 0.0 [0.0, 0.0] | 0.4 [0.0, 0.8] | 0.5054444444444445 [0.4344444444444445, 0.5764444444444445] | — |

### Snow WSD

**Clean workers**

| Method | Recall | FPR | Precision | AUROC | Exact type |
|---|---:|---:|---:|---:|---:|
| V1 | — | 0.0 [0.0, 0.0] | — | — | — |
| V3 old | — | 0.0 [0.0, 0.0] | — | — | — |
| V3 new | — | 0.0 [0.0, 0.0] | — | — | — |
| CROWDLAB | — | 0.0 [0.0, 0.0] | — | — | — |

**Attacked macro**

| Method | Recall | FPR | Precision | AUROC | Exact type |
|---|---:|---:|---:|---:|---:|
| V1 | 0.5333333333333333 [0.36666666666666664, 0.625] | 0.058823529411764705 [0.0, 0.13725490196078433] | 0.8916666666666666 [0.7583333333333333, 1.0] | 0.7372549019607842 [0.6188725490196079, 0.8083333333333332] | 0.5083333333333334 [0.33333333333333337, 0.6083333333333334] |
| V3 old | 0.09166666666666665 [0.08333333333333333, 0.10833333333333332] | 0.01568627450980392 [0.00196078431372549, 0.03333333333333333] | 0.4499999999999999 [0.29999999999999993, 0.6] | 0.5379901960784312 [0.526936274509804, 0.5492647058823529] | 0.016666666666666666 [0.0, 0.03333333333333333] |
| V3 new | 0.09166666666666666 [0.03333333333333333, 0.14166666666666666] | 0.00196078431372549 [0.0, 0.0058823529411764705] | 0.32 [0.13333333333333333, 0.5199999999999999] | 0.8801470588235294 [0.7861519607843136, 0.95625] | 0.09166666666666666 [0.03333333333333333, 0.14166666666666666] |
| CROWDLAB | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.9977941176470587 [0.9950980392156863, 0.9995098039215685] | — |

**Careless workers**

| Method | Recall | FPR | Precision | AUROC | Exact type |
|---|---:|---:|---:|---:|---:|
| V1 | 0.325 [0.225, 0.425] | 0.0 [0.0, 0.0] | 1.0 [1.0, 1.0] | 0.6625 [0.6125, 0.7125] | 0.325 [0.225, 0.425] |
| V3 old | 0.05 [0.0, 0.1] | 0.0 [0.0, 0.0] | 0.4 [0.0, 0.8] | 0.525 [0.5, 0.55] | 0.05 [0.0, 0.1] |
| V3 new | 0.025 [0.0, 0.075] | 0.0 [0.0, 0.0] | 0.2 [0.0, 0.6] | 0.9948529411764706 [0.9889705882352942, 1.0] | 0.025 [0.0, 0.075] |
| CROWDLAB | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 1.0 [1.0, 1.0] | — |

**Partial copying**

| Method | Recall | FPR | Precision | AUROC | Exact type |
|---|---:|---:|---:|---:|---:|
| V1 | 0.625 [0.3, 0.9] | 0.1764705882352941 [0.0, 0.4117647058823529] | 0.675 [0.275, 1.0] | 0.7242647058823529 [0.4566176470588236, 0.9330882352941176] | 0.625 [0.3, 0.9] |
| V3 old | 0.0 [0.0, 0.0] | 0.041176470588235294 [0.0, 0.1] | 0.0 [0.0, 0.0] | 0.4794117647058823 [0.45, 0.5] | 0.0 [0.0, 0.0] |
| V3 new | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.7477941176470588 [0.463235294117647, 0.9963235294117647] | 0.0 [0.0, 0.0] |
| CROWDLAB | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.9992647058823529 [0.9977941176470588, 1.0] | — |

**Class-targeted poisoning**

| Method | Recall | FPR | Precision | AUROC | Exact type |
|---|---:|---:|---:|---:|---:|
| V1 | 0.65 [0.55, 0.75] | 0.0 [0.0, 0.0] | 1.0 [1.0, 1.0] | 0.825 [0.775, 0.875] | 0.575 [0.425, 0.725] |
| V3 old | 0.225 [0.15, 0.3] | 0.0058823529411764705 [0.0, 0.01764705882352941] | 0.95 [0.85, 1.0] | 0.6095588235294118 [0.575, 0.6441176470588236] | 0.0 [0.0, 0.0] |
| V3 new | 0.25 [0.1, 0.4] | 0.0058823529411764705 [0.0, 0.01764705882352941] | 0.76 [0.36, 1.0] | 0.8977941176470589 [0.870220588235294, 0.9426470588235294] | 0.25 [0.1, 0.4] |
| CROWDLAB | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.9941176470588233 [0.9860294117647058, 0.9992647058823529] | — |

## Worker operating points and the HateXplain holdout

On the six attacked CIFAR-10H development panels, original workers labeled a median of 25 items and shared 18 with peers. Injected workers labeled a median of 23 and shared 23. No worker on these panels had fewer than four shared items.
Median risk was 0.0032769001542393853 for original workers and 0.27199077896398244 for injected workers. The highest injected score was 5.607421986653362, below the previously frozen cutoff of 9.264164496386345. Score overlap and the cutoff explain the misses here. [Per-worker counts](../benchmarks/results/cifar-dev-overlap.json)

| Dev FPR budget | Achieved macro FPR | Macro recall | Cutoff |
|---:|---:|---:|---:|
| 1% | 0.008333333333333333 | 0.027777777777777787 | 9.264164496386345 |
| 2% | 0.019444444444444445 | 0.038888888888888896 | 7.326506142863156 |
| 5% | 0.04583333333333334 | 0.07777777777777779 | 4.407088428745033 |

The 2% point is the default for V3 next. Calibration used the previous CIFAR and NetEase development scores, equal dataset/attack/seed weights, and all original workers as negatives. The four-shared-item rule prevents interpreting lack of evidence as a clean result. Workers with insufficient evidence stay in the metric denominators.

HateXplain worker assignments were frozen at `7769068` before calibration. Seed 20261216 selects up to 1200 items with a strict majority from the original three votes and at least one test-worker label. This majority supplies the attack generator’s reference and includes crowd votes. It is not independent expert gold. The prior five-seed protocol adds workers at 20% share for each of three attacks. The loader verifies the pinned SHA-256 and reads annotation metadata. [Mathew et al. source](https://github.com/hate-alert/HateXplain/tree/01d742279dac941981f53806154481c0e15ee686) · [Authors’ dataset card, CC BY 4.0](https://huggingface.co/datasets/Hate-speech-CNERG/hatexplain)

| HateXplain attacked macro | Recall [95% CI] | FPR [95% CI] | Precision [95% CI] | AUROC [95% CI] |
|---|---|---|---|---|
| v1 | 0.03768115942028986 [0.017391304347826087, 0.057971014492753624] | 0.10989010989010987 [0.10329670329670329, 0.11648351648351647] | 0.07688626188626188 [0.04132349132349132, 0.11244903244903245] | 0.46389552476509 [0.45155279503105594, 0.47623825449912405] |
| v3_new | 0.005797101449275362 [0.0, 0.011594202898550725] | 0.0014652014652014654 [0.0, 0.002930402930402931] | 0.06666666666666667 [0.0, 0.13333333333333333] | 0.5451982799808887 [0.4752667622232839, 0.6161968466316292] |
| v3_next | 0.005797101449275362 [0.0, 0.011594202898550725] | 0.010256410256410258 [0.006593406593406593, 0.01391941391941392] | 0.04444444444444444 [0.0, 0.08888888888888888] | 0.5451982799808887 [0.4752667622232839, 0.6161968466316292] |
| crowdlab | 0.017391304347826087 [0.005797101449275362, 0.03188405797101449] | 0.03076923076923077 [0.02783882783882784, 0.033699633699633705] | 0.1888888888888889 [0.05, 0.35] | 0.3973949540453484 [0.3778470055420541, 0.4169429025486428] |

Intervals resample seed-level estimates over 10000 paired replicates. V3 next matched the previous recall while producing more false positives. V1 had the highest recall. CROWDLAB exceeded both V3 methods on recall. Its AUROC excludes undefined worker scores and its decision metrics count them as unflagged. The first invocation stopped on undefined scores. The completed comparison used the frozen configuration after the metrics handler was corrected. [Clean and per-attack measurements](../benchmarks/results/hatexplain.json)
