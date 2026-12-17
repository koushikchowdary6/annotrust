# Worker detection benchmark

This benchmark measures flags on injected annotators in real crowdsourced annotation panels. Original workers count as negatives. Their intent is unknown. Clean panels contain only original workers. Recall and AUROC are undefined on clean panels.

## Dataset-specific gold calibration

Run `annotrust calibrate annotations.csv gold.csv --target-fpr 2`. Annotations have columns `annotator_id,item_id,label`. The gold CSV has `item_id,label`. The command writes JSON with the threshold, reference-worker count, gold accuracy, number of gold answers, risk, alert and low-confidence status for each worker. The existing `scan` command retains its default.

The default draws 5% of the panel’s unique items, rounded up, with a minimum of 20 when enough known items exist. A smaller supplied set uses every available item. The 2%, 5% and 10% selections are nested under seed 20261217. For a worker with at least three gold answers, add the negative base-10 log binomial upper-tail probability of their error count to their previous V3 risk, using an error probability of 0.2. With fewer answers, retain the V3 risk alone and mark the worker low-confidence.

Workers with at least 80% sampled gold accuracy and at least three answers form the reference group. Choose the threshold that allows at most the requested fraction of this group to exceed it. When the group is empty, use the frozen development risk cutoff for the requested operating point. A high-accuracy worker can still copy or poison a class. The reference is a proxy and empirical FPR on original workers can exceed the target. With fewer than 20 reference workers the three budgets can all select the same maximum.

## Sources and protocol

Welinder, Branson, Belongie and Perona published binary judgments and ground truth for 108 Bluebirds images. The pinned CUBAM repository supplies its BSD-3-Clause-Clear license. The benchmark downloads only the two annotation tables and verifies their SHA-256 digests. [Data](https://github.com/welinder/cubam/tree/fe5ba700f1adbb489c69af311558d64370d73d36/demo/bluebirds) · [License](https://github.com/welinder/cubam/blob/fe5ba700f1adbb489c69af311558d64370d73d36/LICENSE.TXT)

Commit `f9826cf` froze 19 development and 20 test worker IDs, the 20 selected gold items, source checksums, and a configuration digest covering the scoring and benchmark code before any evaluation. Commit `d2339c3` froze the final type-annotated implementation before the single Bluebirds run. Worker and gold-item digests were identical in both commits. The Bluebirds development workers were reserved. No labels outside the sampled gold questions enter detector scoring. The seeded attack generator uses all available ground truth to construct the planted behavior. [Seal](../evals/test/bluebirds.json)

The comparison uses the same panels for every method. At 20% planted share, careless workers give the correct answer with probability 0.60, partial copiers share half their assigned items, and class-targeted poisoners flip the chosen class with probability 0.50. Development uses two seeds per attack on CIFAR-10H and NetEaseCrowd. Bluebirds uses five. The macro averages weight datasets, attack types and seeds equally. Precision is zero for an attacked panel issuing no alerts. V1 uses binary decisions for AUROC. Previous V3 and gold calibration use continuous risk. CROWDLAB uses quality scores from annotation-derived out-of-fold probabilities. [Baseline and dataset details](evaluation.md)

## Previously reported comparisons

These archived values are fractions. Each cell gives recall / FPR / AUROC. The earlier panels were closed for this iteration. V3 below denotes the continuous peer-risk method with its fixed cutoff.

| Dataset | V1 | V3 | CROWDLAB |
|---|---|---|---|
| Snow WSD | 0.5333333333333333 / 0.058823529411764705 / 0.7372549019607842 | 0.09166666666666666 / 0.00196078431372549 / 0.8801470588235294 | 0.0 / 0.0 / 0.9977941176470587 |
| CIFAR-10H | 0.13333333333333336 / 0.052222222222222225 / 0.5405555555555555 | 0.0 / 0.0 / 0.8548518518518519 | 0.0 / 0.0 / 0.5774814814814815 |
| NetEaseCrowd | 0.20444444444444443 / 0.055555555555555546 / 0.5744444444444444 | 0.16 / 0.017777777777777778 / 0.7661481481481481 | 0.013333333333333332 / 0.0 / 0.5112222222222222 |
| HateXplain | 0.03768115942028986 / 0.10989010989010987 / 0.46389552476509 | 0.005797101449275362 / 0.0014652014652014654 / 0.5451982799808887 | 0.017391304347826087 / 0.03076923076923077 / 0.3973949540453484 |

The fixed V3 cutoff detected no CIFAR-10H injections despite an AUROC of 0.8548518518518519. CROWDLAB ranked workers well on Snow WSD and issued no alerts there. Neither previously calibrated threshold delivered consistent recall or FPR across datasets. CROWDLAB’s performance here is conditional on the probability model, missing-score handling and cutoff.

## Reproduction

Install the development dependencies with `python -m pip install -e ".[dev]"`. The benchmark entry points are `python -m scripts.gold_benchmark cifar`, `python -m scripts.gold_benchmark netease` and `python -m scripts.gold_benchmark bluebirds`. The Bluebirds entry point verifies the committed seal before scoring.

## Results

The method suffix gives the requested fraction of gold items and target FPR in percent. All values are fractions. Per-seed records include the actual gold-set size, local threshold, proxy-reference size and number of low-confidence workers.

### Development macro

| Method | Recall | FPR | Precision | AUROC |
|---|---:|---:|---:|---:|
| v1 | 0.08333333333333333 | 0.04722222222222222 | 0.23432539682539683 | 0.5180555555555555 |
| v3 | 0.027777777777777776 | 0.008333333333333333 | 0.15277777777777776 | 0.6885185185185185 |
| crowdlab | 0.005555555555555556 | 0.0 | 0.08333333333333333 | 0.5264814814814814 |
| gold_0.02_1 | 0.45555555555555555 | 0.12638888888888888 | 0.3976680836823792 | 0.6885185185185185 |
| gold_0.02_2 | 0.45555555555555555 | 0.12638888888888888 | 0.3976680836823792 | 0.6885185185185185 |
| gold_0.02_5 | 0.45555555555555555 | 0.12638888888888888 | 0.3976680836823792 | 0.6885185185185185 |
| gold_0.05_1 | 0.32222222222222224 | 0.05416666666666667 | 0.4209482038429407 | 0.6811574074074074 |
| gold_0.05_2 | 0.32222222222222224 | 0.05416666666666667 | 0.4209482038429407 | 0.6811574074074074 |
| gold_0.05_5 | 0.32222222222222224 | 0.05416666666666667 | 0.4209482038429407 | 0.6811574074074074 |
| gold_0.1_1 | 0.29444444444444445 | 0.04861111111111111 | 0.425015664160401 | 0.6840740740740741 |
| gold_0.1_2 | 0.29444444444444445 | 0.04861111111111111 | 0.425015664160401 | 0.6840740740740741 |
| gold_0.1_5 | 0.34444444444444444 | 0.05694444444444444 | 0.4375 | 0.6840740740740741 |

### cifar

| Method | Recall | FPR | Precision | AUROC |
|---|---:|---:|---:|---:|
| v1 | 0.07777777777777778 | 0.030555555555555555 | 0.25833333333333336 | 0.5236111111111111 |
| v3 | 0.0 | 0.0 | 0.0 | 0.8596296296296296 |
| crowdlab | 0.0 | 0.0 | 0.0 | 0.604537037037037 |
| gold_0.02_1 | 0.7666666666666667 | 0.1611111111111111 | 0.5380262258442906 | 0.86 |
| gold_0.02_2 | 0.7666666666666667 | 0.1611111111111111 | 0.5380262258442906 | 0.86 |
| gold_0.02_5 | 0.7666666666666667 | 0.1611111111111111 | 0.5380262258442906 | 0.86 |
| gold_0.05_1 | 0.5333333333333333 | 0.03888888888888889 | 0.6065789473684211 | 0.8562037037037037 |
| gold_0.05_2 | 0.5333333333333333 | 0.03888888888888889 | 0.6065789473684211 | 0.8562037037037037 |
| gold_0.05_5 | 0.5333333333333333 | 0.03888888888888889 | 0.6065789473684211 | 0.8562037037037037 |
| gold_0.1_1 | 0.47777777777777775 | 0.03888888888888889 | 0.575031328320802 | 0.8677777777777778 |
| gold_0.1_2 | 0.47777777777777775 | 0.03888888888888889 | 0.575031328320802 | 0.8677777777777778 |
| gold_0.1_5 | 0.5777777777777777 | 0.05555555555555555 | 0.6 | 0.8677777777777778 |

| Clean panel | FPR |
|---|---:|
| v1 | 0.016666666666666666 |
| v3 | 0.0 |
| crowdlab | 0.0 |
| gold_0.02_1 | 0.18333333333333332 |
| gold_0.02_2 | 0.18333333333333332 |
| gold_0.02_5 | 0.18333333333333332 |
| gold_0.05_1 | 0.03333333333333333 |
| gold_0.05_2 | 0.03333333333333333 |
| gold_0.05_5 | 0.03333333333333333 |
| gold_0.1_1 | 0.03333333333333333 |
| gold_0.1_2 | 0.03333333333333333 |
| gold_0.1_5 | 0.05 |

[All clean and attacked panels](../benchmarks/results/gold-cifar.json)

### netease

| Method | Recall | FPR | Precision | AUROC |
|---|---:|---:|---:|---:|
| v1 | 0.08888888888888889 | 0.06388888888888888 | 0.2103174603174603 | 0.5125 |
| v3 | 0.05555555555555555 | 0.016666666666666666 | 0.3055555555555555 | 0.5174074074074074 |
| crowdlab | 0.011111111111111112 | 0.0 | 0.16666666666666666 | 0.44842592592592595 |
| gold_0.02_1 | 0.14444444444444446 | 0.09166666666666667 | 0.2573099415204678 | 0.5170370370370371 |
| gold_0.02_2 | 0.14444444444444446 | 0.09166666666666667 | 0.2573099415204678 | 0.5170370370370371 |
| gold_0.02_5 | 0.14444444444444446 | 0.09166666666666667 | 0.2573099415204678 | 0.5170370370370371 |
| gold_0.05_1 | 0.11111111111111112 | 0.06944444444444445 | 0.23531746031746031 | 0.5061111111111112 |
| gold_0.05_2 | 0.11111111111111112 | 0.06944444444444445 | 0.23531746031746031 | 0.5061111111111112 |
| gold_0.05_5 | 0.11111111111111112 | 0.06944444444444445 | 0.23531746031746031 | 0.5061111111111112 |
| gold_0.1_1 | 0.1111111111111111 | 0.058333333333333334 | 0.275 | 0.5003703703703704 |
| gold_0.1_2 | 0.1111111111111111 | 0.058333333333333334 | 0.275 | 0.5003703703703704 |
| gold_0.1_5 | 0.1111111111111111 | 0.058333333333333334 | 0.275 | 0.5003703703703704 |

| Clean panel | FPR |
|---|---:|
| v1 | 0.03333333333333333 |
| v3 | 0.016666666666666666 |
| crowdlab | 0.0 |
| gold_0.02_1 | 0.06666666666666667 |
| gold_0.02_2 | 0.06666666666666667 |
| gold_0.02_5 | 0.06666666666666667 |
| gold_0.05_1 | 0.08333333333333333 |
| gold_0.05_2 | 0.08333333333333333 |
| gold_0.05_5 | 0.08333333333333333 |
| gold_0.1_1 | 0.08333333333333333 |
| gold_0.1_2 | 0.08333333333333333 |
| gold_0.1_5 | 0.08333333333333333 |

[All clean and attacked panels](../benchmarks/results/gold-netease.json)

### bluebirds

| Method | Recall | FPR | Precision | AUROC |
|---|---:|---:|---:|---:|
| v1 | 0.41333333333333333 | 0.7466666666666666 | 0.1160245384703589 | 0.33333333333333337 |
| v3 | 0.18666666666666668 | 0.26 | 0.14915343915343915 | 0.5363333333333333 |
| crowdlab | 0.0 | 0.0 | 0.0 | 0.765 |
| gold_0.05_1 | 0.64 | 0.6066666666666667 | 0.205984940984941 | 0.5256666666666667 |
| gold_0.05_2 | 0.64 | 0.6066666666666667 | 0.205984940984941 | 0.5256666666666667 |
| gold_0.05_5 | 0.64 | 0.6066666666666667 | 0.205984940984941 | 0.5256666666666667 |

| Clean panel | FPR |
|---|---:|
| v1 | 0.7 |
| v3 | 0.1 |
| crowdlab | 0.0 |
| gold_0.05_1 | 0.5 |
| gold_0.05_2 | 0.5 |
| gold_0.05_5 | 0.5 |

[All clean and attacked panels](../benchmarks/results/gold-bluebirds.json)

## Interpretation

On Bluebirds, the default gold-calibrated method increased recall from 0.18666666666666668 to 0.64 and FPR from 0.26 to 0.6066666666666667. It missed every requested FPR target. On the clean panel it flagged half the original workers. Only two of those workers qualified as references. Across attacked panels the reference group contained two to five workers, so the three thresholds coincided. This accuracy-selected group was too small and unrepresentative to estimate the population tail. CROWDLAB had the highest Bluebirds AUROC (0.765) and delivered no alerts at its frozen cutoff.

At the default gold fraction on development, all three budgets produced the same recall and FPR. Using more gold changed coverage and thresholds. These experiments do not establish FPR control, causality of suspicious behavior, or transfer to production data. Gold item difficulty, sparse participation, three repeated injection mechanisms and variability across small worker panels limit interpretation. The mode remains opt-in. [Historical simulator experiments](simulation-benchmark.md)
