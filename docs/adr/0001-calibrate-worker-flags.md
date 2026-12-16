# Calibrate worker flags using independent peer votes

## Requirements

Improve recall on partial copying and class-targeted errors under a development false-positive budget of 0.02. Keep prior detector configurations available.

## Architecture

V3 supplies the initial flags. To score a worker, estimate a reference label from decisive peers outside the worker’s comparison group. Shared assignments and high agreement establish candidate groups. Joint errors against outside peers supply evidence of copying.

## Implementation

Use binomial tail scores for global disagreement, concentrated class flips and shared errors. Apply multiplicity corrections to class and pair comparisons. Existing V3 flags add one unit to the negative log probability score. These scores rank workers for review. They are not probabilities of misconduct.

## Testing

Freeze the worker manifests before calibration. Choose the cutoff on development only. Compare the old and new V3 configurations, V1 and CROWDLAB on the same seeded panels. See [evaluation](../evaluation.md).

## Deployment

The experiment provides an opt-in Python scoring function. Keep the CLI default unchanged. Natural assignment batches can resemble injected copying, and a single outside vote is a weak reference.
