# Calibrate worker flags at three false-positive budgets

## Requirements

Select alert thresholds on development workers and report a separate result on a new worker holdout. Sparse workers count in the recall and false-positive denominators.

## Architecture

V3 next retains the previous worker risk ranking. The operating point determines which scores generate alerts. Fewer than four jointly labeled items yield an insufficient-evidence status.

## Implementation

Use `annotrust scan labels.csv --detector v3-next --operating-point 2`. Supported budgets are 1, 2 and 5 percent. Within each budget, maximize macro development recall, then prefer the lower measured FPR. Each attack, seed and dataset carries equal weight.

## Testing

Worker memberships were frozen at `7769068`. The score cutoffs were frozen at `19d19f0`. Tests check the packaged values, default operating point and sparse-worker classification. See [evaluation](../evaluation.md) for source, protocol, uncertainty and losses.

## Deployment

The operating point defaults to 2 for V3 next. The budgets describe calibration targets. A new crowd can have a different FPR.
