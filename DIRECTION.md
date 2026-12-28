# Tiny Anomaly Lab development plan

Show whether an alert would have been useful at the time it fired. Keep future samples out of training and threshold selection.

**Design reference** · [scikit-learn TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html)

These are proposed milestones. Each stage includes a check that demonstrates the result.

## Next · Rolling evaluation

Add expanding windows with a configurable gap and a fold-by-fold timeline.

**Acceptance check** · Changing future samples must leave earlier scores unchanged. Verify train, gap and test ranges never overlap.

## Then · Alert review

Compare detectors by event recall, time to detection and false alarms per day at a fixed alert budget.

**Acceptance check** · Use one sustained event and one isolated spike. Export fold definitions, seeds and thresholds with each result.

[Back to the README](README.md)
