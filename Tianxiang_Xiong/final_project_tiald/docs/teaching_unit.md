# When a better overall score hides subgroup failure

**Audience:** introductory machine-learning or social-science students who know a confusion matrix. **Time:** 10-15 minutes. **Purpose:** distinguish aggregate prediction quality from subgroup error allocation. No model download or retraining is needed.

## Evidence to open

Use [primary_test_metrics.csv](../outputs/primary_test_metrics.csv), [verified subgroup counts](../outputs/verified_script_label_counts.csv) and [fixed-size pilot summaries](../outputs/fixed600_seed_summary.csv). The observations are the same 900 official TiALD test comments. Abusive is the positive class. Data and checkpoint: Gaim et al. (2025), *A Multi-Task Benchmark for Abusive Language Detection in Low-Resource Settings*, https://arxiv.org/abs/2505.12116v2 . Analyzed course-data revision: `a1e59391c864ee72d7d126ac8faf1966b4077cca`.

## Activity

Work alone for three minutes, compare reasons with a partner for three minutes, then write a two-sentence decision.

1. For the `latin` rows, find TP, TN, FP and FN for `TFIDF_LR` and `TiRoBERTa`. Calculate FPR = FP/(FP+TN) and FNR = FN/(FN+TP). State the denominator for each rate.
2. Compare overall and Latin Macro-F1. Does the model ranking change? Explain why zero Latin false positives is insufficient evidence of equitable moderation.
3. In the 600-row pilot, compare the five-seed Latin means at 10% and 30% Latin training representation. Is one condition better on both FPR and FNR? Explain why comparing either pilot with the full-data LR model does not isolate the effect of Latin representation.
4. Give one next test that addresses uncertainty or validity. Name the cases to hold fixed, a metric with units and the limitation it would address. Do not claim that a proposed test has run.

## Answers and checks

| Model, Latin test group | TP | TN | FP | FN | FPR | FNR | Two-class Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF + LR | 4 | 55 | 1 | 10 | 1/56 = 1.79% | 10/14 = 71.43% | 66.51% |
| Single-task TiRoBERTa | 0 | 56 | 0 | 14 | 0/56 = 0.00% | 14/14 = 100.00% | 44.44% |

Overall Macro-F1 is 82.32% for LR and 86.67% for TiRoBERTa. The ranking reverses for Latin. TiRoBERTa calls every Latin comment non-abusive, so it makes no false positive while missing every abusive Latin test comment. Script is a comment characteristic; these results alone do not establish demographic discrimination or a population-wide failure rate.

At 10% Latin training representation, mean Latin FPR is 82.14% and FNR is 2.86%. At 30%, FPR is 66.79% and FNR is 8.57%. False alarms decrease while missed abuse increases. These are means across five paired training seeds, not 350 independent Latin comments. The fixed-size pilot also changes training size and script-specific label composition relative to full-data LR.

One additional missed Latin abusive comment changes FNR by 100/14 = 7.14 percentage points. The Wilson 95% interval for TiRoBERTa's Latin FNR is 78.5-100.0%, without video-cluster adjustment. An acceptable next test could use a larger independently labeled, video-disjoint sample with more Latin abusive cases, then compare paired FPR/FNR changes with denominators and uncertainty. Another could use native-verified same-meaning script pairs to investigate content confounding. Both require documented label validity.

**Interpretation check.** A strong answer reports both errors, recognizes the small denominator, separates the pilot from the full-data comparison and avoids a causal script claim. Recommending a model solely because its aggregate F1 is higher does not pass this check.

Optional arithmetic without downloading comments:

```python
import pandas as pd

metrics = pd.read_csv('outputs/primary_test_metrics.csv')
latin = metrics.query("group == 'latin' and model in ['TFIDF_LR', 'TiRoBERTa']").copy()
latin['FPR_percent'] = 100 * latin['fp'] / (latin['fp'] + latin['tn'])
latin['FNR_percent'] = 100 * latin['fn'] / (latin['fn'] + latin['tp'])
print(latin[['model', 'fp', 'fn', 'FPR_percent', 'FNR_percent']].to_string(index=False))
```

This worksheet was added with the 6 December README revision using the existing saved outputs. It is a teaching activity, not a new experiment. Return to the [project README](../README.md).
