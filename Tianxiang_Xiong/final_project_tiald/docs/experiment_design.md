# Method and evaluation

Our primary purpose is supervised prediction: classify a cleaned Tigrinya comment as Abusive or Not Abusive, then audit errors across Ge'ez, Latin and mixed scripts. We retain the official TiALD splits of 12,317 training, 500 validation and 900 test comments (Gaim et al., 2025). The only predictor is comment_clean; abusiveness is the target and comment_script defines audit groups. Character TF-IDF (3-5 grams, min_df=2, at most 100,000 features, sublinear TF) plus logistic regression provides an inexpensive, reproducible baseline without English-only tokenization. We also evaluate the authors' already-fine-tuned, single-task TiRoBERTa through local CPU inference (maximum 256 tokens), with no further training. Comparably valid labels across scripts are a critical, unverified assumption.

TF-IDF is fitted on training text only. Overall validation Macro-F1 selects LR C from 0.5, 1, 2 and 4 (selected C=2); test labels do not select settings. A training-majority classifier is the simple baseline. All conditions use the same test set and threshold 0.5. We report Accuracy, two-class Macro-F1 and script-specific FPR and FNR with error counts and 95% Wilson intervals. FPR flags non-abusive comments; FNR misses abusive comments. These intervals do not adjust for video clustering. Training-only sensitivity checks use Latin weights 1/2/4, normalized within each label, and 600-row samples containing 340 abusive and 260 non-abusive comments. Latin shares are 10/20/30% within each label, across five paired seeds; TF-IDF is refitted for each sample. This small-budget experiment is separate from the full-data comparison. Latin has only 14 abusive test cases, so one additional miss changes FNR by 7.14 percentage points. Text and video overlap limit claims about unseen videos. This is a benchmark comparison of released systems, not a causal test of architecture or script.

## Sensitivity experiment details

Weights multiply Latin examples by 1, 2 or 4, then normalize within each true label so the original class-total weight is preserved. No unique data are added.

For each seed 13, 42, 77, 101 or 202, deterministic within-cell permutations pair the 10%, 20% and 30% Latin conditions. Each contains 600 unique training examples, exactly 340 abusive and 260 non-abusive. Non-Latin Ge'ez/mixed allocation follows their source within-label mixture. Each sample gets a freshly fitted TF-IDF representation. C and threshold remain fixed.

This pilot changes training composition under a small, artificial budget. Its Latin training abuse share is 56.7%, compared with 12.1% in the source Latin training group. Compare the three 600-row conditions with one another; do not treat them as full-data model variants with only one changed variable. Seed standard deviations are not independent-test confidence intervals.

## Output and interpretation

Accuracy and F1 depend on class composition. Report FPR/FNR together with numerators, denominators and Wilson intervals. Script-specific differences describe this benchmark and do not establish causation or actual platform-moderation outcomes.

The proposed causal-inference extension targets a randomized training-data composition intervention for a fixed algorithm and budget. It does not target the causal effect of writing in Latin. The proposed prediction extension compares single-task versus multi-task supervision and needs additional independent evaluation evidence.

Recorded truncation affected 16/900 test comments and 0/70 Latin comments under the 256-token maximum; see outputs/tiroberta_truncation.csv.
