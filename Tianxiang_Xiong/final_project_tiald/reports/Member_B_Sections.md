# Member B report sections

AI-assisted working draft for team review. These sections were prepared from the completed local experiments. Instructor authorization and human approval are not established by this repository.

## Page 3 Method and evaluation

### Main empirical purpose and design

Our primary purpose is supervised prediction: classify a cleaned Tigrinya comment as Abusive or Not Abusive, then audit errors across Ge'ez, Latin and mixed scripts. We retain the official TiALD splits of 12,317 training, 500 validation and 900 test comments (Gaim et al., 2025). The only predictor is comment_clean; abusiveness is the target and comment_script defines audit groups. Character TF-IDF (3-5 grams, min_df=2, at most 100,000 features, sublinear TF) plus logistic regression provides an inexpensive, reproducible baseline without English-only tokenization. We also evaluate the authors' already-fine-tuned, single-task TiRoBERTa through local CPU inference (maximum 256 tokens), with no further training. Comparably valid labels across scripts are a critical, unverified assumption.

### Evaluation

TF-IDF is fitted on training text only. Overall validation Macro-F1 selects LR C from 0.5, 1, 2 and 4 (selected C=2); test labels do not select settings. A training-majority classifier is the simple baseline. All conditions use the same test set and threshold 0.5. We report Accuracy, two-class Macro-F1 and script-specific FPR and FNR with error counts and 95% Wilson intervals. FPR flags non-abusive comments; FNR misses abusive comments. These intervals do not adjust for video clustering. Training-only sensitivity checks use Latin weights 1/2/4, normalized within each label, and 600-row samples containing 340 abusive and 260 non-abusive comments. Latin shares are 10/20/30% within each label, across five paired seeds; TF-IDF is refitted for each sample. This small-budget experiment is separate from the full-data comparison. Latin has only 14 abusive test cases, so one additional miss changes FNR by 7.14 percentage points. Text and video overlap limit claims about unseen videos. This is a benchmark comparison of released systems, not a causal test of architecture or script.

![Figure 3](../figures/Figure_3_ML_Methodology.png)

Figure 3. Comment-only prediction and script-specific evaluation. Official splits are retained; training determines features and weighting, validation selects LR C, and the test set remains fixed. Data and TiRoBERTa checkpoint: Gaim et al. (2025). LR implementation: scikit-learn (Pedregosa et al., 2011). Original diagram of the executed workflow.

## Figure 4 and findings for Member C

TiRoBERTa increased overall Macro-F1 from 0.8232 to 0.8667, but Latin Macro-F1 decreased from 0.6651 to 0.4444. It classified all 70 Latin test comments as Not Abusive, missing 14/14 abusive cases (FNR 100%; 95% Wilson interval 78.5-100%). LR missed 10/14 (71.4%; 45.4-88.3%). These results show why aggregate scores need a script-specific audit. The estimates describe this benchmark; the small Latin positive sample does not establish a population-wide failure rate or demographic discrimination.

![Figure 4](../figures/Figure_4_Initial_Findings.png)

Figure 4. Performance on the same 900 official TiALD test comments. A-B show Accuracy and two-class Macro-F1; C-D show false-positive and false-negative rates. Labels in C-D are errors divided by eligible non-abusive or abusive comments, respectively. Vertical bars are 95% Wilson intervals, conditional on the observed comments and without cluster adjustment. Abusive is the positive class; threshold=0.5 for both models. TiRoBERTa is the authors' single-task checkpoint, not a newly fine-tuned model. Data and checkpoint: Gaim et al. (2025); figure generated from the saved local predictions.

Member C supplies the actual workshop-feedback response and Week 6 decision when assembling Page 4.

## Appendix B Member B contribution

Member B contribution. The studies below are proposed extensions; the completed five-seed sampling experiment is identified as a pilot. Prediction is the main method because labeled comments support held-out classification. The reusable contribution is the script-specific error audit with denominators and uncertainty, rather than evidence of effects on users.

### Prediction

**Question.** Can joint sentiment and topic supervision reduce missed Latin-script abuse without increasing false positives on non-abusive comments?

**Data and design.** First compare the authors' published single-task and multi-task TiRoBERTa checkpoints on the unchanged benchmark as an exploratory extension. Extract only the abuse-task outputs using a verified task-specific decoding rule; the eleven labels are not eleven competing abuse classes. Auxiliary labels remain training targets, not observed inputs at prediction time. Confirm any apparent gain on independent labeled comments with more Latin abusive cases and documented coverage of topics and channels.

**Evaluation check.** Fix decoding and thresholds before evaluation. Compare paired FPR/FNR changes, group Macro-F1 and overall Macro-F1 on identical comments, with uncertainty and compute cost. A lower Latin FNR is convincing only alongside its false-positive cost; an improved aggregate score alone is insufficient. The present test has already been inspected, so follow-up benchmark comparisons must be labeled exploratory.

### Causal inference

**Question.** For a specified algorithm, training budget and class balance, what is the effect of changing Latin representation in the training sample on subsequent prediction errors?

**Data and design.** Extend the completed 600-row, five-seed pilot through at least thirty prospectively specified paired random draws. Hold the 340/260 label counts, model, hyperparameters and evaluation comments fixed while changing Latin shares within each label. Refit the representation for each draw. Recover source-video metadata to reserve an adequate evaluation sample before inspection and prevent overlap with its training videos. Compare each composition with the 10% Latin condition under the same draw protocol.

**Evaluation check.** Estimate paired average changes in FPR/FNR and overall Macro-F1, report variation across draws and evaluate uncertainty across held-out video clusters. Repeated predictions on one test set are not independent test populations. The estimand concerns a training-data intervention for this algorithm and budget; it does not identify the effect of writing in Latin or effects of actual platform moderation on people.

Return to the advance cycle. If Latin error estimates remain unstable, improve coverage and label-validity checks before escalating model complexity; then specify a new design, estimate, test, compare and revise.

Sources: see [references](../docs/references.md).
