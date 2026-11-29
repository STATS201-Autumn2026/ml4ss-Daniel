# Aggregate experiment records

All rates are fractions in [0,1]. The test has 900 comments, with 450 Abusive and 450 Not Abusive labels.

- primary_test_metrics.csv: majority baseline, full-data TF-IDF + LR, and TiRoBERTa; overall and each script.
- all_test_metrics.csv: 20 predeclared test configurations, four evaluation groups per configuration.
- classical_test_metrics.csv and classical_validation_metrics.csv: baseline, weight and fixed-budget conditions.
- tiroberta_metrics.csv: validation and test metrics; tiroberta_truncation.csv records token truncation by script.
- validation_C_selection.csv and selected_classical_settings.json: C selection evidence and fixed settings.
- fixed600_training_cell_counts.csv and fixed600_seed_summary.csv: unique training counts and paired-seed summaries.
- independent_prediction_verification.csv: independently recomputed confusion matrices and F1 checks from saved local predictions.
- verified_script_label_counts.csv and verified_text_overlap.csv: input checks.
- execution/environment JSON files: recorded local runtime and versions.

TN/FP/FN/TP use Abusive as positive. FPR=FP/(FP+TN); FNR=FN/(FN+TP). Zero denominators remain undefined. CI columns are 95% Wilson bounds for each individual rate, without cluster or multiplicity adjustment.

Comment-level prediction CSVs and fitted pickle/joblib files are generated locally and excluded by the project ignore rules. Running the pipeline then verify_results.py regenerates and checks the individual predictions against these metrics.
