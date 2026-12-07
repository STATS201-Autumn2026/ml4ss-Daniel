# Beyond Accuracy: Writing-System Fairness in Tigrinya Abusive Language Detection

## Acknowledgements and author contributions

<img align="right" width="172" src="assets/dku-signature-white.png" alt="Duke Kunshan University, 昆山杜克大学">

**Course submission.** Submitted to STATS 201 Introduction to Machine Learning for Social Science, instructed by Prof. Luyao (Sunshine) Zhang, Duke Kunshan University. Team 4: Shaoyu Feng, Tianxiang Xiong and Xinyu Liao. This project overview was updated on 6 December 2026.

**Project acknowledgement.** This project began in STATS 201 at Duke Kunshan University. We thank Prof. Luyao Zhang for guidance on research design and originality, the course seminars and Shilin Ou for research inspiration, and our classmates for roundtable feedback. These discussions helped us clarify the contribution beyond model comparison and distinguish writing-system disparities from differences in comment content. We thank Gaim and colleagues for releasing TiALD and the TiRoBERTa checkpoints. Identifiable handwritten peer evaluations remain class-only.

**Team contribution statement.** The allocation below follows the author note in the supplied 6 December report.

| Author | Contribution |
|---|---|
| Shaoyu Feng | Curated TiALD; audited data quality, representation and measurement limitations; prepared the data section and Figure 2; contributed Data and Measurement and Explanation in Appendix B. |
| Tianxiang Xiong | Implemented the models and evaluation pipeline; compared models and training-data interventions; generated Figures 3 and 4; prepared the methods section; contributed Prediction and Causal Inference in Appendix B. |
| Xinyu Liao | Developed the question, literature framing and contribution; prepared the question and findings sections, Figure 1 and Appendix A; contributed Optimization and Frontier Methods in Appendix B; integrated the report. |
| Shared work | Refined the question, discussed the design, interpreted findings and reviewed the report. Numeric verification is documented in the saved outputs; it does not establish that every author independently reran the pipeline. |

[CRediT contributor roles](https://credit.niso.org/contributor-roles/).

<br clear="all">

## Poster

[![A0 exhibition poster: higher overall Macro-F1 coincides with missed Latin-script abuse. Click to open the actual poster PDF.](poster.png)](poster.pdf)

[Open the A0 poster PDF](poster.pdf) · **Editable team design:** [Team 4 Canva poster](https://www.canva.com/design/DAHc30gItK0/ImcMmLOvpcY2K-G8bPwZAw/edit).

The poster was refreshed on 7 December 2026 from the team's supplied updated Canva PDF, preserved without content changes. The one-page PDF measures approximately 1189 × 841 mm (A0 landscape); the 2048 × 1449 px PNG preview is rendered from that PDF. The preview opens the actual PDF.

## Table of contents

[Question and contribution](#question-and-contribution) · [Data and paper](#data-and-paper) · [Method map](#method-map) · [Frontier comparison](#frontier-comparison) · [Findings and reproduction](#findings-and-reproduction) · [Roadmap and SDG](#roadmap-and-sdg) · [Review and revisions](#review-and-revisions) · [Learning and handoff](#learning-and-handoff) · [Statements and references](#statements-and-references)

## Question and contribution

**Research question.** How does writing-system representation relate to algorithmic fairness in Tigrinya abusive-language detection, and can training-data rebalancing reduce subgroup error disparities without compromising overall predictive performance?

We study Ge'ez, Latin and mixed-script comments in TiALD. Potential beneficiaries are Tigrinya commenters, people exposed to online abuse, moderators and researchers working on under-resourced languages. False positives may flag legitimate expression; false negatives may leave abuse unaddressed. These are plausible implications of prediction errors, not measured platform outcomes.

Gaim et al. (2025) introduced TiALD and discussed script-related robustness in Appendix A.3. Our contribution is a quantitative audit of representation, subgroup error disparities and training-data intervention trade-offs. We report the denominators and uncertainty behind errors rather than using aggregate predictive performance as the sole criterion. The completed intervention evidence is exploratory; it does not identify the causal effect of writing in a particular script.

**Project paper, 6 December 2026 snapshot:** [STATS201 Progress Report and Demo, PDF](reports/Team4_Report_1206.pdf). This is the supplied 12-page report, including statements and Appendices A and B; it is not presented as a completed A-D final submission.

**Project repository:** https://github.com/STATS201-Autumn2026/ml4ss-Daniel/tree/main/Tianxiang_Xiong/final_project_tiald

**Executed code and results snapshot:** https://github.com/STATS201-Autumn2026/ml4ss-Daniel/tree/acf2c26f5a092f29f3bf401d0f60a8912bade819/Tianxiang_Xiong/final_project_tiald

## Data and paper

| Major dataset | Hugging Face dataset and revision | Associated dataset paper | Scope and reuse |
|---|---|---|---|
| TiALD course release | https://huggingface.co/datasets/DKU-STATS201-Autumn2026/Xinyu-Tianxiang-Shaoyu-tiald-script-fairness ; revision `a1e59391c864ee72d7d126ac8faf1966b4077cca` | Gaim, F., Song, H., Lee, H., Ko, C., Hwang, E. J., and Park, J. C. (2025). *A Multi-Task Benchmark for Abusive Language Detection in Low-Resource Settings*. NeurIPS 2025, Datasets and Benchmarks. https://arxiv.org/abs/2505.12116v2 | 13,717 human-annotated Tigrinya YouTube comments; June 2015-June 2022; one comment per observation. Original providers specify CC BY 4.0; retain attribution and source access/privacy conditions. |
| Upstream TiALD, provenance of the same observations | https://huggingface.co/datasets/fgaim/tigrinya-abusive-language-detection ; revision `cd080947a88b838eabf2ea8153a9b91266acd89d` | Same Gaim et al. paper and [official source repository](https://github.com/fgaim/TiALD) | The upstream source and course release are not two independent samples. Official split membership is retained. |

**Measurement.** `comment_clean` is the only predictor, `abusiveness` is the binary target and `comment_script` defines the audit groups. The abuse label represents directed attacks, insults, degradation or threats, rather than disagreement alone. Script is a comment-level characteristic, not a demographic identity. The source authors report nine native-speaker annotators, overall abuse-label Cohen's κ = 0.758 and expert-adjudicated test labels; comparable label validity across scripts remains unverified.

| Official split | Ge'ez | Latin | Mixed | Total |
|---|---:|---:|---:|---:|
| Training | 8,415 | 851 | 3,051 | 12,317 |
| Validation | 356 | 37 | 107 | 500 |
| Test | 612 | 70 | 218 | 900 |

Source: [verified script-by-label counts](outputs/verified_script_label_counts.csv). The data audit found no missing or empty core fields and no repeated sample/comment IDs. Exact cleaned text and videos overlap across splits, so the official test does not establish generalization to unseen videos. Latin has only 14 abusive test comments and two abusive validation comments. Enriched sampling also prevents interpreting the dataset's abuse proportion as YouTube population prevalence. See [measurement and design documentation](docs/experiment_design.md).

## Method map

[![Appendix A method map: research question, representation audit, subgroup fairness audit, interventions, empirical evidence and revision.](assets/Appendix_A_Method_Map.svg)](assets/Appendix_A_Method_Map.svg)

[Open the GitHub map](assets/Appendix_A_Method_Map.svg) · [Download the supplied editable draw.io source](assets/Appendix_A_Method_Map.drawio) · [Open the diagram editor](https://app.diagrams.net/).

**Source and assumption.** Original team diagram, supplied on 6 December 2026 as `Appendix_A(1).drawio`. The preview retains its text, node order, colors and connections. A reader can download the source and open it in diagrams.net; a live shared editing session is not implied. The critical assumption is comparable label validity across scripts. Empirical evidence feeds back into improved coverage, label checks and independent evaluation. [Source-file hashes](assets/source_manifest.json) identify the report and diagram snapshots.

## Frontier comparison

**Observed comparison.** The conventional model is character TF-IDF (3-5 grams) plus logistic regression. The advanced model is the authors' released, single-task TiRoBERTa abuse checkpoint. We change the representation and released classifier while fixing comment-only inputs, the binary target, the official splits, the same 900 test comments and threshold 0.5. TiRoBERTa runs on CPU with a 256-token limit and no additional fine-tuning.

The checkpoint is https://huggingface.co/fgaim/tiroberta-abusiveness-detection at revision `baa3af3aeec2d234799be5148d9b24ad8f3e833c`. Its internal label 0 is Abusive; the evaluation maps abuse to positive `y=1`. Historical pretraining/fine-tuning budgets are not matched to LR. This is a comparison of released systems, not an isolated architecture or training-budget experiment.

| Metric and unit | Preferred direction | TF-IDF + LR | Single-task TiRoBERTa | Evidence and limit |
|---|---|---:|---:|---|
| Overall two-class Macro-F1, % | Higher | 82.32 | 86.67 | Observed on the same 900 comments; aggregate gains can mask subgroup failures. |
| Latin FPR, % of true non-abusive comments | Lower | 1.79 (1/56) | 0.00 (0/56) | Zero false positives coincides with predicting every Latin comment non-abusive. |
| Latin FNR, % of true abusive comments | Lower | 71.43 (10/14) | 100.00 (14/14) | 95% Wilson intervals: 45.4-88.3% and 78.5-100.0%; small denominators. |
| Latin two-class Macro-F1, % | Higher | 66.51 | 44.44 | Observed subgroup performance reverses the aggregate ranking. |

Exact source: [primary test metrics](outputs/primary_test_metrics.csv). FPR divides false positives by true non-abusive cases; FNR divides false negatives by true abusive cases. The intervals do not adjust for video clustering or training uncertainty. A training-majority classifier supplies the simple benchmark: 50.00% Accuracy and 33.33% Macro-F1.

**Decision.** Neither higher aggregate F1 nor one lower error rate is sufficient evidence to replace the baseline for a fairness objective. Any proposed adoption needs independent evidence about both error types and the relevant moderation costs. The multi-task and cross-script methods below remain unrun proposals.

## Findings and reproduction

**Main finding.** TiRoBERTa improves overall Macro-F1 but misses all 14 abusive Latin test comments. This describes the released model on this benchmark; it does not establish demographic discrimination or a population-wide Latin failure rate.

[![Figure 4. Aggregate performance and script-specific FPR/FNR on 900 fixed TiALD test comments.](figures/Figure_4_Initial_Findings.png)](figures/Figure_4_Initial_Findings.pdf)

**Figure 4 credit and verification.** Original project figure from saved predictions; data/checkpoint: Gaim et al. (2025). [Figure-generation code](make_report_figures.py), [exact values](outputs/primary_test_metrics.csv) and [numeric verification](outputs/independent_prediction_verification.csv) are available. The GitHub figure is the existing result export; the supplied report's caption provides the updated fairness framing. Wilson intervals are comment-level intervals without video-cluster adjustment.

| Script | Test comments | LR FPR | LR FNR | TiRoBERTa FPR | TiRoBERTa FNR |
|---|---:|---:|---:|---:|---:|
| Ge'ez | 612 | 76/300 | 45/312 | 41/300 | 40/312 |
| Latin | 70 | 1/56 | 10/14 | 0/56 | 14/14 |
| Mixed | 218 | 15/94 | 12/124 | 14/94 | 11/124 |

**Training-data interventions.** Full-data Latin weight multipliers 1/2/4 left Latin FPR/FNR unchanged. A separate 600-row LR pilot fixed 340 abusive and 260 non-abusive training comments and varied Latin shares within each label over five paired seeds. Its five-seed mean Latin FPR ranged from 66.8% to 82.1%, while mean FNR ranged from 1.4% to 8.6%. Overall Macro-F1 means were 64.3-65.0%. These are ranges across condition means, not confidence intervals or single-run ranges. See [pilot summaries](outputs/fixed600_seed_summary.csv) and [training-cell counts](outputs/fixed600_training_cell_counts.csv). The pilot differs from full-data LR in training size and script-specific label composition; its difference cannot be attributed to Latin representation alone.

| To reproduce one result | Project instructions |
|---|---|
| Start | Use a separate Python environment and [requirements.txt](requirements.txt). Recorded execution: Windows, Python 3.13.5, scikit-learn 1.6.1, torch 2.9.1 and transformers 4.57.3. TiRoBERTa used CPU, four torch threads, batch size 8 and maximum length 256. A GPU is optional. |
| Run | From this project folder: `python -m pip install -r requirements.txt`, `python download_inputs.py --mode all`, `python run_models.py --stage all`, `python verify_results.py`, then `python make_report_figures.py`. Inputs use the dataset/checkpoint revisions above. The model download is about 499 MB. |
| Time | Logs record 26.59 seconds for the classical stage (19 test-model conditions) and 304.04 seconds for single-task TiRoBERTa inference. These machine-specific measurements are not a guaranteed runtime or a matched compute comparison; allow additional download/setup time. |
| Check | Inspect `outputs/primary_test_metrics.csv`: TiRoBERTa Latin `fn=14`, `tp=0`, `fp=0`, `tn=56`. `verify_results.py` checks locally generated per-comment predictions; Figure 4 is regenerated in `figures/`. The published verification contains 80 model-by-group rows. |

The [Colab rerun notebook](https://colab.research.google.com/github/STATS201-Autumn2026/ml4ss-Daniel/blob/main/Tianxiang_Xiong/final_project_tiald/Member_B_Reproduce.ipynb) is a wrapper for reproduction; its cells have not themselves been executed in the released record. Raw comments and model weights are downloaded from pinned providers; this folder publishes aggregate outputs. [Environment](outputs/environment.json), [execution settings](outputs/tiroberta_execution.json), [source hashes](provenance/) and [AI-use record](docs/ai_use.md) document the run.

## Roadmap and SDG

**What changed.** Better aggregate performance concealed missed Latin abuse, and rebalancing produced error trade-offs. Small subgroup denominators and uncertain label comparability now take priority over adding model complexity. The following are proposed extensions to Appendix B, not completed findings.

| Direction | Next question | Data or design | Evaluation check |
|---|---|---|---|
| Data and measurement | Can subgroup labels and error estimates be made more reliable? | Independently collect stratified Tigrinya comments with more Latin abusive cases; use native-speaker double annotation and retain sampling probabilities where feasible. | Script-specific agreement, denominators and narrower FPR/FNR intervals; weighted population estimates only when sampling supports them. |
| Explanation | Are script differences associated with topic, length or source-video composition? | Model FP and FN separately with script, text characteristics and video metadata. | Compare adjusted/unadjusted gaps; test stability on held-out videos; interpret as associations. |
| Prediction | Does joint sentiment/topic supervision reduce subgroup errors? | Compare released single-/multi-task TiRoBERTa on identical comments; verify task-specific decoding. Auxiliary labels are not prediction-time inputs. | Paired FPR/FNR, subgroup/overall Macro-F1 and compute cost; confirm gains independently. |
| Causal inference | For a fixed algorithm and budget, what does training composition change? | Extend the 600-row pilot to at least 30 prospective paired draws, keeping 340/260 label counts and settings fixed; reserve video-disjoint evaluation data. | Paired error changes, variation across draws and video-cluster uncertainty. The estimand concerns training composition, not a causal effect of script or moderation on people. |
| Optimization | How should limited human review be allocated? | Compare a global-threshold policy, proportional review and constrained allocation under one budget. | Subgroup errors, review workload and prespecified error costs; sensitivity to alternative cost weights. |
| Frontier methods | Can semantically aligned Ge'ez/Latin representations improve robustness? | Native-speaker-verified transliteration pairs and contrastive learning; include an otherwise identical model without alignment. | Overall Macro-F1, subgroup FPR/FNR and paired prediction consistency on independent comments; match adaptation budgets. |

**One feasible next test, proposed.** Tianxiang would first compare the released single-task and multi-task TiRoBERTa checkpoints as a practical step toward the frontier roadmap. Before evaluating, verify the abuse-task decoding rule: the multi-task checkpoint's eleven outputs are not eleven competing abuse classes. Use only comment text and fix the 900 exploratory cases, threshold 0.5, 256-token limit, batch size 8, four CPU threads and a planning ceiling of 15 CPU-minutes per checkpoint after downloads. This ceiling is proposed, not an observed multi-task runtime; original training budgets remain unmatched.

Two primary metrics are Latin FNR (%, lower) and overall two-class Macro-F1 (%, higher); report every script's FPR as a constraint. Advance to independent, video-disjoint validation only if Latin FNR improves, no script's FPR increases and overall Macro-F1 is no lower than LR. Otherwise retain the baseline and report the trade-off. This is a research screening rule, not a deployment recommendation. Tianxiang owns decoding/evaluation; Shaoyu would coordinate expanded sampling and label checks; Xinyu would integrate the comparison and decision criteria. Native-speaker verification and adaptation resources must be secured before the contrastive experiment.

**SDG connection.** The poster connects the project to [SDG target 10.2](https://sdgs.un.org/goals/goal10): social inclusion for underrepresented writing-system communities. Stakeholders are Tigrinya commenters and moderators. Project indicators are subgroup FPR/FNR, their gaps and review workload; these are operational research measures, not official SDG indicator 10.2.1. Reducing missed attacks may increase false flags or human-review costs. We have not measured a change in inclusion or real moderation outcomes.

## Review and revisions

This is a public Appendix C summary. Identifiable reviewer records, handwritten forms and class review IDs belong in the class channel. The report snapshot includes Appendices A/B; the final class-only revision record still needs the complete C/D materials.

**Review given.** In the roundtable robot-upgrade project, we asked which additional pilot measure would help evaluate business value and discussed blinded scoring. Its evidence that shorter runs can score lower illustrates why task duration alone is insufficient. A proposed validity check would compare model-based and time-only rankings with blinded human quality judgments on the same held-out trials. This is a possible methodological exchange, not evidence that a scoring method has already transferred to TiALD.

| Review point or part | Decision and reason | Change, evidence or open next step |
|---|---|---|
| Contribution beyond reproducing TiALD | Adopt: make algorithmic fairness the question and treat prediction as the audit tool. | Report pp. 1-2 and 4-6; three contributions are representation, subgroup errors and intervention trade-offs. Retain saved numerical findings after cross-checking metrics. |
| Generate new data or compare the same content across scripts | Adapt: retain TiALD for reproducibility and propose native-verified matched-script pairs. | Appendix B Explanation/Frontier; supplied Appendix A now traces the fairness workflow. Native-language verification and independent sampling remain open. |
| More Latin examples and validation-based threshold tuning | Adopt expanded coverage; defer Latin-specific tuning because validation has only two abusive Latin cases. | [Subgroup counts](outputs/verified_script_label_counts.csv); retain threshold 0.5 in the observed audit. Shaoyu/Tianxiang would collect and evaluate fresh cases. |
| Distinguish script differences from content differences | Adopt the concern; limit the current claim and propose topic/length/video adjustment. | Report measurement/method limitations and Appendix B Explanation/Causal; adjusted and matched-pair tests have not been run. |
| Script-stratified testing and Latin human review | Adapt: keep official splits for benchmark comparability; propose video-disjoint, script-stratified confirmation and equal-budget review policies. | Appendix B Data/Optimization. Tianxiang would compare both error types and review costs; current evidence does not justify deployment. |
| Figures, findings and statements | Retain the measured results; clarify counts, Wilson intervals, pilot budgets and descriptive limits. | Report Figures 3/4; [primary metrics](outputs/primary_test_metrics.csv) and [pilot means](outputs/fixed600_seed_summary.csv). No multi-task execution or causal script effect is claimed. |
| Appendices A-D | Use the supplied editable A; retain and develop B's six empirical directions. | C is summarized here without private identities. Individual D reflections and formal class review identifiers are not supplied in the report snapshot. |
| Code, dataset and teaching unit | Retain the pinned pipeline and official splits for reproducibility; add a short reusable audit exercise. | [Teaching unit](docs/teaching_unit.md), [provenance](provenance/) and the existing verification script. A fresh-reader rerun remains a useful handoff check. |
| Poster | Retain the supplied design and measured finding; use the report's contribution allocation here. | The supplied A0 PDF and PNG are embedded above and byte-checked. The role credits still need team reconciliation; this update does not edit the Canva design. |

## Learning and handoff

**Intellectual growth.** Roundtable peer review and reflective practice shifted the reasoning from selecting the strongest aggregate model to defending an evaluation rule for a social-science question. Tianxiang's 2 December self-review proposed multi-task testing; the next test now needs fixed cases, verified decoding and subgroup errors, with content differences checked before script-related conclusions. This reflects the Week 6 Learning Pathway milestone of a critically assessed contribution.

**Professional handoff.** The reusable artifact is the subgroup-audit pipeline, pinned outputs and figures. Future students and low-resource-language researchers can use them to examine who bears errors and whether an intervention improves one error type at another's expense. Before wider use, reproduce the tables from pinned inputs in a fresh environment, verify the positive-class mapping and check the figure captions against the output rows.

**Reusable teaching unit:** [When a better overall score hides subgroup failure](docs/teaching_unit.md). Intended learner: a student familiar with a confusion matrix. Activity: calculate Latin FPR/FNR and Macro-F1 for both classifiers, explain their opposing rankings, and evaluate the rebalancing claim. The unit includes numeric answers and an interpretation check using the existing CSVs; no model download is required.

Individual Appendix D1/D2 reflections belong to the respective authors' class submissions. The public summary above does not replace those individual reflections.

**Appendix D3 poster links:**

1. A0 poster PDF: https://github.com/STATS201-Autumn2026/ml4ss-Daniel/blob/main/Tianxiang_Xiong/final_project_tiald/poster.pdf
2. Editable team design: https://www.canva.com/design/DAHc30gItK0/ImcMmLOvpcY2K-G8bPwZAw/edit

## Statements and references

**Course-project disclaimer.** The authors are responsible for this student project's analysis and interpretations. The evidence concerns comment-level benchmark performance, not population prevalence, demographic discrimination, a causal effect of writing systems, or observed harm from moderation. These models are not presented as ready for automatic deployment.

**Responsible AI.** ChatGPT supported brainstorming, data-audit/analysis code, interpretation, report and README drafting, and diagram preparation. Recorded findings come from TiALD and saved experimental outputs, not invented numerical evidence. Verification includes code-assisted recomputation of confusion matrices and metrics and comparison with the report. This README revision did not rerun or fine-tune the models. Team members remain responsible for checking claims and their own final statements. See [AI-use record](docs/ai_use.md).

**Open science.** Analysis code and documentation follow the repository's [MIT license](../../LICENSE). The original data/checkpoint providers specify [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); retain their attribution, access terms and privacy restrictions. Pinned data/model versions, environment, source hashes, aggregate outputs and figure code support reproduction. Raw comments, model weights and identifiable class reviews are not included in this folder. Published availability does not make comments anonymous; no attempt should be made to identify commenters.

**Individual honor pledge.** The supplied 6 December poster records: “I have neither given nor received any unacknowledged aid on this project.” The names and dates recorded there are Shaoyu Feng, 6 December 2026; Tianxiang Xiong, 6 December 2026; and Xinyu Liao, 6 December 2026. This reproduces the source record; it does not assert new author approval of this README revision.

**References and visual permissions.**

- Gaim, F., Song, H., Lee, H., Ko, C., Hwang, E. J., and Park, J. C. (2025). *A Multi-Task Benchmark for Abusive Language Detection in Low-Resource Settings*. NeurIPS 2025, Datasets and Benchmarks. https://arxiv.org/abs/2505.12116v2 . Dataset, checkpoints and original benchmark; source terms remain applicable.
- Sap, M., Card, D., Gabriel, S., Choi, Y., and Smith, N. A. (2019). The Risk of Racial Bias in Hate Speech Detection. *Proceedings of ACL*, 1668-1678. https://aclanthology.org/P19-1163/ . Background on linguistic variation and detection bias; not evidence of demographic discrimination in this project.
- Spliethöver, M., Menon, S. N., and Wachsmuth, H. (2024). Disentangling Dialect from Social Bias via Multitask Learning to Improve Fairness. *Findings of ACL 2024*, 9294-9313. https://doi.org/10.18653/v1/2024.findings-acl.553 . Related method and fairness framing.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830. https://jmlr.org/papers/v12/pedregosa11a.html . LR/TF-IDF implementation; software license BSD 3-Clause. Other runtime versions are in [requirements.txt](requirements.txt).
- Wilson, E. B. (1927). Probable Inference, the Law of Succession, and Statistical Inference. *Journal of the American Statistical Association*, 22(158), 209-212. https://doi.org/10.1080/01621459.1927.10502953 . Interval method.
- Feng, S., Xiong, T., and Liao, X. (2026). *Beyond Accuracy: Writing-System Fairness in Tigrinya Abusive Language Detection*. [6 December course report](reports/Team4_Report_1206.pdf), original team method map and measured-results figures. The supplied draw.io source is preserved; its README preview is a rendering of that source.
- Zhang, L. (2026). [STATS 201 annotated final-project README example](https://github.com/sunshineluyao/ml4ss/tree/final-project-annotated-example). Structure adapted for this team project under the repository's MIT license; instructional placeholder text is not retained.

**University mark.** The bilingual DKU logo, supplied in the instructor's template, identifies course affiliation. Duke Kunshan University retains the rights to its logo. [DKU Communications and Brand Identity Guide](https://www.dukekunshan.edu.cn/media/) · [Original logo artwork](https://www.dukekunshan.edu.cn/images/uploads/2021/08/large_dku-Logo-e1649298929570.png).
