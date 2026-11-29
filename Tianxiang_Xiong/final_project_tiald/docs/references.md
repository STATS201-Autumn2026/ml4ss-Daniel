# Sources and data governance

## Dataset and checkpoint

Gaim, Fitsum, Hoyun Song, Huije Lee, Changgeon Ko, Eui Jun Hwang, and Jong C. Park. 2025. A Multi-Task Benchmark for Abusive Language Detection in Low-Resource Settings. NeurIPS 2025 Datasets and Benchmarks.
https://arxiv.org/abs/2505.12116
https://github.com/fgaim/TiALD

Original dataset:
https://huggingface.co/datasets/fgaim/tigrinya-abusive-language-detection
Upstream revision documented in the course data card: cd080947a88b838eabf2ea8153a9b91266acd89d.

Course derivative:
https://huggingface.co/datasets/DKU-STATS201-Autumn2026/Xinyu-Tianxiang-Shaoyu-tiald-script-fairness
Analyzed revision: a1e59391c864ee72d7d126ac8faf1966b4077cca.
The unit is one Tigrinya YouTube comment. Input=comment_clean, target=abusiveness, audit group=comment_script. Official split membership is retained. The team audit informed the input checks and representation constraints.

Executed binary checkpoint:
https://huggingface.co/fgaim/tiroberta-abusiveness-detection
Revision: baa3af3aeec2d234799be5148d9b24ad8f3e833c.
SHA-256: 1d356eb585a7e31b907f8685b145c210d5f62c9132e39c405416413cf957c9b3.
Local inference only; no new fine-tuning.

Multi-task checkpoint inspected for the future roadmap:
https://huggingface.co/fgaim/tiroberta-tiald-multi-task
Inspected revision: 3422a3bf2583855af1929bb20a196f0683ddc925.
It was not executed in this contribution.

The upstream data and model cards specify CC BY 4.0:
https://creativecommons.org/licenses/by/4.0/
Retain source attribution and the course data card's access, privacy and reuse documentation.

## Method and software

Pedregosa, F., et al. 2011. Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research 12(85): 2825-2830.
https://jmlr.org/papers/v12/pedregosa11a.html
Executed version: 1.6.1. Upstream software license: BSD 3-Clause.

Wilson, E. B. 1927. Probable Inference, the Law of Succession, and Statistical Inference. Journal of the American Statistical Association 22(158): 209-212.
https://doi.org/10.1080/01621459.1927.10502953

Other pinned runtime packages are recorded in requirements.txt and outputs/environment.json. Third-party licenses remain applicable.

## Privacy, evidence and use

Published comments and source keys can remain linkable to people; source licensing does not establish anonymity. Download source comments only for the documented research use, avoid attempts to identify commenters and avoid publishing traceable examples. This folder publishes aggregate result tables. The pipeline regenerates local prediction records from the pinned input.

The benchmark uses enriched sampling, has small pure-Latin abusive subsets and has text/video overlap across splits. Script is not a demographic identity. Group-specific label reliability is unverified. Results do not establish population prevalence, discriminatory intent, real moderation outcomes or causal effects on users. Human review and further validation are needed for any moderation decision.

Figures 3 and 4 are original visualizations of the executed workflow and saved metrics. The selected Word sections follow the provided STATS 201 report template; they are working contributions rather than a complete team submission.
