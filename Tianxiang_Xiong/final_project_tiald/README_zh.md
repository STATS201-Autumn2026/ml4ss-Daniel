# Member B 中文说明

本项目比较 TF-IDF + Logistic Regression 和作者已经微调的单任务 TiRoBERTa，并按 Ge'ez、Latin、Mixed 三种文字系统检查错误。

整体 Accuracy 分别为 82.33% 和 86.67%。Latin 组有 70 条测试评论，其中 14 条带有辱骂标签；LR 漏检 10 条，TiRoBERTa 漏检全部 14 条。高整体分数不能代替分组评估。Latin 正例数量少，需结合错误数量和置信区间解释，不能推广成所有 Latin 评论或用户群体的结论。

已完成权重 1/2/4 的对照，以及固定 600 条训练数据、Latin 比例 10/20/30%、五个配对种子的 15 次实验。多任务 TiRoBERTa 目前仅检查了模型说明，比较实验写在未来研究计划中。

英文 README 提供复现命令；reports 包含 Page 3、Figure 4 说明与 Appendix B 的 Prediction/Causal Inference。素材是 AI 辅助工作稿，须按课程要求记录授权、实际人工修改与核验。
