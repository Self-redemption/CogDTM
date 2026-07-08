#!/usr/bin/env bash
set -euo pipefail

echo '[Eval] full_reference'
python 'reevaluate_dynamic_topics.py' --checkpoint 'runs/ablation_study/CrisisLexT26/full_reference/best_joint.pt' --out_dir 'runs/ablation_study/CrisisLexT26/full_reference/reeval' --output 'runs/ablation_study/CrisisLexT26/full_reference/reeval/dynamic_topic_eval.xlsx' --skip_downstream

echo '[Eval] ablation_gaussian_prior'
python 'reevaluate_dynamic_topics.py' --checkpoint 'runs/ablation_study/CrisisLexT26/ablation_gaussian_prior/best_joint.pt' --out_dir 'runs/ablation_study/CrisisLexT26/ablation_gaussian_prior/reeval' --output 'runs/ablation_study/CrisisLexT26/ablation_gaussian_prior/reeval/dynamic_topic_eval.xlsx' --skip_downstream

echo '[Eval] ablation_label_only_evidence'
python 'reevaluate_dynamic_topics.py' --checkpoint 'runs/ablation_study/CrisisLexT26/ablation_label_only_evidence/best_joint.pt' --out_dir 'runs/ablation_study/CrisisLexT26/ablation_label_only_evidence/reeval' --output 'runs/ablation_study/CrisisLexT26/ablation_label_only_evidence/reeval/dynamic_topic_eval.xlsx' --skip_downstream

echo '[Eval] ablation_direct_word_distribution'
python 'reevaluate_dynamic_topics.py' --checkpoint 'runs/ablation_study/CrisisLexT26/ablation_direct_word_distribution/best_joint.pt' --out_dir 'runs/ablation_study/CrisisLexT26/ablation_direct_word_distribution/reeval' --output 'runs/ablation_study/CrisisLexT26/ablation_direct_word_distribution/reeval/dynamic_topic_eval.xlsx' --skip_downstream

echo '[Eval] ablation_direct_word_distribution_residual'
python 'reevaluate_dynamic_topics.py' --checkpoint 'runs/ablation_study/CrisisLexT26/ablation_direct_word_distribution_residual/best_joint.pt' --out_dir 'runs/ablation_study/CrisisLexT26/ablation_direct_word_distribution_residual/reeval' --output 'runs/ablation_study/CrisisLexT26/ablation_direct_word_distribution_residual/reeval/dynamic_topic_eval.xlsx' --skip_downstream

echo '[Eval] ablation_fusion_project_add'
python 'reevaluate_dynamic_topics.py' --checkpoint 'runs/ablation_study/CrisisLexT26/ablation_fusion_project_add/best_joint.pt' --out_dir 'runs/ablation_study/CrisisLexT26/ablation_fusion_project_add/reeval' --output 'runs/ablation_study/CrisisLexT26/ablation_fusion_project_add/reeval/dynamic_topic_eval.xlsx' --skip_downstream

echo '[Eval] ablation_fusion_gated'
python 'reevaluate_dynamic_topics.py' --checkpoint 'runs/ablation_study/CrisisLexT26/ablation_fusion_gated/best_joint.pt' --out_dir 'runs/ablation_study/CrisisLexT26/ablation_fusion_gated/reeval' --output 'runs/ablation_study/CrisisLexT26/ablation_fusion_gated/reeval/dynamic_topic_eval.xlsx' --skip_downstream

echo '[Eval] ablation_fusion_film'
python 'reevaluate_dynamic_topics.py' --checkpoint 'runs/ablation_study/CrisisLexT26/ablation_fusion_film/best_joint.pt' --out_dir 'runs/ablation_study/CrisisLexT26/ablation_fusion_film/reeval' --output 'runs/ablation_study/CrisisLexT26/ablation_fusion_film/reeval/dynamic_topic_eval.xlsx' --skip_downstream

echo '[Eval] ablation_fusion_word_only'
python 'reevaluate_dynamic_topics.py' --checkpoint 'runs/ablation_study/CrisisLexT26/ablation_fusion_word_only/best_joint.pt' --out_dir 'runs/ablation_study/CrisisLexT26/ablation_fusion_word_only/reeval' --output 'runs/ablation_study/CrisisLexT26/ablation_fusion_word_only/reeval/dynamic_topic_eval.xlsx' --skip_downstream

echo '[Eval] ablation_fusion_cognition_only'
python 'reevaluate_dynamic_topics.py' --checkpoint 'runs/ablation_study/CrisisLexT26/ablation_fusion_cognition_only/best_joint.pt' --out_dir 'runs/ablation_study/CrisisLexT26/ablation_fusion_cognition_only/reeval' --output 'runs/ablation_study/CrisisLexT26/ablation_fusion_cognition_only/reeval/dynamic_topic_eval.xlsx' --skip_downstream

echo '[Eval] ablation_no_label_drift_driver'
python 'reevaluate_dynamic_topics.py' --checkpoint 'runs/ablation_study/CrisisLexT26/ablation_no_label_drift_driver/best_joint.pt' --out_dir 'runs/ablation_study/CrisisLexT26/ablation_no_label_drift_driver/reeval' --output 'runs/ablation_study/CrisisLexT26/ablation_no_label_drift_driver/reeval/dynamic_topic_eval.xlsx' --skip_downstream

echo '[Eval] ablation_no_residual_projection'
python 'reevaluate_dynamic_topics.py' --checkpoint 'runs/ablation_study/CrisisLexT26/ablation_no_residual_projection/best_joint.pt' --out_dir 'runs/ablation_study/CrisisLexT26/ablation_no_residual_projection/reeval' --output 'runs/ablation_study/CrisisLexT26/ablation_no_residual_projection/reeval/dynamic_topic_eval.xlsx' --skip_downstream

echo '[Eval] ablation_no_doc_residual'
python 'reevaluate_dynamic_topics.py' --checkpoint 'runs/ablation_study/CrisisLexT26/ablation_no_doc_residual/best_joint.pt' --out_dir 'runs/ablation_study/CrisisLexT26/ablation_no_doc_residual/reeval' --output 'runs/ablation_study/CrisisLexT26/ablation_no_doc_residual/reeval/dynamic_topic_eval.xlsx' --skip_downstream

echo '[Eval] negative_control_shuffle_labels'
python 'reevaluate_dynamic_topics.py' --checkpoint 'runs/ablation_study/CrisisLexT26/negative_control_shuffle_labels/best_joint.pt' --out_dir 'runs/ablation_study/CrisisLexT26/negative_control_shuffle_labels/reeval' --output 'runs/ablation_study/CrisisLexT26/negative_control_shuffle_labels/reeval/dynamic_topic_eval.xlsx' --skip_downstream

echo '[Eval] negative_control_random_labels'
python 'reevaluate_dynamic_topics.py' --checkpoint 'runs/ablation_study/CrisisLexT26/negative_control_random_labels/best_joint.pt' --out_dir 'runs/ablation_study/CrisisLexT26/negative_control_random_labels/reeval' --output 'runs/ablation_study/CrisisLexT26/negative_control_random_labels/reeval/dynamic_topic_eval.xlsx' --skip_downstream

echo '[Eval] probe_lowrank_024'
python 'reevaluate_dynamic_topics.py' --checkpoint 'runs/ablation_study/CrisisLexT26/probe_lowrank_024/best_joint.pt' --out_dir 'runs/ablation_study/CrisisLexT26/probe_lowrank_024/reeval' --output 'runs/ablation_study/CrisisLexT26/probe_lowrank_024/reeval/dynamic_topic_eval.xlsx' --skip_downstream

echo '[Eval] probe_lowrank_048'
python 'reevaluate_dynamic_topics.py' --checkpoint 'runs/ablation_study/CrisisLexT26/probe_lowrank_048/best_joint.pt' --out_dir 'runs/ablation_study/CrisisLexT26/probe_lowrank_048/reeval' --output 'runs/ablation_study/CrisisLexT26/probe_lowrank_048/reeval/dynamic_topic_eval.xlsx' --skip_downstream

echo '[Eval] probe_lowrank_096'
python 'reevaluate_dynamic_topics.py' --checkpoint 'runs/ablation_study/CrisisLexT26/probe_lowrank_096/best_joint.pt' --out_dir 'runs/ablation_study/CrisisLexT26/probe_lowrank_096/reeval' --output 'runs/ablation_study/CrisisLexT26/probe_lowrank_096/reeval/dynamic_topic_eval.xlsx' --skip_downstream

echo '[Eval] probe_lowrank_192'
python 'reevaluate_dynamic_topics.py' --checkpoint 'runs/ablation_study/CrisisLexT26/probe_lowrank_192/best_joint.pt' --out_dir 'runs/ablation_study/CrisisLexT26/probe_lowrank_192/reeval' --output 'runs/ablation_study/CrisisLexT26/probe_lowrank_192/reeval/dynamic_topic_eval.xlsx' --skip_downstream

echo '[Eval] probe_lowrank_300'
python 'reevaluate_dynamic_topics.py' --checkpoint 'runs/ablation_study/CrisisLexT26/probe_lowrank_300/best_joint.pt' --out_dir 'runs/ablation_study/CrisisLexT26/probe_lowrank_300/reeval' --output 'runs/ablation_study/CrisisLexT26/probe_lowrank_300/reeval/dynamic_topic_eval.xlsx' --skip_downstream
