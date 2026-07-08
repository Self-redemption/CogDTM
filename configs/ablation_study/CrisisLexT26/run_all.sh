#!/usr/bin/env bash
set -euo pipefail

echo '[Train] full_reference'
python 'train_ndftm.py' --config 'configs/ablation_study/CrisisLexT26/full_reference.yaml'

echo '[Train] ablation_gaussian_prior'
python 'train_ndftm.py' --config 'configs/ablation_study/CrisisLexT26/ablation_gaussian_prior.yaml'

echo '[Train] ablation_label_only_evidence'
python 'train_ndftm.py' --config 'configs/ablation_study/CrisisLexT26/ablation_label_only_evidence.yaml'

echo '[Train] ablation_direct_word_distribution'
python 'train_ndftm.py' --config 'configs/ablation_study/CrisisLexT26/ablation_direct_word_distribution.yaml'

echo '[Train] ablation_direct_word_distribution_residual'
python 'train_ndftm.py' --config 'configs/ablation_study/CrisisLexT26/ablation_direct_word_distribution_residual.yaml'

echo '[Train] ablation_fusion_project_add'
python 'train_ndftm.py' --config 'configs/ablation_study/CrisisLexT26/ablation_fusion_project_add.yaml'

echo '[Train] ablation_fusion_gated'
python 'train_ndftm.py' --config 'configs/ablation_study/CrisisLexT26/ablation_fusion_gated.yaml'

echo '[Train] ablation_fusion_film'
python 'train_ndftm.py' --config 'configs/ablation_study/CrisisLexT26/ablation_fusion_film.yaml'

echo '[Train] ablation_fusion_word_only'
python 'train_ndftm.py' --config 'configs/ablation_study/CrisisLexT26/ablation_fusion_word_only.yaml'

echo '[Train] ablation_fusion_cognition_only'
python 'train_ndftm.py' --config 'configs/ablation_study/CrisisLexT26/ablation_fusion_cognition_only.yaml'

echo '[Train] ablation_no_label_drift_driver'
python 'train_ndftm.py' --config 'configs/ablation_study/CrisisLexT26/ablation_no_label_drift_driver.yaml'

echo '[Train] ablation_no_residual_projection'
python 'train_ndftm.py' --config 'configs/ablation_study/CrisisLexT26/ablation_no_residual_projection.yaml'

echo '[Train] ablation_no_doc_residual'
python 'train_ndftm.py' --config 'configs/ablation_study/CrisisLexT26/ablation_no_doc_residual.yaml'

echo '[Train] negative_control_shuffle_labels'
python 'train_ndftm.py' --config 'configs/ablation_study/CrisisLexT26/negative_control_shuffle_labels.yaml'

echo '[Train] negative_control_random_labels'
python 'train_ndftm.py' --config 'configs/ablation_study/CrisisLexT26/negative_control_random_labels.yaml'

echo '[Train] probe_lowrank_024'
python 'train_ndftm.py' --config 'configs/ablation_study/CrisisLexT26/probe_lowrank_024.yaml'

echo '[Train] probe_lowrank_048'
python 'train_ndftm.py' --config 'configs/ablation_study/CrisisLexT26/probe_lowrank_048.yaml'

echo '[Train] probe_lowrank_096'
python 'train_ndftm.py' --config 'configs/ablation_study/CrisisLexT26/probe_lowrank_096.yaml'

echo '[Train] probe_lowrank_192'
python 'train_ndftm.py' --config 'configs/ablation_study/CrisisLexT26/probe_lowrank_192.yaml'

echo '[Train] probe_lowrank_300'
python 'train_ndftm.py' --config 'configs/ablation_study/CrisisLexT26/probe_lowrank_300.yaml'
