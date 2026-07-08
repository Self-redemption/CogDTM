# CogDTM

CogDTM is a research codebase for an Event-Cognition Disentangled Jump Dynamic Embedded Topic Model. It trains dynamic topic models with cognition-label evidence, stance jump priors, contextual document encoders, ablation configurations, reevaluation utilities, and publication-style figure scripts.

## Repository Layout

```text
train_ndftm.py                  Main training entrypoint
ndftm_model.py                  Model definition
data.py                         Data loading, tokenization, BoW, label and embedding helpers
evaluate.py                     Topic metrics and topic export helpers
reevaluate_dynamic_topics.py    Dynamic-topic reevaluation and Excel report generation
configure_ablation_experiments.py
summarize_ablation_results.py
configs/                        Dataset and ablation YAML configs
figures/                        Figure generation utilities and scripts
requirements.txt
```

## Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -r requirements.txt
```

Install a CUDA-enabled PyTorch build if you plan to train on GPU.

## Expected Data Inputs

The training pipeline expects a labeled CSV with at least:

- a text column, for example `content` or `tokens_str`
- a continuous time column named `time`
- cognition label columns such as `pred_label`, `pred_labels`, `pred_id`, or related fields used by `data.py`

Typical auxiliary files:

- `label2id.json`
- pretrained word embeddings, for example Chinese `sgns.weibo.bigram-char` or English `crawl-300d-2M.vec`
- stopword lists such as `hit_stopwords.txt` or `english_stopwords.txt`

## Training

Run a full configuration:

```bash
python train_ndftm.py --config configs/train_CHNCI.yaml
```

Other included examples:

```bash
python train_ndftm.py --config configs/train_comment.yaml
python train_ndftm.py --config configs/train_CrisisLexT26.yaml
```

Override any config value from the command line:

```bash
python train_ndftm.py --config configs/train_CHNCI.yaml --device cuda --epochs 100 --out_dir runs/CHNCI/full
```

## Ablation Experiments

Prepared ablation configs live under `configs/ablation_study/<dataset>/`.

```bash
bash configs/ablation_study/CHNCI/run_all.sh
bash configs/ablation_study/CHNCI/evaluate_all.sh
python summarize_ablation_results.py --root runs/ablation_study/CHNCI
```

You can regenerate ablation configs with:

```bash
python configure_ablation_experiments.py --base_config configs/train_CHNCI.yaml --dataset CHNCI
```

## Reevaluation And Figures

Reevaluate a trained checkpoint:

```bash
python reevaluate_dynamic_topics.py \
  --checkpoint runs/CHNCI/full/best_joint.pt \
  --out_dir runs/CHNCI/full/reeval \
  --output runs/CHNCI/full/reeval/dynamic_topic_eval.xlsx
```

Figure scripts read trained artifacts from `runs/` and write generated figures to `figures/_outputs/`, which is ignored:

```bash
bash figures/run_all.sh
```
