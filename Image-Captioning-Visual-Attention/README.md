# Image Captioning with Visual Attention — *Show, Attend and Tell* Reproduction

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-GPU-20BEFF?logo=kaggle&logoColor=white)

> **Team project** · Deep Learning · ESPRIT · 2026

A from-scratch PyTorch reproduction of **Xu et al. (2015), *Show, Attend and Tell***, with both **soft** (deterministic) and **hard** (stochastic, REINFORCE-trained) attention on **Flickr8k**. It is extended with a reproduction of **Liu & Brailsford (2023)**, which analyses the model's typical errors and tests an error-correction framework.

---

## 🏗️ Architecture

```
Image ──► VGG16 (pretrained, frozen, cut before the 4th max-pool)
              │  14 × 14 × 512 feature map → 196 annotation vectors
              ▼
        Attention MLP  ──►  α_t over 196 locations
              │                 soft: weighted sum (expectation)
              │                 hard: sampled location (REINFORCE)
              ▼
        gating scalar β · context ẑ_t
              ▼
        LSTM decoder ──► deep output layer  Lo(E·y_{t-1} + Lh·h_t + Lz·ẑ_t)
              ▼
        beam search (k = 5) ──► caption
```

**Paper details implemented:** tanh-initialised LSTM states from the mean annotation, gating scalar β, deep output layer (Eq. 2), doubly stochastic attention regularisation, RMSProp, length-grouped mini-batches, early stopping on BLEU-4.
**Hard attention:** 50/50 mix of soft and sampled attention per image, moving-average reward baseline, entropy regularisation, CE warm-up then a gradual REINFORCE ramp.

---

## 📊 Results (Flickr8k, beam size 5)

| Model | BLEU-1 | BLEU-2 | BLEU-3 | **BLEU-4** | METEOR | Paper BLEU-4 |
|---|---|---|---|---|---|---|
| **Soft attention** | 0.616 | 0.425 | 0.289 | **0.192** | 0.183 | 0.195 |
| **Hard attention (REINFORCE)** | 0.609 | 0.416 | 0.278 | **0.183** | 0.182 | 0.213 |

- Soft attention comes within **0.003 BLEU-4** of the original paper.
- Hard attention is harder to train: high-variance REINFORCE gradients, so it stays below the paper's figure.
- Scores are computed with `pycocoevalcap` on the validation split used for early stopping.

### Extension — Liu & Brailsford (2023): error analysis & correction

| Experiment | Our result | Liu 2023 |
|---|---|---|
| Automatic noun/verb error detection (1,000 test captions) | Top wrong verbs: *stand, walk, jump, run* | *stand, jump, run* |
| Typed-dependency captions: vocabulary growth | 7,594 → 87,277 tokens (**×11.5**) | ×11.2 |
| SAT retrained on typed-dependency captions | BLEU-4 drops to **0.063**; frequent tokens such as `det-shirt-a` repeat | Same conclusion: the model is driven by word frequency |
| Correction framework (VGG19 + YOLOv8 + GPT-2 scoring) | Often replaces correct words with wrong labels (e.g. *woods → Rhodesian Ridgeback*) | Limited gains |

![Incorrect nouns and verbs](figures/incorrect_nouns_verbs.png)

The reproduction confirms Liu's main finding: the attention model's errors are largely **frequency-driven** (`dog`, `man`, `stand` are over-predicted). Simple label-substitution correction is fragile, because classifier labels such as ImageNet breeds do not map cleanly onto caption vocabulary.

---

## 📁 Notebooks

| # | Notebook | Content |
|---|---|---|
| 1 | [`01_feature_extraction_flickr8k.ipynb`](notebooks/01_feature_extraction_flickr8k.ipynb) | Flickr8k loading, caption cleaning, vocabulary (train split only), VGG16 feature extraction |
| 2 | [`02_soft_attention_training.ipynb`](notebooks/02_soft_attention_training.ipynb) | Soft-attention decoder, doubly stochastic loss, training, beam-search evaluation |
| 3 | [`03_hard_attention_reinforce.ipynb`](notebooks/03_hard_attention_reinforce.ipynb) | Hard attention trained with REINFORCE (baseline, entropy term, warm-up/ramp) |
| 4 | [`04_liu2023_error_analysis.ipynb`](notebooks/04_liu2023_error_analysis.ipynb) | Liu 2023: error analysis, correction framework, typed-dependency retraining |

---

## 🚀 Reproduce

The notebooks were run on **Kaggle (GPU)**, in order 1 → 4.

1. Run notebook 1: it downloads Flickr8k from Hugging Face (`jxie/flickr8k`) and saves `flickr8k_features.npy` and `vocab.pkl`.
2. Upload these files as a Kaggle dataset and update `FEATURES_PATH` / `VOCAB_PATH` at the top of notebooks 2–4.
3. Run notebooks 2 and 3 to train. They save `best_model.pt` and `best_hard_model.pt`.
4. Notebook 4 loads the soft-attention `best_model.pt` (update `SOFT_MODEL_PATH`).

```bash
pip install -r requirements.txt
```

Extracted features (~GBs) and checkpoints (~51 MB each) are not stored in this repository.

---

## 👥 Team

**Lina Ben Abdallah**, **Malak Zaalouni**, **Eya Latiri**, **Asma Gueza**, **Eya Lajimi**, **Rania Belhassine**

## 📚 References

- K. Xu et al., *Show, Attend and Tell: Neural Image Caption Generation with Visual Attention*, ICML 2015.
- Liu & Brailsford (2023) — *- H. Liu & T. Brailsford, *Reproducing "Show, Attend and Tell: Neural Image Caption Generation with Visual Attention"*, Journal of Physics: Conference Series 2589(1), 012012, 2023. [doi:10.1088/1742-6596/2589/1/012012](https://doi.org/10.1088/1742-6596/2589/1/012012)*.
- Flickr8k dataset (Hodosh et al., 2013), via Hugging Face `jxie/flickr8k`.
