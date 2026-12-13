# Image Captioning with Visual Attention — *Show, Attend and Tell* Reproduction

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-GPU-20BEFF?logo=kaggle&logoColor=white)

> **Team project** · Deep Learning · ESPRIT · 2026

A from-scratch PyTorch reproduction of **Xu et al. (2015), *Show, Attend and Tell***, with both **soft** (deterministic) and **hard** (stochastic, REINFORCE-trained) attention, on **three benchmarks: Flickr8k, Flickr30k and MS COCO**. It is extended with a reproduction of **Liu & Brailsford (2023)**, which analyses the model's typical errors and tests an error-correction framework.

---

## 🏗️ Architecture

```
Image ──► VGG (pretrained, frozen, conv features before the last max-pool)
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

**Paper details implemented:** tanh-initialised LSTM states from the mean annotation, gating scalar β, deep output layer (Eq. 2), doubly stochastic attention regularisation, length-grouped mini-batches, early stopping on BLEU-4.
**Hard attention:** 50/50 mix of soft and sampled attention per image, moving-average reward baseline, entropy regularisation, CE warm-up then a gradual REINFORCE ramp.
**Encoder:** VGG16 for Flickr8k; VGG19 (as in the paper) for Flickr30k and MS COCO.

---

## 📊 Results (beam size 5)

**BLEU-4**

| Dataset | Soft attention | Paper (soft) | Hard attention | Paper (hard) |
|---|---|---|---|---|
| Flickr8k | 0.192 | 0.195 | 0.183 | 0.213 |
| **Flickr30k** | **0.202** | 0.191 | 0.186 | 0.199 |
| **MS COCO** | **0.230** | 0.243 | — | 0.250 |

**Full test-set metrics — Flickr30k and MS COCO**

| Model | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR |
|---|---|---|---|---|---|
| Flickr30k — soft | 0.619 | 0.423 | 0.292 | **0.202** | 0.171 |
| Flickr30k — hard | 0.635 | 0.429 | 0.287 | 0.186 | 0.153 |
| MS COCO — soft | 0.620 | 0.445 | 0.317 | **0.230** | — |

- On **Flickr30k**, soft attention slightly **exceeds** the paper's BLEU-4 (0.202 vs 0.191); on Flickr8k it comes within 0.003.
- Hard attention is harder to train (high-variance REINFORCE gradients) and stays a little below the paper.
- **Evaluation protocol:** `pycocoevalcap`, beam size 5. Flickr30k and COCO scores are on the **test split, without brevity penalty**. Flickr8k scores are on the validation split used for early stopping. BLEU without brevity penalty is not directly comparable with standard BLEU.

### Extension — Liu & Brailsford (2023): error analysis & correction

| Experiment | Our result | Liu 2023 |
|---|---|---|
| Automatic noun/verb error detection (1,000 Flickr8k test captions) | Top wrong verbs: *stand, walk, jump, run* | *stand, jump, run* |
| Typed-dependency captions: vocabulary growth | 7,594 → 87,277 tokens (**×11.5**) | ×11.2 |
| SAT retrained on typed-dependency captions | BLEU-4 drops to **0.063**; frequent tokens such as `det-shirt-a` repeat | Same conclusion: the model is driven by word frequency |
| Correction framework (VGG19 + YOLOv8 + GPT-2 scoring) | Often replaces correct words with wrong labels (e.g. *woods → Rhodesian Ridgeback*) | Limited gains |

![Incorrect nouns and verbs](figures/incorrect_nouns_verbs.png)

The reproduction confirms Liu's main finding: the attention model's errors are largely **frequency-driven** (`dog`, `man`, `stand` are over-predicted). Simple label-substitution correction is fragile, because classifier labels such as ImageNet breeds do not map cleanly onto caption vocabulary.

---

## 📁 Notebooks

| Dataset | Feature extraction | Soft attention | Hard attention |
|---|---|---|---|
| Flickr8k | [01](notebooks/flickr8k/01_feature_extraction.ipynb) | [02](notebooks/flickr8k/02_soft_attention.ipynb) | [03](notebooks/flickr8k/03_hard_attention_reinforce.ipynb) |
| Flickr30k | [01](notebooks/flickr30k/01_feature_extraction.ipynb) | [02](notebooks/flickr30k/02_soft_attention.ipynb) | [03](notebooks/flickr30k/03_hard_attention_reinforce.ipynb) |
| MS COCO | [01](notebooks/coco/01_feature_extraction.ipynb) | [02](notebooks/coco/02_soft_attention.ipynb) | — |

**Liu 2023 extension:** [`notebooks/liu2023/liu2023_error_analysis.ipynb`](notebooks/liu2023/liu2023_error_analysis.ipynb), built on the Flickr8k soft-attention model.

---

## 🚀 Reproduce

The notebooks were run on **Kaggle (GPU)**; the COCO model was trained locally.

1. Run the dataset's feature-extraction notebook (01). It saves the 196×512 features and the vocabulary.
2. Upload these files as a Kaggle dataset and update the feature / vocabulary paths at the top of notebooks 02–03.
3. Train with notebooks 02 (soft) and 03 (hard). They save the best checkpoint by validation BLEU-4.
4. The Liu 2023 notebook loads the Flickr8k soft-attention checkpoint (update `SOFT_MODEL_PATH`).

```bash
pip install -r requirements.txt
```

Extracted features (several GB) and checkpoints (~51 MB each) are not stored in this repository.

---

## 👥 Team

**Lina Ben Abdallah**, **Malak Zaalouni**, **Eya Latiri**, **Asma Gueza**, **Eya Lajimi**, **Rania Belhassine**

## 📚 References

- K. Xu et al., *Show, Attend and Tell: Neural Image Caption Generation with Visual Attention*, ICML 2015.
- H. Liu & T. Brailsford, *Reproducing "Show, Attend and Tell: Neural Image Caption Generation with Visual Attention"*, Journal of Physics: Conference Series 2589(1), 012012, 2023. [doi:10.1088/1742-6596/2589/1/012012](https://doi.org/10.1088/1742-6596/2589/1/012012)
- Datasets: Flickr8k (Hodosh et al., 2013), Flickr30k (Young et al., 2014), MS COCO (Lin et al., 2014).
