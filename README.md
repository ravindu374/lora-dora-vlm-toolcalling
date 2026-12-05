# EN4554 Assignment 1: LoRA Fine-Tuning for Vision-Language Models and Tool-Calling Agents

**Course:** EN4554 Deep Learning for Vision
**Authors:** Lakshan R.G.R · Manujaya U.G.P

This repository holds the two Colab notebooks for Assignment 1. Both run end to end on a **free Google Colab T4 GPU** with a fixed seed.

| Part | Question | Notebook | Open |
|---|---|---|---|
| 1 | Does DoRA's magnitude–direction claim transfer to a vision encoder? | [`Part1_DoRA_SmolVLM_TextVQA.ipynb`](Part1_DoRA_SmolVLM_TextVQA.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1bygJCz6S3YRyBq8S2ilUMuhldEKo9hkz?usp=sharing) |
| 2 | Can LoRA teach a 0.5B LLM to call tools, and when not to? | [`Part2_LoRA_ToolCalling_Qwen.ipynb`](Part2_LoRA_ToolCalling_Qwen.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1UofArYAI9fvKCgbDqAJQmmEUxkcPGqta?usp=sharing) |

---

## Part 1: DoRA vs. LoRA on SmolVLM-256M for TextVQA

### Claim tested
DoRA ([Liu et al., 2024](https://arxiv.org/abs/2402.09353)) splits each weight into a **magnitude** vector and a **direction** matrix. In the paper's weight-decomposition analysis, the change in magnitude (ΔM) and the change in direction (ΔD) have a negative correlation for full fine-tuning (−0.62) and for DoRA (−0.31), and a positive one for LoRA (+0.83). The paper's adapters sat only in the language model of VL-BART. We test whether the same pattern appears when the adapters are also placed in the **ViT image encoder** of a VLM.

**Hypotheses** (Pearson r between ΔM and ΔD over layers × checkpoints):
- **H1:** full fine-tuning (FT) gives a negative correlation.
- **H2:** LoRA gives a positive correlation.
- **H3:** DoRA gives a negative correlation, closer to FT's than LoRA's is.
- **H4:** DoRA is at least as accurate as LoRA, and its lead grows as the rank drops from 16 to 4.

### Setup
| | |
|---|---|
| Model | [SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct): SigLIP vision encoder + SmolLM2 language model, 256.5M parameters |
| Dataset | [TextVQA](https://huggingface.co/datasets/lmms-lab/textvqa): 2,000 training questions (train shards 0–1), 1,000 evaluation questions (validation shard 0), no image overlap |
| Adapted layers | `q_proj` and `v_proj` in every attention layer of both towers (24 vision + 60 language matrices) |
| Methods | FT (lr 1e-5); LoRA and DoRA at r = 16 and r = 4 (α = 2r, dropout 0.05, lr 2e-4) |
| Training | 1 epoch (250 steps), effective batch 8, AdamW, fp16 autocast, seed 42 |
| Claim metric | ΔM and ΔD of every adapted matrix at 25/50/75/100% of training |

### Results: TextVQA accuracy (1,000 validation questions)
| Run | Trainable params | VQA accuracy (%) [95% CI] | Gain vs. zero-shot (pp) |
|---|---|---|---|
| Zero-shot (baseline) | 0 | 45.4 [42.5, 48.6] | – |
| Full fine-tuning | 256.5M (100%) | **54.2** [51.1, 57.3] | +8.8 |
| LoRA r=16 | 1.51M (0.59%) | 52.2 [49.1, 55.1] | +6.8 |
| DoRA r=16 | 1.55M (0.61%) | 51.6 [48.6, 54.7] | +6.2 |
| LoRA r=4 | 0.38M (0.15%) | 50.4 [47.4, 53.5] | +5.0 |
| DoRA r=4 | 0.42M (0.16%) | 50.5 [47.5, 53.6] | +5.1 |

### Results: ΔM–ΔD correlation (expected signs: FT −, LoRA +, DoRA −)
| Tower | Matrix | FT | LoRA r=16 | DoRA r=16 | LoRA r=4 | DoRA r=4 |
|---|---|---|---|---|---|---|
| Vision | `q_proj` | +0.08 | +0.92 | +0.88 | +0.89 | +0.77 |
| Vision | `v_proj` | +0.88 | +0.71 | +0.72 | +0.80 | +0.77 |
| Language | `q_proj` | −0.10 | +0.31 | +0.55 | +0.21 | +0.41 |
| Language | `v_proj` | +0.14 | +0.21 | +0.25 | +0.24 | +0.47 |
| *Paper (VL-BART `q_proj`)* | | *−0.62* | *+0.83* | *−0.31* | *+0.83* | *−0.31* |

### Findings
- **H2 holds.** LoRA's positive coupling of ΔM and ΔD carries over to the vision encoder.
- **H3 is rejected.** DoRA's correlation is positive everywhere. Its magnitude vector does move (3–5× LoRA's ΔM per unit of ΔD), but it moves *with* the direction, not against it.
- **H1 holds only partly.** Within each checkpoint, FT's vision `q_proj` gives r = −0.64, close to the paper's −0.62. Pooled over checkpoints, this is hidden because ΔM and ΔD both grow during training.
- **H4 is not supported.** DoRA and LoRA are statistically tied at both ranks, and DoRA trains about 24% slower.
- **Bonus (vision only):** applying the same decomposition to individual ViT patch tokens shows that FT changes the tokens most and most evenly. The adapters' largest changes land on a few fixed patches rather than on the scene text.

---

## Part 2: LoRA Fine-Tuning Qwen2.5-0.5B for Tool Calling

### Setup
| | |
|---|---|
| Model | [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (494M parameters) |
| Agent loop | Generate → parse and schema-check the `<tool_call>` → execute → feed the result back; stop at a plain-text answer or after 4 model turns |
| Tools | `calculator`, `convert_units`, `get_weather` (made-up forecasts), `get_price` (made-up campus-shop prices in LKR) |
| Training data | 800 template-generated conversations: 620 need a tool (160 of them two-tool chains), 180 need none |
| Test data | 100 held-out requests (76 tool, 24 no-tool) with different phrasings, plus 10 cities and 8 items never seen in training |
| LoRA | r = 16, α = 32, dropout 0.05 on all attention and MLP projections (8.8M trainable, 1.78%); loss on assistant turns only; 2 epochs, lr 2e-4 |
| Training cost | 4.5 min, 9.1 GB peak memory on a T4 |

### Results (same 100 test requests)
| Metric (n) | Baseline | Baseline + better prompt | **LoRA** |
|---|---|---|---|
| Call validity (76) | 99% | 97% | **100%** |
| Call accuracy (76) | 63% | 64% | **82%** |
| Abstention (24) | 42% | 33% | **100%** |
| Task success (100) | 65% | 64% | **84%** |
| Two-tool chains completed (16) | 0% | 0% | **88%** |

LoRA's gains over the baseline in call accuracy, abstention and task success are significant (exact McNemar test, p ≤ 0.009).

### Failure analysis
- **Fixed by LoRA (31 of 43 baseline failures):** all unnecessary tool calls and unfinished chains, most wrong-tool errors.
- **Not fixed (12):** calculator arguments for new phrasings, such as dropped brackets, and some factual questions LoRA now answers directly but wrongly.
- **Introduced (8):** LoRA over-applies the trained price → calculator chain, adding redundant calls like `calculator("410 * 1")`.
- **Would a better prompt be enough?** No. Five rules plus three worked examples left task success unchanged (64%) and completed no chains. The prompt did fix calculator formatting, but deciding *when* to call a tool and chaining calls needed the weight update.

---

## How to reproduce
1. Click an **Open in Colab** badge above.
2. **Runtime → Change runtime type → T4 GPU**.
3. **Runtime → Run all**. When Google Drive asks for access, allow it: results and adapters are saved to `MyDrive/EN4554_A1/`, so after a disconnect, running all cells again resumes instead of retraining.

Part 2 takes about 35 minutes on a free T4. Part 1 trains five models (FT plus four adapters) at about 15–20 minutes each, plus evaluation. The notebooks install their own pinned library versions (they were run with transformers 4.57 and peft 0.17).

## References
- S.-Y. Liu et al. *DoRA: Weight-Decomposed Low-Rank Adaptation.* ICML 2024. [arXiv:2402.09353](https://arxiv.org/abs/2402.09353)
- E. J. Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- A. Singh et al. *Towards VQA Models That Can Read.* CVPR 2019.
- Qwen Team. *Qwen2.5 Technical Report.* [arXiv:2412.15115](https://arxiv.org/abs/2412.15115)
