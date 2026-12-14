# LittleSentenceClassifier

> [!WARNING]
> Some commit messages are AI generated because I am lazy, others arent. I am sorry about that but it is what it is

Can a small stack of minGRU and Conv1d layers classify sentences well? This project tests that on Hugging Face datasets with two embedding paths: frozen Llama-3.2-1B token embeddings, and a byte-level H-Net that learns its own chunks.

The backbone alternates LIVConv and minGRU blocks. Each block runs a `SandwichResidual` mixer and a SwiGLU feed-forward layer, followed by an attentive pooler and MLP head. Training uses PyTorch Lightning.

- `binary-sentiment` (baseline): frozen Llama-3.2-1B token embeddings, quantized to float16 (about 524 MB) and projected from 2048 to `d_model`.
- `binary-sentiment-hnet` (ablation): no pretrained weights. A byte-level tokenizer feeds H-Net dynamic chunking (Hwang et al., arXiv:2507.07955), which compresses bytes into learned chunks before the backbone.

## Setup

Python 3.13 or newer and [uv](https://docs.astral.sh/uv/) are required. On Linux, dependencies pull CPU-only PyTorch.

```bash
uv sync --extra test
```

## Usage

Train a stage on a Hugging Face dataset:

```bash
uv run scripts/train.py --stage binary-sentiment \
    --dataset SetFit/sst2 --text-column text --label-column label
```

Evaluate a saved checkpoint and optionally write per-example predictions:

```bash
uv run scripts/eval.py \
    --checkpoint lightning_logs/version_12/checkpoints/<checkpoint>.ckpt \
    --dataset SetFit/sst2 --predictions-out predictions.csv
```

Run the test suite and the built-in smoke checks:

```bash
uv run pytest tests/ -q
uv run littlesentenceclassifier
```

`littlesentenceclassifier` checks padding invariance and runs a one-epoch smoke pass for the three original presets. The stages are `binary-sentiment`, `binary-sentiment-hnet`, `six-class`, and `humor-regression`. The train script also accepts `--max-seq-len`, `--batch-size`, `--max-epochs`, `--max-samples`, `--tokenizer-out`, and `--task`.

## Results

All runs below use `SetFit/sst2` (binary sentiment) on a CPU-only 8 GB laptop (Intel i5-8250U), batch size 64, LR finder first, early stopping with patience 4 on `val_loss`, and at most 15 epochs.

### Baseline (`binary-sentiment`)

Real run from 2026-12-13, `lightning_logs/version_12`. Config: `d_model=192`, 8 layers alternating LIVConv and minGRU, dropout 0.20, weight decay 0.02, label smoothing 0.05, `max_seq_len=96`. That is 262M frozen parameters plus 4.9M trainable ones. The LR finder suggested 5.62e-04.

| Metric          | Value                                                                                                             |
| --------------- | ----------------------------------------------------------------------------------------------------------------- |
| Test accuracy   | 0.8270                                                                                                            |
| Test loss       | 0.3868                                                                                                            |
| Best validation | val_loss 0.418, val_acc 0.821 (epoch 6)                                                                           |
| Stopped         | Early stopping at epoch 10 (validation epochs 0 to 10, plus a test-only epoch 11)                                 |
| Checkpoint      | `lightning_logs/version_12/checkpoints/minSentenceClassifier-epoch=06-val_loss=0.418-val_acc=0.821.ckpt` (557 MB) |
| Runtime         | about 56 min total, including about 8 min for the LR finder, roughly 4.5 min per epoch                            |

Validation trajectory (epoch: val_loss / val_acc):

```
0: 0.693/0.509   3: 0.616/0.708   6: 0.418/0.821  best
1: 0.693/0.509   4: 0.439/0.805   7: 0.474/0.799
2: 0.695/0.509   5: 0.431/0.807   8 to 10: 0.51 to 0.56 / 0.79 to 0.81 (overfitting)
```

The result shows the hybrid can learn sentiment signal. It does not show the architecture adds value over a simpler model.

- Test accuracy of 0.827 is well above the 50% majority-class baseline, and it is close to the best validation accuracy of 0.821, so the selected checkpoint does not look like a fluke of the split.
- Fine-tuned transformers reach the low 90s on SST-2 (BERT is about 93%) by updating 110M or more parameters. This run trains 4.9M parameters on top of frozen embeddings, with the backbone learned from scratch on this one small dataset.
- No trivial baseline was run, and that is the main gap. A linear probe or logistic regression on the same frozen Llama embeddings could plausibly reach the low 80s too. The honest claim is that the hybrid can learn the signal; whether it beats a simple classifier is still untested. A probe baseline is needed first.
- Sampling noise matters. The SST-2 test split is about 1.8k examples, roughly plus or minus 1% at this accuracy, so the 0.827 test and 0.821 validation agreement is reassuring but not a tight generalization guarantee.
- Two training details are worth noting. Epochs 0 to 2 sat at the majority-class level (about 0.509) before breaking out at epoch 3, as the projection and backbone needed time to align with the frozen embedding space. After epoch 6 the model overfits, with train accuracy rising from 0.878 to 0.957 while validation loss climbs from 0.418 to 0.556. Early stopping caught it, and checkpoint selection mattered more than the epoch count.
- Three earlier runs of this config appeared stuck near 50% accuracy and loss 0.693 because random initialization overwrote the pretrained Llama embeddings after loading. That is fixed (pretrained loading now runs last) and covered by a regression test. This run is the first one that actually trained on the pretrained embeddings.

### H-Net ablation (`binary-sentiment-hnet`)

This preset replaces the Llama embeddings and tokenizer with a byte-level tokenizer (`ByteTokenizer`, vocab 257) and H-Net dynamic chunking (target ratio 6, 2 encoder layers, ratio-loss alpha 0.03). The block pattern becomes 3 LIVConv to 2 minGRU, repeated twice for 10 layers. Regularization is heavier (dropout 0.35, weight decay 0.05, label smoothing 0.10) to rule out under-regularization as a failure mode. All 6.4M parameters are trainable and no pretrained weights need downloading.

The first attempt (`version_13`) was killed by a server restart at epoch 0, step 19 (train_loss about 0.742, no validation epoch, no checkpoint). The rerun (`version_14`) also failed to leave the majority-class baseline: validation loss stayed near 0.693 and validation accuracy at 0.509 through epochs 0 and 1, and the run was stopped mid-epoch-2 on 2026-12-13. It produced no test metrics and saved only a 0.509-accuracy checkpoint (`minSentenceClassifier-epoch=01-val_loss=0.693-val_acc=0.509.ckpt`).

That failure is separate from the embedding bug described above, since the byte-level path loads no pretrained weights. The chunking ratio loss also rose during training (about 0.79 to 0.87), so the router was not converging toward the target ratio. A completed run and a diagnosis are still outstanding. Any later comparison with the baseline's 0.827 test accuracy should also account for the missing linear-probe baseline, because the difference would not isolate the effect of the byte-level H-Net and the 3:2 block pattern on their own.

### Same-size transformer (prediction, not a run)

No encoder-only transformer has been trained here. The following is a prior for a same-budget (about 4.9M trainable parameters), same-protocol run with frozen Llama embeddings, SST-2, batch 64, seed 42, a per-config LR finder, and patience-4 early stopping. It is not a measured result and should not be cited as evidence.

The expectation is a near tie with a slight transformer lean, roughly 0.83 plus or minus 0.02 test accuracy against the hybrid's 0.827.

| Expected outcome                            | Subjective odds |
| ------------------------------------------- | --------------- |
| Transformer beats 0.827 by at least 1 point | about 60%       |
| Effectively tied (within 1 point)           | about 30%       |
| Transformer more than 1 point worse         | about 10%       |

Self-attention relates arbitrary token pairs, which suits SST-2 negation and contrast, and it is the dominant architecture for this task at every scale. The edge should stay small: frozen, non-contextual token vectors cap what any mixer can do, so both models belong in the low 80s. At the same parameter budget a transformer block costs about 442k parameters (MHA plus a 4x FFN, about 8 to 9 layers) against about 535k for the hybrid block. The hybrid's minGRU spends roughly twice as much on the mixer, giving it more recurrent state per layer. The shared regularization (dropout 0.20, weight decay 0.02, label smoothing 0.05) was also tuned around the hybrid, not a transformer.

Dense matmuls at `max_seq_len=96` should make transformer epochs faster than the minGRU scan's float32 `logcumsumexp` path, but early stopping would turn that into a runtime gain rather than an accuracy gain. A similar breakout and overfit shape is likely, with checkpoint selection mattering more than the mixer. If a future transformer run wins by 2 points or more, that would suggest attention's token-pair bias matters here. A tie or loss would reinforce the point that the hybrid has not been shown to beat simpler baselines.

## Project layout

- `src/littlesentenceclassifier/config.py`: dataclasses and stage presets.
- `src/littlesentenceclassifier/models/components/`: LIVConv, minGRU, SwiGLU FFN, RMSNorm, backbone, and H-Net chunking.
- `src/littlesentenceclassifier/models/`: classifier and head.
- `src/littlesentenceclassifier/data.py`: tokenizers and Hugging Face dataloaders.
- `src/littlesentenceclassifier/training.py`: Lightning training pipeline.
- `scripts/train.py`, `scripts/eval.py`, `src/littlesentenceclassifier/cli.py`: entry points.
- `tests/`: component, model, and data tests.
- `lightning_logs/`: per-run metrics, hyperparameters, and checkpoints.

See `LICENSE` for licensing.

## References

These papers cover the architectural ideas and standard components used in `models/components/` and `models/`.

```bibtex
@article{thomas2024star,
  title={STAR: Synthesis of Tailored Architectures},
  author={Thomas, Armin W. and Parnichkun, Rom and Amini, Alexander and Massaroli, Stefano and Poli, Michael},
  journal={arXiv preprint arXiv:2411.17800},
  year={2024}
}

@article{amini2025lfm2,
  title={LFM2 Technical Report},
  author={Amini, Alexander and others},
  journal={arXiv preprint arXiv:2511.23404},
  year={2025}
}

@article{feng2024werernns,
  title={Were RNNs All We Needed?},
  author={Feng, Leo and Tung, Frederick and Ahmed, Mohamed Osama and Bengio, Yoshua and Hajimirsadeghi, Hossein},
  journal={arXiv preprint arXiv:2410.01201},
  year={2024}
}

@article{hwang2025hnet,
  title={Dynamic Chunking for End-to-End Hierarchical Sequence Modeling},
  author={Hwang, Sukjun and Wang, Brandon and Gu, Albert},
  journal={arXiv preprint arXiv:2507.07955},
  year={2025}
}

@article{agarwal2026lfm3,
  title={LFM3 Technical Report},
  author={Agarwal, Mayank and others},
  journal={arXiv preprint arXiv:2612.00514},
  year={2026}
}

@article{ding2021cogview,
  title={CogView: Mastering Text-to-Image Generation via Transformers},
  author={Ding, Ming and Yang, Zhuoyi and Hong, Wenyi and Zheng, Wendi and Zhou, Chang and Yin, Da and Lin, Junyang and Zou, Xu and Shao, Zhou and Yang, Hongxia and Tang, Jie},
  journal={arXiv preprint arXiv:2105.13290},
  year={2021}
}

@article{shazeer2020swiglu,
  title={GLU Variants Improve Transformer},
  author={Shazeer, Noam},
  journal={arXiv preprint arXiv:2002.05202},
  year={2020}
}

@article{zhang2019rmsnorm,
  title={Root Mean Square Layer Normalization},
  author={Zhang, Biao and Sennrich, Rico},
  journal={arXiv preprint arXiv:1910.07467},
  year={2019}
}

@article{vaswani2017attention,
  title={Attention Is All You Need},
  author={Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N. and Kaiser, Lukasz and Polosukhin, Illia},
  journal={arXiv preprint arXiv:1706.03762},
  year={2017}
}

@article{loshchilov2017adamw,
  title={Decoupled Weight Decay Regularization},
  author={Loshchilov, Ilya and Hutter, Frank},
  journal={arXiv preprint arXiv:1711.05101},
  year={2017}
}

@article{loshchilov2016sgdr,
  title={SGDR: Stochastic Gradient Descent with Warm Restarts},
  author={Loshchilov, Ilya and Hutter, Frank},
  journal={arXiv preprint arXiv:1608.03983},
  year={2016}
}

@article{szegedy2015inception,
  title={Rethinking the Inception Architecture for Computer Vision},
  author={Szegedy, Christian and Vanhoucke, Vincent and Ioffe, Sergey and Shlens, Jonathon and Wojna, Zbigniew},
  journal={arXiv preprint arXiv:1512.00567},
  year={2015}
}
```
