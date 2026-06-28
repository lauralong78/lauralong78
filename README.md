<h1 align="center">Meng Feo</h1>

<p align="center">
  Graduate student in <b>Wuhan, China</b> · speech &amp; spoken-language foundation models<br/>
  Open-source, reproducible, offline-by-default research tooling
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white" alt="NumPy"/>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/focus-speech%20%26%20SLU-5A4FCF" alt="Focus: speech & SLU"/>
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT"/>
</p>

---

## About

I work on **speech and spoken-language foundation models**, along three threads:
**self-supervised representation learning**, **neural text-to-speech**, and
**connecting speech encoders to large language models**. My code leans toward
small, readable implementations with the moving parts exposed, a dependency-light
core (NumPy), and CI that runs anywhere. The goal is research tooling that is easy
to read, easy to reproduce, and works offline by default.

## Featured projects

| Project | What it is |
| --- | --- |
| **[echovec](https://github.com/lauralong78/echovec)** | Self-supervised speech representation learning in **pure NumPy** — wav2vec 2.0-style contrastive pretraining (conv feature encoder, Gumbel-softmax product quantiser, transformer context network, span masking, InfoNCE + diversity loss) on a hand-written reverse-mode autodiff engine. Every gradient is checked against finite differences. |
| **[vocalis](https://github.com/lauralong78/vocalis)** | Modular **neural text-to-speech and vocoder** toolkit. NumPy-only core (Unicode-aware text frontend, G2P with letter-to-sound fallback, STFT/mel DSP, Griffin-Lim) plus optional PyTorch architectures (FastSpeech2-style acoustic model, HiFi-GAN-style generator) behind an extra. |
| **[loqui](https://github.com/lauralong78/loqui)** | A framework that **bridges speech encoders to LLMs** for spoken-language understanding and speech question answering. Pluggable connectors (linear / MLP / window-level Q-Former) splice audio into an LLM's embedding space; NumPy-only core, with optional Whisper + transformers backends. |

### echovec — SSL speech, no deep-learning framework

A compact, inspectable take on wav2vec 2.0: each component is a few hundred
lines you can read, test, and modify. A `tiny` preset trains in seconds on a
laptop CPU; the `base` preset mirrors the wav2vec 2.0 architecture. It is built
as a learning and research tool — pure-NumPy float64 training is legible, not a
GPU replacement, and that is the point.

```bash
echovec info                                   # parameter counts per preset
echovec pretrain --steps 100 --out model.npz   # train on synthetic audio
echovec extract clip.wav --checkpoint model.npz --out feats.npy
```

### vocalis — a hackable TTS pipeline

The building blocks of a TTS system as clean, independently testable pieces. The
text frontend and NumPy audio stack are solid and well tested; the neural models
ship as usable architectures **without** pretrained weights, so they are
something to train rather than a ready-made voice.

```python
import vocalis
g2p = vocalis.G2P()
print(g2p("Hello world!"))      # ['HH', 'AH0', 'L', 'OW1', 'W', 'ER1', 'L', 'D', '!']
```

### loqui — speech encoders, meet LLMs

Feeding audio to a text LLM means turning a long acoustic sequence into a few
tokens in the model's embedding space and splicing them into the prompt. loqui
packages that pattern behind clean, swappable interfaces — encoders, connectors,
language models, prompt fusion, and SQuAD-style / WER evaluation — so a speech-QA
pipeline is a few lines and scales from a mock LLM up to pretrained models without
a rewrite.

```python
from loqui import LogMelEncoder, LinearProjector, EchoLM, SpeechQAPipeline

pipe = SpeechQAPipeline(
    encoder=LogMelEncoder(n_mels=80),
    projector=LinearProjector(input_dim=80, output_dim=64, stack=4),
    llm=EchoLM(embed_dim=64),                 # deterministic mock; swap in a real LLM via [hf]
)
print(pipe.answer(wave, "what do you hear?", sample_rate=16_000))
```

## Research interests

- Self-supervised speech representation learning (contrastive / masked prediction)
- Neural text-to-speech and vocoding
- Connecting speech encoders to large language models for spoken-language understanding
- Reproducible, dependency-light implementations and from-scratch autodiff

## Toolbox

`Python` · `NumPy` · `PyTorch (optional)` · `pytest` · `ruff` · `mypy` ·
GitHub Actions CI · MIT-licensed

---

<p align="center"><i>Small, readable, reproducible. Offline by default.</i></p>
