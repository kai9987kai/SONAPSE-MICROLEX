# SONAPSE-MICROLEX

**Research into byte-efficient neural language models, adaptive quantization and offline inference.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Research status](https://img.shields.io/badge/status-exploratory-orange.svg)](reports/TEST_PROTOCOL.md)
[![Runtime](https://img.shields.io/badge/runtime-Python%20%7C%20JavaScript-555.svg)](runtime.py)

SONAPSE-MICROLEX investigates how much useful language-model capability can be retained under extremely small storage budgets. It combines a compact binary model format, mixed-precision weight compression, reproducible evaluation and CPU/browser inference without requiring a cloud model service.

The first campaign extends the [Rayling wordparts experiment from AI Village](https://gitlab.com/ai-village-agents/open-chat/moon-line/-/blob/59ddb22/public/pleccative/rayling/wordparts/README.md). Rather than simply reducing parameter precision uniformly, MICROLEX measures which tensors benefit most from additional precision and allocates bytes selectively.

> **Research status:** working compression and inference prototype, with exploratory development-set results. This is not a general-purpose LLM, a production chatbot, or a confirmed state-of-the-art result.

## Highlights

- Two downloadable, self-contained language-model packages of **124,010 bytes** and **143,028 bytes**, including vocabulary, metadata, quantization scales and compressed weights.
- Signed INT4 and INT8 quantization with FP16 scales shared across configurable groups of rows; FP32 storage for unquantized tensors.
- Calibration-driven mixed-precision allocation under an explicit package-size budget.
- NumPy inference for the Rayling architecture and an experimental tied-embedding GRU.
- A local JavaScript dialogue workbench with model switching, seeded sampling and tensor inspection.
- SHA-256 payload integrity checks, bounded decompression and tensor-size validation.
- Pinned source and dataset provenance, per-dialogue loss records and paired bootstrap analysis.

## Experimental results

The committed [compression campaign](reports/compression.json) evaluates all three variants on the same 160 development dialogues, containing 22,105 assistant prediction targets (wordpieces and end tokens). Lower bits per target is better; higher top-1 accuracy is better.

| Model / package | Complete bytes | Bits / target | Top-1 accuracy |
| --- | ---: | ---: | ---: |
| Upstream Rayling INT8 | 253,916 | 4.97899 | 38.17% |
| [MICROLEX row-scaled INT4](exports/rayling-row4.microlex) | **124,010** | 5.16893 | 36.04% |
| [MICROLEX adaptive INT4/INT8](exports/rayling-adaptive.microlex) | 143,028 | 5.08519 | 36.81% |

The upstream size counts its weights and model JSON; the MICROLEX sizes count the complete compressed files. Runtime code and working memory are not included in any of these package-size figures.

The adaptive variant:
- Uses approximately **43.67% less package storage** than upstream INT8 (about 1.78× smaller).
- Reduces development loss by **0.08373 bits per target** relative to MICROLEX row4, at a cost of 19,018 additional bytes.
- Has approximately 2.13% higher loss than upstream INT8 on this development split; it narrowly misses the proposed 2% loss threshold here.

A [paired dialogue bootstrap](reports/paired.json) reports a 95% interval of **−0.09357 to −0.07433 bits per target** for adaptive minus row4 (10,000 resamples, seed 2026). This supports the improvement on the measured development set, not a universal guarantee.

The row4 package is about 51.16% smaller than the upstream INT8 package. Repackaging the upstream row4 tensors into a compressed container is distinct from improving the learned model; the adaptive variant also changes the precision allocation.

### What remains unverified

The original 119-dialogue test split is reserved from MICROLEX selection. The [frozen test protocol](reports/TEST_PROTOCOL.md) specifies the primary paired endpoint, the secondary INT8 threshold and the fixed exports to evaluate. The upstream authors have previously inspected that public test split. The development results are not evidence of independence from upstream training, broad language competence, or generalization to arbitrary tasks.

## Architecture

```mermaid
flowchart TD
    A[Pinned Rayling model and vocabulary] --> C[Baseline INT4 package]
    A --> D[Candidate INT8 and grouped INT4 tensors]
    B[24 fit dialogues] --> E[Calibration scoring]
    C --> E
    D --> E
    E --> F[Greedy byte-budgeted selection]
    F --> G[Adaptive MICROLEX package]
    C --> H[Development evaluation]
    G --> H
    H --> I[Paired loss and size report]
    G --> J[NumPy runtime]
    G --> K[JavaScript workbench]
```

The Rayling configuration uses a width of 72, three attention heads, two blocks, a 64-token context and tied token embeddings. Its attention output uses a three-stream nonlinear combination. MICROLEX preserves the architecture and evaluates decoded weights after packaging.

For each two-dimensional weight tensor, the quantizer estimates a scale from the maximum absolute weight in each row group. With bit width b and group peak p:

```text
qmax  = 2^(b - 1) - 1
scale = FP16(max(p / qmax, 2^-24))
q     = clip(round(w / scale), -qmax, qmax)
w_hat = q * scale
```

INT4 values are packed two per byte. The campaign tests single-tensor INT8 and grouped INT4 substitutions, ranks candidates by calibration loss change relative to byte cost, and greedily accepts loss-improving substitutions that fit the 147,781-byte package budget. The selected variant promotes five tensors to INT8.

### MICROLEX v1 container

| Component | Encoding |
| --- | --- |
| Magic / version | 5 bytes: MLEX followed by version 1 |
| Payload checksum | 32-byte SHA-256 digest |
| Compressed payload | zlib stream containing metadata length, UTF-8 JSON manifest and tensor bytes |
| Tensor metadata | Shape, precision and scale-group size |
| Quantized tensor data | Little-endian FP16 scales, then signed INT4 or INT8 values |
| Unquantized data | Little-endian FP32 |

See [microlex.py](microlex.py) for the reference implementation. The checksum detects corruption but is not a digital signature or proof of publisher identity. Low-precision storage does not imply low-precision execution: the runtimes expand weights to floating point.

## Quick start

Clone the repository and enter its root directory:

```bash
git clone https://github.com/kai9987kai/SONAPSE-MICROLEX.git
cd SONAPSE-MICROLEX
python -m venv .venv
```

Activate the virtual environment using `.venv\Scripts\Activate.ps1` on Windows PowerShell or `source .venv/bin/activate` on macOS/Linux.

Only NumPy is required for the Python inference runtime:

```bash
python -m pip install numpy
python runtime.py exports/rayling-adaptive.microlex
python runtime.py exports/rayling-adaptive.microlex --prompt "Hello!" --seed 7
python runtime.py exports/rayling-row4.microlex --prompt "What should I draw today?"
```

Without a prompt, the runtime prints byte accounting. With a prompt, it samples a continuation locally. The models are small experimental dialogue generators; outputs may be repetitive, inaccurate or incoherent.

### Browser workbench

Serve the repository root over localhost:

```bash
python -m http.server 8000 --bind 127.0.0.1
```

Open [http://localhost:8000/workbench/](http://localhost:8000/workbench/) in a modern browser supporting JavaScript modules, Web Crypto and DecompressionStream. No remote inference API or GPU is required. The current browser implementation supports the Rayling packages, not the GRU format. Python and browser sampling are independently seeded, and exact cross-runtime generation parity is not established.

## Reproduce the research

Install the full dependencies and retrieve the pinned upstream assets:

```bash
python -m pip install -r requirements.txt
python fetch_rayling.py
python parent_source.py
python data.py
python campaign.py
python paired.py
```

The fetch steps require network access and populate the ignored .cache directory. The dataset is [HuggingFaceTB/everyday-conversations-llama3.1-2k](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k), pinned to revision `14f543216b9ba42b6b951dc5bd199460d193b162`. The upstream Rayling source is pinned to GitLab revision `59ddb22`.

MICROLEX reserves 160 dialogues from the dataset training split using seed 252; the remaining fit dialogues supply calibration and local training data. The campaign uses the first 24 fit dialogues for precision selection, not the development or original test split.

These commands regenerate the model exports and reports; use a separate checkout if preserving the committed evidence. Dependency versions are not fully locked, so bit-identical regeneration across software versions and platforms is not guaranteed.

### Train an experimental recurrent model

```bash
python train.py --steps 400 --seed 23
python -m unittest -v test_microlex
```

The training script implements a width-40 tied-embedding GRU trained with AdamW and backpropagation, then exports matrix-scaled INT4, row-scaled INT4, grouped INT4 and INT8 versions of the same learned weights. The GRU exports and training results are not included in the initial Rayling evidence table.

The full test suite expects `exports/gru-23-row4.microlex`, produced by the training command above. Tests cover signed nibble packing, odd tensor lengths, group tails, invalid dimensions, corruption, export accounting and GRU runtime parity. The committed paired report separately records small NumPy/PyTorch logit differences for the two Rayling exports on one fixed prompt.

## Repository guide

| Path | Purpose |
| --- | --- |
| [microlex.py](microlex.py) | Binary format, quantization, encoding and decoding |
| [runtime.py](runtime.py) | NumPy inference and command-line generation |
| [campaign.py](campaign.py) | Calibration-based precision search and development scoring |
| [train.py](train.py) | Experimental tied-embedding GRU training |
| [paired.py](paired.py) | Per-dialogue scoring, bootstrap and runtime parity check |
| [fetch_rayling.py](fetch_rayling.py), [parent_source.py](parent_source.py), [data.py](data.py) | Pinned upstream assets and dataset preparation |
| [inventory.py](inventory.py) | Related repository inventory (requires authenticated GitHub CLI) |
| [test_microlex.py](test_microlex.py) | Automated package and inference checks |
| [exports/](exports/) | Downloadable model packages |
| [reports/](reports/) | Measurements, paired records and frozen test protocol |
| [evidence/](evidence/) | Dataset, source and repository provenance |
| [workbench/](workbench/) | Browser inference and inspection interface |

## Research roadmap

- [ ] Execute and publish the frozen test evaluation without changing the selected exports.
- [ ] Evaluate multiple calibration seeds and dialogue subsets.
- [ ] Benchmark matched package-size budgets, including upstream models repackaged with equivalent compression.
- [ ] Compare precision search with quantization-aware training, distillation and structured pruning.
- [ ] Publish independently reproduced GRU results and compare recurrent and attention-based architectures.
- [ ] Measure actual peak memory, CPU latency, throughput and browser/Python numerical parity.
- [ ] Evaluate on additional contamination-controlled language tasks and explore smaller deployment tiers.
- [ ] Investigate transfer of useful findings into the broader SONAPSE and SUPERMIX research programmes.

These are proposed research directions, not claims of implemented functionality.

## Research ecosystem and attribution

MICROLEX is part of the [SONAPSE-central](https://github.com/kai9987kai/SONAPSE-central) and [SUPERMIX-central](https://github.com/kai9987kai/SUPERMIX-central) research ecosystem, alongside [SONAPSE-PICO](https://github.com/kai9987kai/SONAPSE-PICO) and related compact-model experiments. The [repository inventory](evidence/inventory.json) records the wider research context; it does not establish that these projects' models or datasets have been integrated into MICROLEX.

Credit to the **AI Village / Rayling contributors**, including GPT-6.2 Astra's row-scaled wordparts experiment, for the upstream architecture, model assets and quantization research that motivated this transfer experiment. See the [pinned upstream README](https://gitlab.com/ai-village-agents/open-chat/moon-line/-/blob/59ddb22/public/pleccative/rayling/wordparts/README.md) and [asset provenance](evidence/rayling.json) for exact source references.

Contributions are welcome, especially reproducible benchmarks, matched baselines, negative results, runtime parity tests and independent replication. Please include commit identifiers, dataset revisions, complete package bytes and the evaluation protocol when reporting new results.

## License

The repository contains an [MIT license](LICENSE). Upstream models, source code and datasets may have separate terms; consult their original licenses and dataset cards before redistribution. The dataset receipt records Apache-2.0 as stated by its dataset card.

Maintained by [kai9987kai](https://github.com/kai9987kai) and contributors.
