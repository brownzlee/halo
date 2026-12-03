# Submission

## Track

Team lead: @brownzlee. This entry targets `opt-nemotron`, category `data-processing`, for NVIDIA Nemotron 3.5 Lightning 30B A3B BF16. The final public branch is [work](https://github.com/brownzlee/halo/tree/work).

## What changed

The fast Hugging Face tokenizer processes up to 64 raw documents per call. The implementation restores each document’s original position, preserves empty and rejected rows, and applies the original rules for truncation and end-of-sequence tokens. Halo then reads Arrow mask lengths and first values. When the whole split is valid, it reuses that dataset directly. Splits containing any rejection use the existing filter.

## Results

| Paired run | Reference rows/s | Entry rows/s | Organizer gain | Noise margin |
| --- | ---: | ---: | ---: | ---: |
| Organizer baseline | 2,488.7 | 3,459.0 | +38.99% | 6.42% |
| Our previous public entry | 2,741.5 | 3,023.6 | +10.29% | 6.33% |

Each comparison used the complete 100,000-row pinned FineWeb-Edu sample, the same pinned tokenizer, 16 pinned CPUs, one discarded warm-up per revision and three interleaved full runs per revision. All four organizer checks passed on every repeat. The official kit and measured source stayed unchanged during each run. The primary comparison reduced median launch-to-exit time from 58.1 to 46.5 seconds. The manifest’s single-checkout command took 78.542 seconds. [Organizer report](artifacts/nemotron-cpu16/report.txt) · [Raw result](artifacts/nemotron-cpu16/result.json) · [Previous-entry comparison](artifacts/previous-entry-dec3/report.txt)

## Reproduction

Use the official Halo Hopper 1.3.0 container, a node with at least 16 available CPUs and the following public fork revision.

```sh
git checkout 0f69049bc575ce4278de8b5a7c43d984bfeb465c
python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-data-processing-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32
```

The head-to-head revision for the previous entry is `1c07325840bc9e81b94080ea7d25cf1cb4b20b27`. Batching alone did not clear the noise threshold against that entry. The published candidate includes both changes. [Public writeup](https://huggingface.co/spaces/brownzachlee/halo-nemotron-preprocessing)

## Platforms used

Hugging Face Jobs ran the organizer image on AMD EPYC 7R13 CPU XL nodes. Hugging Face Hub supplied FineWeb-Edu and the NVIDIA tokenizer. GitHub hosts the submission and both sets of receipts. The preparation code uses Apache Arrow and Hugging Face Transformers.

## Scope and checks

All 24 focused checks passed in the organizer container. The result measures raw-text CPU preprocessing. A separate GPT-OSS expert-routing assertion failed on both the unchanged organizer base and the measured entry in a same-host control. [Both control runs](artifacts/nemotron-cpu16/routing-control.log). This entry makes no training-throughput or GPU-performance claim. [Benchmark log](artifacts/nemotron-cpu16/benchmark.log)

## Acknowledgment

Rules read and accepted by @brownzlee on December 1, 2026.
