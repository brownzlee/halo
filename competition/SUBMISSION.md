# Submission

## Track

Team lead: @brownzlee. The final branch is `work` in [the public fork](https://github.com/brownzlee/halo/tree/work). This entry is for `opt-nemotron`, category `data-processing`, on `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`. The reference row is `nemotron-3.5-lightning-data-processing-cpu16`.

## What changed and why

Halo's raw-text rejection filter now reads the first attention-mask value through Apache Arrow list offsets. This avoids materializing every token in Python to decide whether to retain a row. Empty and rejected rows preserve the existing behavior. Other dataset formats keep the existing filter.

## Result

The organizer's reference driver measured **2,987.7 rows/s on the baseline and 3,675.7 rows/s on the entry**, a 1.230× speedup. The run used the complete 100,000-row pinned FineWeb-Edu sample, 16 pinned CPU workers on an AMD EPYC 7R13, zero GPUs, one discarded warm-up per revision and three interleaved repeats per revision. The CPU row sets no seed. Input identity, batch digests, cold launches and whole-launch checks passed on every repeat. Median launch-to-exit time fell from 50.3 to 43.3 seconds. White Circle approved the CPU-only manifest values for this row.

## How to reproduce

From a clean checkout in the official Halo Hopper 1.3.0 image, run:

```sh
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

The [public writeup](https://huggingface.co/spaces/brownzachlee/halo-nemotron-preprocessing) gives the paired reproduction command and individual rates. The [result](artifacts/nemotron-cpu16/result.json), [organizer report](artifacts/nemotron-cpu16/report.txt) and [job log](artifacts/nemotron-cpu16/benchmark.log) are included.

## What it builds on

White Circle's Halo preprocessing pipeline and reference kit, Apache Arrow's list representation, Hugging Face's FineWeb-Edu sample and NVIDIA's public model tokenizer. The writeup links the pinned inputs.

## Limits

The result applies to raw-text CPU data preparation. Training throughput and GPU performance remain unmeasured. One expert-routing test failed in the broader convention suite and passed in isolated runs on both commits. All 14 rejection-filter tests passed.

## Acknowledgment

- Rules read and accepted by: @brownzlee, 2026-12-01.
