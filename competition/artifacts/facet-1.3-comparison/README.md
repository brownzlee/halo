# Facet 1.3 comparison on the Nemotron CPU preprocessing row

The released Arrow preprocessing entry was compared directly with a candidate that calls a Facet 1.3.0 native classifier on each batch of attention-mask decisions. Every run used the official CPU16 reference row and its full pinned 100,000-row text sample. Both versions ran on the same Hugging Face CPU XL job in the White Circle competition image. The harness discarded a warm-up on each side and interleaved three timed runs per side.

| Implementation | Median rows per second |
| --- | ---: |
| Submitted Arrow version, `1c07325840bc` | 1,200.2 |
| Facet 1.3 candidate, `3ebe77ef3631` | 1,261.9 |

All four correctness and launch checks passed. The organizer's noise rule assigned a speedup of 1.000 and a scored gain of 0%. The trial therefore leaves the existing submission on branch `work` in place. Absolute rates on this job and the earlier host differ. Each comparison uses its own same-job baseline.

The machine-readable [organizer result](result.json) has SHA-256 `e2b7c8c77770d8979d6009a624b8ff937b2d2542d1e8af4df9dfb13106e5f14f`. [Matched compute job](https://huggingface.co/jobs/brownzachlee/6b1114d8219d723235d60f18) · [Existing submission](https://github.com/brownzlee/halo/tree/work/competition)
