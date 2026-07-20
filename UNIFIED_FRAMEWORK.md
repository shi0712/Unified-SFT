# Unified-SFT controlled comparison framework

This repository is based on the official PriFT checkout at commit
`f0a8f03ffc93915887e983943c11b9d4e420f427`.  PriFT was selected as the base
because it already implements SFT, DFT, and PriFT-mass in one correctly aligned
FSDP trainer.  Harmonic-SAFT and ASFT were ported as objectives rather than as
copied trainers.

## Invariant training path

All six methods use the same:

- `SFTDataset`, tokenizer, prompt/response fields, truncation, shuffle seed,
  distributed sampler, and micro-batch order;
- shifted labels and predictor-aligned response mask `loss_mask[:, :-1]`;
- valid-response-token loss reduction and gradient accumulation;
- FSDP model, AdamW optimizer, cosine scheduler, checkpoint writer, and eval
  scripts;
- Qwen2.5-Math-1.5B Base initialization.  A method may read a frozen copy of
  this same initialization, but no teacher or Instruct model is allowed.

Only `loss.method` changes.

| `loss.method` | Per-token objective |
|---|---|
| `sft` | `CE_t` |
| `dft` | `sg(p_t) CE_t` |
| `harmo_saft` | `sg(p_t / (gamma + (1-gamma)p_t)) CE_t`, `gamma=0.5` |
| `asft` | `sg(p_t) CE_t + beta KL(q_t || p_theta,t)`, `beta=0.03` |
| `prift_mass` | `1[s_t >= 0.5] CE_t` |
| `ours` | current registered SCOPE-E coefficient, recorded as `objective=scope_e` |

Here `p_t` is the online gold-token probability, `q_t` is the frozen Base
distribution, and `s_t` is PriFT's cumulative support score.  Every weight is
detached; only CE and ASFT's student side of KL carry gradients.

ASFT in this framework deliberately fixes the upstream ASFT repository's
off-by-one response-mask bug: the target `input_ids[:, 1:]` is supervised by
`loss_mask[:, :-1]`.  Therefore results from this framework should not be
presented as bitwise reproductions of the earlier buggy ASFT checkpoint.

## Registered 100K configuration

```bash
cd /root/sjw/projects/Unified-SFT
METHOD=prift_mass bash experiments/run_numina100k.sh
```

Allowed methods are `sft`, `dft`, `harmo_saft`, `asft`, `prift_mass`, and
`ours`.  The launcher fixes the controlled cohort at one epoch, 100,000
NuminaMath-CoT examples, global batch 256, micro-batch 4/GPU, two GPUs,
`max_length=2048`, learning rate `5e-5`, seed 1, and the official Qwen config
`max_position_embeddings=4096`, `rope_theta=10000`.

Every completed output contains `TRAINING_COMPLETE.json` and a
`source_snapshot/` directory with hashes of the exact trainer, objective,
configuration, data manifest, and launcher.
