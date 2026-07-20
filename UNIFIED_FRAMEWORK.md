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

The trainer follows current verl gradient accumulation semantics: each
micro-batch loss is divided by the number of accumulation micro-batches
**before** `backward()`.  This fixes the older PriFT/verl fork's behavior of
dividing only the returned logging scalar after backward.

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

## Registered 10K/30K/100K configuration

```bash
cd /root/sjw/projects/Unified-SFT
python experiments/prepare_numina_subsets.py
METHOD=prift_mass DATA_SCALE=30k bash experiments/run_numina_scale.sh
```

Allowed methods are `sft`, `dft`, `harmo_saft`, `asft`, `prift_mass`, and
`ours`.  The launcher fixes the controlled cohort at one epoch, 100,000
NuminaMath-CoT examples, global batch 256, micro-batch 4/GPU, two GPUs,
`max_length=2048`, learning rate `5e-5`, seed 1, and the official Qwen config
`max_position_embeddings=4096`, `rope_theta=10000`.  The three datasets are
ordered prefixes of one shared 100K parquet and carry both file and canonical
row hashes.

The resumable full queue is:

```bash
nohup bash experiments/run_matrix_queue.sh \
  > /root/sjw/logs/unified_sft_matrix_v1/queue.log 2>&1 &
```

Each cell is trained and evaluated before the next one starts.  Evaluation
stores the original grader's 16-way boolean score matrix, so Avg@16 and P@16
come from the same judgement pass.  After validation, the large temporary
checkpoint/generations are deleted and a compact auditable archive is kept at
`/root/sjw/results/unified_sft_matrix_v1/{10k,30k,100k}/<method>`.

Every completed output contains `TRAINING_COMPLETE.json` and a
`source_snapshot/` directory with hashes of the exact trainer, objective,
configuration, data manifest, and launcher.
