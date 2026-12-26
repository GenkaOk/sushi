# Qwen4 performance ideas: audit & M4 experiments

Hardware: Apple M4 10-core / 16 GB, `Qwen4-35B-A3B-abliterated-Sushi-STQ-2.25bpw`,
`SUSHI_MTP_ADAPTIVE=0 SUSHI_MTP_DRAFT_HEAD_BITS=2 --mtp-max-depth 3 --mtp-lookup-max-depth 7`.

## Prompt-copy / coding-agent work

Workload: the seven tasks from `tests/bench_mtp_lookup.sh` (`copy_verbatim`, `rename`,
`fix_bug`, `unified_diff`, `tool_json`, `new_code`, `prose`), greedy, 700 output tokens.

| task | lookup cap 3 | cap 7 | delta | lookup R/D/L (cap 7) |
|---|---:|---:|---:|---|
| copy_verbatim | 7.78 s | **6.40 s** | -17.8% | 77/515/513 |
| rename | 8.07 s | **7.00 s** | -13.2% | 87/489/471 |
| fix_bug | 7.93 s | **7.26 s** | -8.5% | 80/512/502 |
| tool_json | 9.01 s | **8.05 s** | -10.6% | 80/463/446 |
| unified_diff | 5.42 s | 5.56 s | +2.6% | 22/66/56 |
| new_code | 10.39 s | 10.47 s | noise | 8/24/22 |
| prose | 13.90 s | 13.91 s | noise | 0/0/0 |

All greedy outputs match bit-for-bit. Width is capped at 7 drafts because non-NAX STQ keeps
verify at 8 rows for row-exactness.

Experiments (runtime toggles on this branch, not for merge):

- `SUSHI_MTP_LOOKUP_LOCK=1` (`Index.lock` after a Qwen4 lookup round): no change in rounds,
  drafts, landings or wall time; `matchBest` already finds the same continuations.
- `SUSHI_MTP_LOOKUP_BURST=1` (`Index.matchBurst` for Qwen4): same landings; `unified_diff`
  drafted fewer tokens, no wall win.
- `SUSHI_MTP_LOOKUP_STRONG_MIN=16` / `8` (lower `STRONG_SUFFIX` for the wide cap): more
  drafts on `unified_diff`, but no wall win and `new_code`/`prose` regress ~0.4-0.5 s.
  Keep `STRONG_SUFFIX=32`.

## GDN prefill

`gdn-prefill` pipelined kernel is already engaged on non-NAX (`qwen4_exp`/`qwen4_moe` in
`gdnPipelinedEnabled`) and `gdnPreworkFused` fuses conv1d + Q/K norm + gate/beta at prefill
widths. `QWEN4_PROFILE_FWD=all`, 7753-token prompt (3 x 2048 + 1608 chunks, 383 tok/s
profiled):

- per 2048-token chunk: GDN block 1469.8 ms, HC read 569.5 ms, PLE gather 351.2 ms;
- recurrence is ~49 ms/layer for 2048 tokens, the largest single prefill block.

The kernel already uses double-buffered threadgroup staging, register-resident state f32x4 and
one TB block per 12 tokens; further gains need a new kernel redesign, not a flag.

## Native MTP timing (M4)

Measured `verify ms by rows` (`SUSHI_MTP_STAGE_TIMES=1`): `T=2 5.22 ms`, `T=3 7.58 ms`,
`T=4 10.09 ms`, `T=5 ~14.4 ms`; verify scales linearly with rows. Depth 4 regressed copy,
rename, fix_bug and prose versus depth 3 (e.g. prose 13.91 -> 15.15 s), so the fixed depth-3
policy stays. Drafter hidden chaining (`h_chain` -> next `h_prev`) and accepted-row replay
rollback (`spec_replay`) are already in `mtp_round.zig`/`qwen4_gdn.zig`.

## Fused kernels already active on M4

Startup logs on this build report: `[qwen] shared expert rides the routed launches engaged`,
`[mtp] draft rerank engaged (2-bit coarse -> top-32 -> trunk re-score)`,
`[gdn] verify nocap fold engaged: S=2 Hk=16 Hv=32`, `[qsa-attn] engaged ... tgs=64`,
plus `affine_qmv_fast` for the coarse head and `mtp_serial_qmv8_rows` for the MTP head.
The remaining verify cost is memory-bound on routed/dense/HC reads, so another fusion pass
is not the first lever; the lookup-cap flag in PR #1574 is the measurable win on copy-heavy
agent turns.
