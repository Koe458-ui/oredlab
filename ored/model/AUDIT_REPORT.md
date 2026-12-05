# Ored model correctness audit

Base: `b0f4e04b71a536a3c470858c0594e04e21894c83`. Scope: `ored/model/` only.

## Implemented fixes

Severity describes the consequence when the triggering condition occurs.

| Severity | Root cause and observed failure | Fix and regression coverage |
|---|---|---|
| High | Chat stopped at the first newline and sent raw questions instead of the dataset's Q&A format. Character slicing corrupted completions when tokenization changed the prompt text. | Chat and `--ask` use `Question: ...\nAnswer: ` and return decoded continuation token IDs. Multiline, unknown-character, and CLI tests. Explicit one-line completion remains available. |
| High | EOS was classified as unknown and banned, while generation did not stop on it. | Allow EOS as a stop token, keep other special tokens excluded; EOS regression. |
| High | NaN/positive-infinite logits, entirely masked logits, and invalid sampling arguments reached sampling or greedy decoding. | Validate integer limits, finite temperature, nucleus bounds, context length, token lists, and distributions; stabilize extreme finite temperatures. Parameterized failures plus extreme-temperature tests. |
| High | Standard/DDP training ignored accumulation. Pretraining gave unequal tail microbatches equal weight. Schedules counted the wrong number of updates. | Weight gradients by examples, step only at accumulation boundaries, defer DDP synchronization between boundaries, use ceiling update counts. Compare accumulated updates with full batches, including unequal tails. |
| High | AMP overflow could skip an optimizer update while advancing the global step. Nonfinite FP32/BF16 gradients could mutate weights. | Count successful scaler updates only; reject nonfinite unscaled gradients before mutation. Simulated skipped-update and nonfinite-gradient tests. |
| High | Pretraining checkpoints omitted RNG state; `init_from` silently opened the directory's `best.pt` instead of the supplied filename. | Store/restore RNG at the correct iterator boundary and honor the exact input path. Bitwise dropout-resumption tests and renamed-checkpoint test. |
| High | RNG byte tensors could be moved to CUDA on load; regular and distributed scaler state was not consistently restored. | Normalize RNG tensors to CPU, save/load scaler state, and retain per-rank RNG. CPU resume tests pass; CUDA and real distributed resume remain unverified here. |
| High | A shared temporary checkpoint filename raced between writers. Constructing another best-checkpoint manager could delete an active writer's temporary file. | Unique temporary files with flush/fsync and atomic replacement; cleanup checks live POSIX processes and avoids process probes on Windows. Concurrent-write and active-writer tests. |
| High | Unvalidated shard paths could escape the destination; duplicate paths and invalid token IDs were accepted. | Validate manifest paths, dtype, split names and counts; reject duplicate paths and out-of-vocabulary windows before GPU transfer. Corruption and traversal regressions. |
| High | Dataset exports split individual examples, counted candidate IDs as conversations, and retained withdrawn examples. Explicit snapshot groups could put identical inputs in different splits. | Split connected conversation/prompt groups together, count actual conversations, export approved candidates only, and reject contradictory snapshot grouping. Leakage, conversation-count and withdrawal regressions. Existing data is not rewritten. |
| High | Some Supabase reads consumed only the first server page; candidate status strings could break review error handling. | Paginate stable ordered results, detect repeated rows, preserve explicitly limited queries, normalize candidate status enums. Capped-server and status-round-trip tests. |
| High | Existing R2 token shards with matching sizes were assumed identical. Raw downloads could escape their root or collapse different object folders onto the same filename. | Compare existing shard SHA-256, constrain paths, preserve folders. Same-size corruption, traversal and name-collision tests. |
| Medium | R2 uploads read entire checkpoint files into RAM. Inference loaded optimizer tensors onto the GPU unnecessarily. | Stream upload bodies using the signed digest and explicit length; deserialize checkpoints on CPU before copying model weights. Stream-allocation test and existing fake-S3 round trips. GPU memory savings are not measured. |
| Medium | Evaluation rebuilt the tokenizer, hardcoded batch size 32, and suppressed shard failures as successful optional evaluation. | Use the checkpoint tokenizer and configured batch size; propagate damaged-shard errors. Tokenizer/batch-limit and corruption regressions. |
| Medium | HTTP accepted wrong routes and malformed message types; inference exceptions could terminate requests without a JSON error. | Validate routes, framing, content type, body size, message type and text; bound request-body waits; return generic JSON errors. HTTP tests also verify public requests leave weights/checkpoints unchanged. |
| Medium | Distributed configuration enabled DDP after validation; rank dataset signatures only checked lengths/tokenizer. | Validate DDP before startup and compare dataset tensor hashes. CLI rejection and same-length/different-content regressions. |
| Medium | BPE rescanned the full pretoken for every merge; text windows allocated every offset; weight-delta snapshots duplicated GPU weights. | Use a ranked heap for long pretokens while retaining leftmost tie ordering and token IDs; use `range` offsets and CPU weight snapshots. Differential tokenizer and window-storage tests. |
| Medium | NaN/invalid split fractions and training numeric values bypassed comparisons; `--complete` ignored its requested token budget. | Reject nonfinite/negative settings and forward the CLI limit. Parameterized validation and CLI regressions. |

## Compatibility and behavior

No transformer tensor shapes, parameter names, weight tying, tokenizer serialization, token IDs, or dataset/checkpoint schemas were replaced. Ored50M and Ored250M configuration architecture tests are included in the existing suite; the 250M shape/count check uses the meta device, not full training.

Older checkpoints still load. New RNG/scaler fields are optional on read. Checkpoints that never recorded RNG state cannot provide exact historical random-stream resumption. A checkpoint taken inside an accumulation group cannot reconstruct missing partial gradients and is rejected; new checkpoints are saved at update boundaries. A run previously configured with accumulation greater than one now actually applies accumulation, so its future optimization trajectory intentionally changes.

Public serving remains inference-only (`eval`, inference mode, disabled gradients). No public request starts training, updates weights, or writes learning candidates. No production weights, datasets, cloud resources, credentials, or website files were changed.

## Validation

- `pytest tests --ignore=tests/test_distributed.py --ignore=tests/test_multi_node.py -o addopts='' -q`: **471 passed**, 1 external pytest-plugin deprecation warning, 156.33 seconds. This includes **71 added regression cases**.
- `pytest tests/test_distributed.py -k 'launch_builds or bad_distributed_settings or global_batch_mode' -o addopts='' -q`: **4 passed**, 23 deselected.
- After the final callable/type narrowing adjustment, `pytest tests/test_model_regressions.py -o addopts='' -q`: **26 passed** (overlaps the main suite).
- Ruff lint with Python 3.10 target, Ruff format check, `compileall`, and the repository secret scanner on the local tracked model checkout: **passed**.
- `mypy ored/model --ignore-missing-imports`: **failed: 19 errors in 9 files**. The same command on the unmodified base reports the same 19 diagnostics (ignoring shifted line numbers); **no new diagnostics**. Existing errors concern PyTorch dynamic module attributes, NumPy RNG typing, gzip/zstd stream typing, and distributed checkpoint dictionary/sampler typing. These are not claimed fixed.
- Live distributed integration: **failed/blocked before training**, described below. GPU validation: **not run**.

Tests use Python 3.12 and PyTorch 2.15.0+cpu, tiny temporary models and synthetic fixtures. The first 24 added regression cases all failed against the original implementation. Intermediate test setup errors (missing local secret-scanner file and wrong working directory) were corrected; existing tests were not weakened.

Real multi-process testing was attempted both with default Gloo interface selection and `GLOO_SOCKET_IFNAME=lo`. `test_three_workers_train_one_model` fails while constructing Gloo's TCP device with `Operation not permitted`, before training. This is a blocked integration check, not a pass. No CUDA device is exposed. FP16/CUDA, NCCL, actual RTX 3050 6GB VRAM usage, and live Supabase/R2 services were not exercised. CPU BF16, mocked overflow behavior, local HTTP/fake-S3, model training/evaluation, checkpoint reload and deterministic resume are exercised by tests.

## Measured tokenizer performance

Five cold-cache runs per case; median wall time, same tokenizer and exact output IDs. Baseline is the original repository implementation loaded directly from the local base snapshot. Measurements are from this CPU environment and synthetic long pretokens, not an end-to-end corpus benchmark.

| Input | Original | Updated | Speedup |
|---|---:|---:|---:|
| `a` repeated 1,000 times | 61.853 ms | 1.700 ms | 36.39× |
| `a` repeated 4,000 times | 1,037.737 ms | 7.855 ms | 132.10× |
| `abacaba` repeated 500 times | 280.915 ms | 2.481 ms | 113.22× |

Short pretokens retain the existing path. No overall training-throughput or VRAM improvement is claimed.

## Remaining limitations

- Real distributed and GPU integration checks must run on a host with permitted Gloo/NCCL networking and an NVIDIA GPU before relying on those paths in production.
- Token-shard pretraining remains single-GPU by design; the distributed CLI now rejects that unsupported combination before networking.
- This audit does not establish the quality of already-trained weights or globally deduplicate the user's remote corpora. Semantic duplication and identical text stored under unrelated document IDs still require a corpus-level audit. No remote training data was fetched or altered.
- Same-run concurrent trainers are not coordinated as a distributed job merely by atomic writes. Unique run directories remain necessary; atomic writes prevent partial/colliding temporary files, not best-metric arbitration across unrelated jobs.
- Public generation retains its bounded default response budget. No KV cache or repetition penalty was introduced; repetition caused by model training is not solved by arbitrary output filtering.

## Files modified

- `ored/model/AUDIT_REPORT.md`
- `ored/model/src/ored/config.py`
- `ored/model/src/ored/data/snapshot.py`
- `ored/model/src/ored/data/text_dataset.py`
- `ored/model/src/ored/data/token_shards.py`
- `ored/model/src/ored/data/tokenizer.py`
- `ored/model/src/ored/distributed/checkpoint.py`
- `ored/model/src/ored/distributed/cli.py`
- `ored/model/src/ored/distributed/trainer.py`
- `ored/model/src/ored/evaluation/lm_evaluator.py`
- `ored/model/src/ored/inference/generate_cli.py`
- `ored/model/src/ored/inference/generator.py`
- `ored/model/src/ored/inference/predictor.py`
- `ored/model/src/ored/learning/dataset.py`
- `ored/model/src/ored/learning/r2.py`
- `ored/model/src/ored/learning/records.py`
- `ored/model/src/ored/learning/supabase_store.py`
- `ored/model/src/ored/serving/server.py`
- `ored/model/src/ored/storage/objects.py`
- `ored/model/src/ored/storage/raw.py`
- `ored/model/src/ored/training/best_checkpoint.py`
- `ored/model/src/ored/training/checkpoints.py`
- `ored/model/src/ored/training/gpu.py`
- `ored/model/src/ored/training/pretrain.py`
- `ored/model/src/ored/training/trainer.py`
- `ored/model/src/ored/utils/checkpoint.py`
- `ored/model/src/ored/utils/weight_stats.py`
- `ored/model/tests/test_audit_regressions.py`
- `ored/model/tests/test_model_regressions.py`
- `ored/model/tests/test_pretrain_regressions.py`
