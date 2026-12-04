# Quarter 2 preliminary checks

These checks measure inference feasibility for the proposal on one RTX 5070.
The intended training setup is BF16 on NRP. The local policy runs use inference
only, with non-thinking chat formatting and no policy updates.

| Check | Source or workload | Measured result or documented finding |
| --- | --- | --- |
| DAPO-Math-17K training | [`BytedTsinghua-SIA/DAPO-Math-17k`](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k/tree/65877096c24ffa7abc4e4fa5edb95cf3413a5674) · `65877096c24ffa7abc4e4fa5edb95cf3413a5674` | 1,791,700 rows, 17,188 unique problem texts. Math-Verify parsed 1,791,700/1,791,700 (100%). |
| AIME 2024 evaluation | [`HuggingFaceH4/aime_2024`](https://huggingface.co/datasets/HuggingFaceH4/aime_2024/tree/2fe88a2f1091d5048c0f36abc874fb997b3dd99a) · `2fe88a2f1091d5048c0f36abc874fb997b3dd99a` | 30 rows, 30/30 parsed (100%). |
| AIME 2025 evaluation | [`MathArena/aime_2025`](https://huggingface.co/datasets/MathArena/aime_2025/tree/c94da77eb22bbd6439e62a323bec18493a421302) · `c94da77eb22bbd6439e62a323bec18493a421302` | 30 rows, 30/30 parsed (100%). |
| MATH-500 evaluation | [`HuggingFaceH4/MATH-500`](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be) · `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` | 500 rows, 500/500 parsed (100%). |
| DAPO duplicate labels | Official Parquet, first occurrence of each normalized problem | 12 problem texts had differing reference strings across repeats. 1,200 rows differed from the first reference for their text, and 0 of the 64 selected problems were affected. |
| Primary target weights | [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) · `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | 9,319,828,096 bytes of safetensors on disk, including the vision tower. |
| Primary drafter weights | [`z-lab/Qwen3.5-4B-DFlash`](https://huggingface.co/z-lab/Qwen3.5-4B-DFlash/tree/9a1996ccf887b79ab3af4fcbf8c1d1f4b5658bcf) · `9a1996ccf887b79ab3af4fcbf8c1d1f4b5658bcf` | 1,268,859,081 bytes of safetensors. |
| Fallback target weights | [`Qwen/Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c) · `1cfa9a7208912126459214e8b04321603b3df60c` | 8,044,982,000 bytes of safetensors. |
| Fallback drafter weights | [`z-lab/Qwen3-4B-DFlash-b16`](https://huggingface.co/z-lab/Qwen3-4B-DFlash-b16/tree/b74e3a329c4d963783143b1e970d95b002be72bd) · `b74e3a329c4d963783143b1e970d95b002be72bd` | 1,074,860,568 bytes of safetensors. The [model card](https://huggingface.co/z-lab/Qwen3-4B-DFlash-b16) specifies thinking disabled. |
| Local hardware and software | [Environment capture](environment.json) | RTX 5070 with 12,227 MiB visible, compute capability 12.0, NVIDIA driver 621.01. Ubuntu 24.04.5 under WSL2, Python 3.12.3, PyTorch 2.13.0 (CUDA 13.0), vLLM 0.32.0, Transformers 5.19.0, Datasets 4.7.0, Math-Verify 0.9.0. |
| FP8 base policy, DAPO | [64 problems × 8 samples](fp8-dapo.json) | Accuracy 194/512 (37.89%), mixed 23/64 (35.94%). Length median/mean/p90/p95/max 4,096 / 3,187.46 / 4,096 / 4,096 / 4,096 tokens. Cap hits 311/512 (60.74%). Peak 11,062 MiB, configured cap 16 sequences, vLLM reports 15.50× at 5,120 context tokens. 1,158.58 tok/s over 1,408.60 s. |
| FP8 base policy, matched DAPO subset | [First 16 of the same FP8 groups](fp8-dapo.json) | Accuracy 52/128 (40.63%), mixed 6/16 (37.50%). Length median/mean/p90/p95/max 4,096 / 3,259.25 / 4,096 / 4,096 / 4,096. Cap hits 81/128 (63.28%). |
| FP8 base policy, MATH-500 | [500 problems × 1 sample](fp8-math500.json) | Accuracy 423/500 (84.60%). Length median/mean/p90/p95/max 904.5 / 1,469.29 / 4,096 / 4,096 / 4,096 tokens. Cap hits 74/500 (14.80%). Peak 12,098 MiB, configured cap 16 sequences, vLLM reports 18.75× at 5,120 context tokens. 776.10 tok/s over 946.59 s. |
| BF16 base policy, matched DAPO subset | [Same 16 problems × 8 samples](bf16-dapo.json) | Accuracy 57/128 (44.53%), mixed 5/16 (31.25%). Length median/mean/p90/p95/max 4,096 / 3,158.78 / 4,096 / 4,096 / 4,096 tokens. Cap hits 73/128 (57.03%). Peak 11,839 MiB, configured cap 16 sequences, vLLM reports 1.81× at 5,120 context tokens. 187.18 tok/s over 2,160.07 s. |
| FP8 DFlash, vLLM | [Baseline](dflash-fp8-base.json) and [DFlash](dflash-fp8-spec.json) on the same 32 DAPO problems | 102.41 → 284.11 tok/s, 2.774×. Mean acceptance length 4.56 tokens, 79,046 accepted of 155,393 proposals in 22,199 verification steps. Peak 10,588 → 10,598 MiB. Greedy gate failed with 3/3 different strings. |
| BF16 DFlash, vLLM | [Baseline](dflash-bf16-base.json) and [DFlash](dflash-bf16-spec.json) on the same 32 DAPO problems | 36.49 → 139.11 tok/s, 3.812×. Mean acceptance length 4.60 tokens, 82,227 accepted of 159,810 proposals in 22,830 verification steps. Peak 11,778 → 11,948 MiB. Greedy gate failed with 3/3 different strings. |
| SGLang DFlash fallback | [SGLang 1.0.0, PyTorch 2.14.1](fallbacks.json). Same pinned pair, FP8 target, 0.82 static memory fraction, request cap 8. | Exit 1 during scheduler startup. The hybrid state cache reported `max_mamba_cache_size=4`, `mamba_ratio=5`, and `max_num_reqs=0`. No timing or greedy result. |
| Transformers DFlash fallback | [Non-thinking Qwen3-4B pair](fallbacks.json), separate `dflash[local]` venv | The two parallel commands reached their 13-minute limits with both observed exits at 1. Pip was downloading the NCCL wheel and the Hub transfer had completed 8/10 target files. No GPU result. |
| Public GRPO sequence | [`TIE-Pilot/qwen3-4b-grpo-dapo-ckpts`](https://huggingface.co/TIE-Pilot/qwen3-4b-grpo-dapo-ckpts) | 25 Qwen3-4B checkpoints including the final one. DAPO-Math, steps 10–250, every 10 steps. |
| Public GSPO sequence | [`L1nkee/Qwen3-4B-Base-Think-GSPO-KL0-LR1e-5-bf16-540steps`](https://huggingface.co/L1nkee/Qwen3-4B-Base-Think-GSPO-KL0-LR1e-5-bf16-540steps) | 54 step branches including the final one. Qwen3-4B-Base with thinking enabled, DAPO-Math-17K, steps 10–540, every 10 steps. |
| Public agentic GRPO sequence | [`amphora/rlmath-agentic-grpo-checkpoints`](https://huggingface.co/amphora/rlmath-agentic-grpo-checkpoints) | 2 Qwen3.5-4B checkpoints in the current tree, steps 20 and 40. The card describes rlmath construction and optimization tasks. It gives no exact training split for these files. |
| Public CISPO sequence | [`qcz/rlcr-readout-qwen3.5-4b-math-rlvr`](https://huggingface.co/qcz/rlcr-readout-qwen3.5-4b-math-rlvr) | 5 Qwen3.5-4B checkpoints, at iterations 20, 40, 60, 80 and 100. The card describes math RLVR with answer-and-confidence prompts and leaves the training dataset unnamed. |
| NeMo DFlash training | [NeMo AutoModel v0.7 recipe](https://docs.nvidia.com/nemo/automodel/v0.7/recipes-e2e-examples/dflash-speculative-decoding) | Supports dense and MoE Qwen3/Qwen3.5 and text draft training against supported multimodal variants. The Qwen3-8B example launches 2 local processes. The recipe describes dedicated GPU FlexAttention and an SDPA fallback, and provides no GPU SKU or minimum VRAM. |
| Validation | Q2 vLLM environment and [GPU audit](gpu-audit.json) | 129 existing CPU tests passed. All 1,268 completed sampled outputs were rescored, and both 3-prompt vLLM greedy comparisons were checked. |

## Data selection and scoring

DAPO counts use the author's published Parquet. We strip its fixed answer
instructions and normalize whitespace to count unique texts. We sample uniformly
from those texts with seed 42 and retain the first source row for each chosen
problem. The same first 16 chosen problems feed the matched FP8 and BF16
comparison. The first 32 feed the DFlash timing. [Data audit](data.json)
records exact revisions, schemas, row indices, fingerprints, reference parse
counts, and examples of conflicting duplicate labels. No reference parse
failures were observed. AIME is reserved for evaluation.

Math-Verify parses the provided references as LaTeX or expressions, with
string fallback disabled. Policy outputs use `enable_thinking=False` and a
boxed final-answer instruction. The scorer requires a boxed answer, then uses
Math-Verify symbolic agreement. A mixed group has both a correct and an
incorrect response among its eight completions. Accuracy divides correct
responses by all generated responses.

## Reproduction

Run from the project root in WSL. The [Q2 environment setup](../../README.md)
installs the pinned GPU stack and Math-Verify. This study
used an independent copy of the known vLLM wheel environment and ran `pip check`
after installing Math-Verify. Activation and console entry points resolve to
the Q2 environment. The benchmark launches isolated local vLLM engines through
the offline API. The model metadata lookup only downloads the primary target
and draft weights. Choose fallbacks explicitly if needed.

```bash
source "${Q2_VENV:-$HOME/venvs/dsc180a-q2}/bin/activate"
python benchmarks/q2-prelim/prepare.py data
python benchmarks/q2-prelim/prepare.py models --download target draft
python benchmarks/q2-prelim/lookups.py
bash benchmarks/q2-prelim/run.sh fp8-dapo dapo --problems 64 --samples 8
bash benchmarks/q2-prelim/run.sh fp8-math500 math500 --problems 500
bash benchmarks/q2-prelim/run.sh bf16-dapo dapo --problems 16 --samples 8 --precision bf16
bash benchmarks/q2-prelim/run.sh dflash-fp8-spec dapo --problems 32 --max-seqs 1 --max-batched-tokens 512 --wave 1 --context 4608 --spec --greedy
bash benchmarks/q2-prelim/run.sh dflash-fp8-base dapo --problems 32 --max-seqs 1 --max-batched-tokens 512 --wave 1 --context 4608 --greedy
bash benchmarks/q2-prelim/run.sh dflash-bf16-spec dapo --problems 32 --max-seqs 1 --max-batched-tokens 512 --wave 1 --context 4608 --precision bf16 --utilization 0.88 --eager --spec --greedy
bash benchmarks/q2-prelim/run.sh dflash-bf16-base dapo --problems 32 --max-seqs 1 --max-batched-tokens 512 --wave 1 --context 4608 --precision bf16 --utilization 0.88 --eager --greedy
python benchmarks/q2-prelim/audit.py
```

[Model manifest](models.json) records exact weight-file bytes from Hub metadata.
[Lookup manifest](lookups.json) pins the checkpoint sequences as verified from
files and branches. The TIE-Pilot trajectory is the closest match for a first
frozen-drafter experiment on DAPO. The Qwen3.5 sequences differ in workload or
have less complete training provenance.

## Inference measurement

The base-policy runs use temperature 1.0, top-p 1.0, a 4,096-token output cap,
5,120-token context, and a 0.85 memory budget. vLLM startup reports its cache
capacity at full context separately from the configured scheduler cap. The
first FP8 run compiled graphs. Later starts reused the compile cache, so
peak device memory and startup capacity can vary across runs. Peak device
memory comes from NVML samples and includes the display workload. Throughput
uses returned output tokens over generation wall time after an excluded warmup.

DFlash timings use serial requests, seven proposals per verification step,
and 4,608-token context. Separate baseline and DFlash engines use the same
prompt order and sampling settings within each comparison. Mean acceptance
length counts one target token plus accepted draft tokens per verification
step. The separate, untimed greedy gate compares three full completion strings.
[Audit](gpu-audit.json) records measured concurrency, archive and log hashes,
and the first differing character in each failed greedy pair.

The [released vLLM DFlash path](https://docs.vllm.ai/en/v0.32.0/features/speculative_decoding/)
loaded the published drafter directly. The [DFlash project](https://github.com/z-lab/dflash)
lists supported released backends. The optimized
FP8 timings used the 0.85 memory budget. The BF16 pair used eager execution
and a 0.88 budget so the target and drafter could share the device. Compare
performance within each matched pair. The baseline and speculative greedy
strings diverged under both precision settings, so the throughput rows
document performance while exact output equivalence remains open.

## Setup and lookup failures

- `cp: cannot stat '': No such file or directory` came from shell argument
  expansion during the first venv copy. The retry used literal WSL paths.
- `ValueError: No Parquet files in the pinned HuggingFaceH4/MATH-500 tree`
  came from initially accepting only Parquet. The dataset provides JSON Lines.
  The retry loaded the original pinned file and parsed all references.
- `RuntimeError: No public safetensors found for qwen3.5-4b/rlmath_q35_4b_kt_v1`
  came from following the Amphora card's older path. The lookup now counts
  actual safetensors in the pinned file tree.
- SGLang's first preflight raised `IncompleteSnapshotError` because the pinned
  cache had only inference files. The loader now uses the pinned config path.
  SGLang 1.0 then rejected `mamba_scheduler_strategy`, which became
  `mamba_radix_cache_strategy`, and reported `FileNotFoundError: [Errno 2]
  No such file or directory: 'ninja'`. The venv-local executable fixed that
  prerequisite. With both models loaded, scheduler initialization failed on
  the hybrid state cache. [Exact errors and log hashes](fallbacks.json)
- The bounded Transformers fallback commands ended while downloading the
  dependencies and pinned model files. The compiled smoke script is available
  for a later run. No Transformers generation was attempted within this window.

## Proposal implications

DAPO's repeats make the unique problem count the useful unit for drawing prompts.
Review the 12 conflicting reference groups before choosing the training split.
The high cap-hit rate in both matched-precision runs makes the rollout length
budget important even with non-thinking formatting. Measure how changing that
budget affects reward and mixed-group coverage before sizing the NRP run.

Both vLLM DFlash profiles accelerated serial decoding and failed the exact
greedy gate. Establish a matched correctness control before interpreting
acceptance changes across RL checkpoints. The public TIE-Pilot series permits
that next test with the non-thinking Qwen3-4B pair before training a new policy.

## NVFP4 follow-up

Runs use the existing Q2 vLLM 0.32.0 environment on the RTX 5070. They
reuse the original DAPO prompt order and per-row seed. Published NVFP4
target revisions are in [the model manifest](followup-models.json). The
original BF16 tokenizer and chat template render each matched pair.

| Check | Workload or source | Result |
| --- | --- | --- |
| Original thinking setting | [Original DAPO archive audit](followup-original-thinking.json) | The call used `enable_thinking=False`. The rendered assistant prefix contained an empty thinking block. Literal thinking tags appeared in 2/512 outputs and in 1/311 capped outputs. 11/311 capped outputs contained a boxed-answer marker. [Three raw capped examples](followup-original-capped.json). |
| TIE-Pilot GRPO checkpoint provenance | [Pinned card and export configs](followup-tie-pilot.json) | The starting policy was `Qwen/Qwen3-4B`. Training used DAPO-Math and capped responses at 4,096 tokens. The publisher gives no rollout thinking flag. The exported templates use the thinking-capable default and permit explicitly disabling it. |
| Qwen3.5 BF16 greedy check | [Three token-level comparisons](followup-qwen35-bf16-greedy.json) | vLLM rejected batch invariance with `RuntimeError: VLLM batch_invariant mode is not supported for GDN_ATTN.` With it off, 3/3 token sequences diverged (first differing indices 47, 435, 126, zero-based). One pair agreed on the extracted answer (8204), and neither side of either remaining pair produced an extractable final answer. |
| Published NVFP4 checkpoints | [Pinned repos, revisions, and download evidence](followup-models.json) | Qwen3.5 weights contain 5,400,790,080 bytes plus the 241,200,704-byte MTP file. The Qwen3 weights contain 3,600,091,264 bytes. All file sizes matched the Hub metadata. Qwen3 Xet reconstruction failed with `I/O error: error decoding response body` and the standard HTTPS retry succeeded. |
| Qwen3.5 BF16 reference for the precision check | [16 problems × 8, 16,384 output tokens](followup-results.json) | 95/128 correct (74.22%), 10/16 mixed (62.50%), 10/128 capped (7.81%). Median/mean/p90/p95/p99/max 7,132.5 / 7,055.40 / 13,050.6 / 16,384 / 16,384 / 16,384. Eager mode, memory fraction 0.895, 8 scheduled sequences, 256 prefill tokens, reported capacity 2.72× at 17,408 context. |
| First Qwen3.5 NVFP4 startup | [Initial smoke log evidence](followup-results.json) | vLLM loaded the target and drafter and selected `FlashInferCutlassNvFp4LinearKernel` on SM120. Linux killed `cudafe++` with `Out of memory` during the first kernel build (exit 137). The recovery uses one compiler job and one NVCC thread. |
| Successful Qwen3.5 NVFP4 DFlash smoke test | [SM120 kernel, engine, and counters](followup-results.json) | The one-job, one-thread build succeeded. vLLM generated 128 tokens and accepted 105 of 168 DFlash proposals in 24 verification steps. Peak 11,700.64 MiB and reported capacity 2.56× at 17,408 context, with a 4-sequence scheduler cap. |
| Qwen3.5 matched precision comparison | [Same 16 problems, seeds, template, and 16,384-token cap](followup-results.json) | NVFP4 vs BF16 accuracy 91/128 (71.09%) vs 95/128 (74.22%), mean length 7,426.66 vs 7,055.40 tokens, cap hits 3/128 (2.34%) vs 10/128 (7.81%). NVFP4 used compiled execution with 16 scheduled sequences. BF16 used eager execution with 8. |
| Qwen3.5 NVFP4 non-thinking, full length study | [64 problems × 8, 16,384-token cap](followup-results.json) | 367/512 correct (71.68%), 35/64 mixed (54.69%), 32/512 capped (6.25%). Median/mean/p90/p95/p99/max 7,754.5 / 7,574.92 / 14,485.3 / 16,384 / 16,384 / 16,384. Peak 11,747.43 MiB, 16 scheduled sequences, capacity 6.97× at 17,408 context. 121/512 outputs emitted a closing thinking tag and 0 emitted an opening tag. |
| Qwen3.5 NVFP4 thinking, first 16 | [16 problems × 8, 16,384-token cap](followup-results.json) | 12/128 correct (9.38%), 5/16 mixed (31.25%), 116/128 capped (90.6%). Median/mean/p90/p95/p99/max 16,384 / 16,091.08 / 16,384 / 16,384 / 16,384 / 16,384. Peak 11,937.94 MiB, 16 scheduled sequences, capacity 8.69× at 17,408 context. Only 15/128 outputs closed the thinking block. |
| Qwen3.5 NVFP4 greedy check | [Token IDs, logprobs, and final-answer comparisons](followup-qwen35-nvfp4-greedy.json) | `VLLM_BATCH_INVARIANT=1` failed with `RuntimeError: VLLM batch_invariant mode is not supported for GDN_ATTN.` With it off, 3/3 token sequences diverged at indices 40, 0, 73. One pair agreed on 8204, one had a parsed answer only with DFlash, and one had no parsed answer in either arm. |
| Qwen3.5 NVFP4 DFlash timing | [Matched baseline and DFlash, 32 problems × 1, 16,384-token cap](followup-results.json) | 225.37 → 507.15 tok/s (2.250×), mean acceptance length 4.513 tokens (200,328/399,161 accepted drafts over 57,023 verification steps), peak 11,127.75 → 11,934.12 MiB. Sampled accuracy 27/32 → 22/32. Both engines used 4 scheduled sequences, a 512-token prefill budget, and a 0.88 memory fraction. |
| Qwen3 NVFP4 non-thinking, first 16 | [16 problems × 8, 16,384-token cap](followup-results.json) | 39/128 correct (30.47%), 8/16 mixed (50%), 0/128 capped. Median/mean/p90/p95/p99/max 2,052 / 2,594.84 / 5,395.3 / 6,148.65 / 7,338.41 / 9,457. Native FP4 GEMM, peak 11,475.06 MiB, 8 scheduled sequences, capacity 2.56× at 17,408 context. |
| Qwen3 NVFP4 thinking, first 16 | [16 problems × 8, 16,384-token cap](followup-results.json) | 86/128 correct (67.19%), 4/16 mixed (25%), 39/128 capped (30.47%). Median/mean/p90/p95/p99/max 10,506 / 10,787.16 / 16,384 / 16,384 / 16,384 / 16,384. Peak 11,936.71 MiB, 8 scheduled sequences, capacity 2.82× at 17,408 context. All 128 outputs emitted an opening tag and 89 closed the thinking block. |
| Qwen3 greedy checks | [NVFP4 token comparison](followup-qwen3-nvfp4-greedy.json) · [BF16 token comparison](followup-qwen3-bf16-greedy.json) | The baseline and DFlash produced identical token IDs on all three prompts at both precisions (0/3 differences each). Both pairs ran with `VLLM_BATCH_INVARIANT=1`. |
| Qwen3 NVFP4 DFlash timing | [Matched baseline and DFlash, 32 problems × 1, 16,384-token cap](followup-results.json) | 347.21 → 766.34 tok/s (2.207×), mean acceptance length 4.850 tokens (60,727/236,610 accepted drafts over 15,774 verification steps), peak 11,661.00 → 11,456.50 MiB. Sampled accuracy 12/32 in each arm. Both engines used 4 scheduled sequences, a 512-token prefill budget, and a 0.88 memory fraction. |
| Follow-up environment | [Hardware capture](environment.json) and [per-run package versions](followup-results.json) | RTX 5070, 12,227 MiB visible, SM120, driver 621.01, Ubuntu 24.04 WSL2. vLLM 0.32.0, PyTorch 2.13.0 with CUDA 13.0, Transformers 5.19.0, and Math-Verify 0.9.0. |
| Recovered BF16 memory limits | [Exact startup errors and failed run settings](followup-results.json) | The compiled 17,408-context baseline required 0.63 GiB of KV cache and had 0.49 GiB available. The initial 4,608-context DFlash greedy run needed 0.74 GiB and had 0.33 GiB. Eager execution and smaller prefill budgets preserved both requested output caps. |
| Final audit | [Raw archive checksums, metrics, and errors](followup-results.json) | Math-Verify rescoring reproduced all 1,152 accuracy labels from the nine sampled benchmark runs. The original logs recorded 11 `Timeout during parsing:` warnings with no parsed answer, including 5 in the Qwen3.5 BF16 precision run, 5 in the Qwen3.5 NVFP4 non-thinking length run, and 1 in the Qwen3.5 NVFP4 DFlash timing arm. |

### Follow-up measurement settings

The long runs use a 16,384-token output cap, 17,408-token context, target
sampling at temperature 1.0 and top-p 1.0, and seed `42 + dataset row index`.
The length comparison uses eight samples per prompt. The original tokenizer
renders each mode with `enable_thinking` set explicitly. Scoring requires a
boxed answer after the last closing thinking tag when one appears. A response
that reaches the cap inside the thinking block has no final answer to score.

The timings use one sample per prompt and the same first 32 DAPO problems in
both arms. Throughput divides returned output tokens by the sum of generation
wall times after the excluded warmup. Reported concurrency is the KV-cache
capacity at full context. The scheduled sequence limit controls the number of
requests the engine attempts to run together. Peak memory is sampled device
memory, including the display workload. The Qwen3.5 drafter proposes up to
seven tokens per verification step. The Qwen3 drafter uses the 15-token setting
from its [model card](https://huggingface.co/z-lab/Qwen3-4B-DFlash-b16).

The greedy checks use temperature 0, a 4,096-token cap, and the same three
prompts as the initial report. `VLLM_BATCH_INVARIANT=1` worked for Qwen3. The
Qwen3.5 check records results with it disabled after the GDN attention error.
The Qwen3.5 timing accuracy counts come from 32 independently sampled
completions per arm and are reported alongside the separate greedy check.

Use the Q2 environment above and fetch the pinned [NVFP4 snapshots](followup-models.json)
alongside the original model snapshots. Run `followup.sh` with a unique tag and
the arguments in the [run settings](followup-results.json). Use
`MAX_JOBS=1 FLASHINFER_NVCC_THREADS=1` for the first SM120 kernel build. Once
models and tokenizers are cached, `HF_HUB_OFFLINE=1` keeps replay launches local.
Run `python benchmarks/q2-prelim/followup_export.py` to check the saved archives
and rebuild the measured results.
