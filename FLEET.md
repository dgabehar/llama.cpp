# Fleet-specific notes (dgabehar/llama.cpp fork)

This file exists only on this fork (`dgabehar/llama.cpp`) -- it does not
exist upstream, so it carries zero rebase-conflict risk, unlike `AGENTS.md`
and `CLAUDE.md` which are shared with `ggml-org/llama.cpp` and get replayed
through on every rebase. Put fleet-specific operational knowledge here, not
in those two files.

## What `fleet-patches` is

The `fleet-patches` branch = current `upstream/master` + this fork's own
patch commits on top. It's what `home-infrastructure`'s
`deployments/llamacpp-rpc/image/Dockerfile` pins its `LLAMACPP_REF` build arg
against (a specific commit SHA, never the floating branch name). See that
repo's `deployments/llamacpp-rpc/AGENTS.md` for the image-build side of this
workflow (CI-verifies a `LLAMACPP_REF` bump, don't pre-build locally).

Upstream syncs are manual: merge an `upstream-sync-YYYY-MM` branch into this branch (see "Upstream sync"
below). The old `.github/workflows/sync-with-upstream.yml` (weekly rebase + force-push) and
`.github/workflows/sync-fleet-patches.yml` were disabled once the branch became merge-based, and
`sync-fleet-patches.yml` was removed on 2026-10-08 (mirror patch 0090) -- a rebase + force-push would
clobber the merge history. `fleet-patches/regenerate.sh` needs `BASE=<last merged upstream sha>
TIP=origin/fleet-patches EXCLUDE=<old pre-landing tip>` on this branch (see the script header):
`BASE=0a59041a37667478c8dd35f5b37ed264455372ef` (BASE = the upstream commit last merged; 2026-12-08 sync). The 2026-11-04 and 2026-11-10 mirrors (345 and 347 patches) were generated *without* `EXCLUDE`; with `EXCLUDE=38773736370e66abffbdb1af4805612055e87953` the old pre-landing lineage is left out and the mirror shrinks to ~120 patches.

## K2 fixes after the adoption (added 2026-10-08)

Fork PR #16 (mirror patch 0088), found by Dawn QA on the K2 canary and identical on the old image:
- `tool_choice:"none"` with tools offered leaked `</ifm|think_faster>` into `content`: the non-streaming result
  (`tools/server/server-task.cpp`) fell back to the raw text when the parsed message was empty. A result that went
  through `update()` now always uses the parsed message (chat, responses, anthropic).
- A runaway `<ifm|tool_calls>` loop to `length`: the lenient K2 grammar (`common/parsers/k2-horizon.cpp`) allowed
  unlimited argument slots per call; it now allows one per parameter, so the call must close.
- `/slots/<bad id>?action=save|restore|erase` wrapped out-of-range ids (`id % n_slots`) and saved a real slot; ids
  outside [0, n_parallel) now return 400 (`tools/server/server-context.cpp`).
Fork PR #17 (patch 0089): `-Werror=missing-field-initializers` in the empty-reply guard init (`common/sampling.cpp`)
failed the gcc arm64 CI build. Fork PR #18 (patch 0090) removed the disabled sync workflow. A 482-char hex tool
argument that never completes is model repetition (offline grammar check accepts it), not a parser bug.

## tool_choice none, all templates (added 2026-10-22)

**Tools are not rendered under none (later 2026-10-22, decided by Doug).** Real-model QA (home-infrastructure PR #469,
`docs/qa/toolchoice-none-real-model-2026-10-22.md`) found that with the tools still in the prompt small models (Qwen3.5
0.8B/4B) wrote the call in other markup (`<tool_code>`, `<function_call>`, `<function=call>`, `<tool_response>`) that
no opener cut catches. `common_chat_templates_apply_jinja` now renders without the tools list under none, like other
servers; the tool-use template is still picked, so a history with tool calls and results renders as before. K2-Horizon
first kept the tools (its parser drops a call itself), but that gave an empty reply: live QA 2026-10-23 saw
`content: ""` for a tool-worthy question, because the model opened a call, the K2 parser stopped generation at the
opener and dropped it. K2 now omits the tools like every template (patch 0108) and its `drops_calls_under_none` opt-out
is removed (patch 0109), so it takes the generic none path (opener cut and ban); a call written while "thinking" would
otherwise leak into `reasoning_content`. `test_tool_choice_none_omits_tools` checks every template in `models/templates`
(the tool definition is gone, none renders wherever the no-tools prompt renders) and a Qwen3.5 and a K2-Horizon history
with a call and its result; `test_k2_tool_choice_none_cuts_calls` covers K2 calls under none.
The session's drop/cut/ban below stays as the safety net for a model that
imitates a call from the history.

Found by QA on Qwen3.8-Flash-Next and Qwen3.8-27B, same class as the K2 leak above: with tools offered and
`tool_choice:"none"` the raw `<tool_call>...</tool_call>` block came back as `content`. The tools stay in the prompt, so
the model still opens a call, and every template's content-only parser under none returned it verbatim (an audit of
`test-chat`'s tool-call cases: ~20 dedicated parsers leaked the call or threw a parse error, e.g. gemma4, deepseek
v3.2/v4, minimax-m3, kimi-k2, lfm2, ling3, ministral3, minicpm5, muse, llm-jp, command-r7b, cohere2moe).

Fix, in one place (`common_chat_session`, which the server and every template route through): under none the reply is
still parsed by the template's none parser (so a reply with no call is exactly what none gave before), its content cut
at the first call opener (and its reasoning too when the reasoning block is never closed, DeepSeek V4, whose
`<｜DSML｜tool_calls>` is both a thinking end tag and the opener); a template tool tag right before the call goes with
it (Kimi-K2's `<|tool_calls_section_begin|>`); text after the call is kept from the auto parser's content (Ling 3); a
partial opener or tool tag is held back while streaming. If the none parser fails on the call (muse, cohere2moe, ...) the tool_choice auto
parser's message is used without its calls. Every call opener that is one special token is banned (-inf logit bias),
so the call is not generated at all. Only when every opener is tag-like (`<...`, `[...`, contains a tag, or a harmony
pattern set anchored on `<|...|>`) or one special token; only word openers and `<|`-anchored patterns cut (anchors
kept, so harmony's `^\s+to$` never cuts prose). K2-Horizon has no opt-out any more (patch 0109 removed `drops_calls_under_none`): it takes this path, and also
cuts its Kimi-form openers (`common_chat_params::extra_call_openers`, no grammar trigger).

Still content-only under none (opener is ordinary text, so a call is returned as content, as before): command-r-plus
(`Action:`), firefunction-v2 (`functools`), functionary v3.2 (`>>>`), Llama 3.2 (a bare JSON object, upstream #32497
test cases). None is in the fleet.

Since upstream #29307 (2026-12-04 sync) several parsers build a scanning grammar with no `grammar_triggers`. The
session then takes the openers from the trigger rule starts (`common_peg_arena::trigger_starts()`); muse-glimmer has no
trigger rule and sets `extra_call_openers`.

Checks: `test-chat` runs every complete tool_choice auto case again under none and requires no call, no opener in
the content and the auto case's content (whitespace-trimmed; an unclosed reasoning may keep it as reasoning), runs every reply with no call under none against the template's own none parser (both streamed byte by
byte), and fails unless the content-only templates are exactly the three above;
`test_tool_choice_none_suppresses_call_opener` checks the ban on the repo's gemma-4 vocab, and on a real Qwen vocab
when `TEST_CHAT_QWEN_GGUF=<any Qwen3.5/3.8 gguf>` is set (vocab-only load).

## Realtime context overflow (added 2026-12-04)

- A realtime conversation that did not fit the context aborted the server (`GGML_ASSERT` in `send_error`: a realtime
  task holds no tokens). The size now comes from `server_realtime_slot::n_needed`.
- The realtime `error` event of a context overflow has `n_prompt_tokens` and `n_ctx`.

## Literal input tokens (added 2026-12-04)

`--literal-input-tokens` (off by default; meant for `qwen4-35b`): a control token written in request input is tokenized
as text, or the request is refused where the text cannot be kept (speech, reasoning budget texts). The covered paths and
the limits (among them `/apply-template` followed by `/completion`) are in `tools/server/README.md`, "Literal input
tokens". Parts:
- `common/jinja`: string operations and object keys keep the input mark of each byte. This also runs with the flag off;
  rendered text was compared with base `87477b76a` (every template in `models/templates` with five requests, and 44
  string expressions): no difference.
- Flag-off render changes, all to match Python Jinja: `indent` keeps leading empty lines (and indents an empty string
  with `first`), `capitalize` and `title` treat a concatenated string as one string, and `title` (also the `.title()`
  method) starts a word after Unicode white space or one of `-({[<`. Letter case still changes for ASCII only. The
  comparison above is older than the `indent` and `title` changes.
- Other paths: `server_decision_context` (`/v1/systemone`), `format_prompt_rerank`, `handle_tts_impl`. On an upstream
  sync check that new decision prompt paths use `tokenize()` / `tokenize_mtmd()`.
- `common/chat.cpp`: `common_chat_literal_segments` / `common_chat_tokenize_segments` cut and tokenize the prompt;
  `mark_continued_message` marks a continued message for every parser and refuses one it cannot place.
- `llama_tokenize_part` (`include/llama.h`, `src/llama-vocab.cpp`): fork-only API, tokenizes text that has other text
  before it (no BOS/EOS, no new space prefix). `mtmd_tokenize_joined_parts` uses it. On an upstream sync check that the
  SPM and BPE paths of `llama_vocab::impl::tokenize` still honour `is_part`.
- LSTRIP/RSTRIP tokens are not applied across a join. `llama-vocab.cpp` sets them only for Phi-3 and some embedding
  vocabs (mask token); `ggml-vocab-qwen35.gguf` has none.
- Cost, CPU, workstation, qwen35 vocab, 216K-token history of 605 parts: no tags 246 ms to tokenize, plus 259 ms for the
  literal check; with tags 292 ms plain against 587 ms literal.

## Fleet patch maintenance (added 2026-09-15)

Every fork-exclusive commit on `fleet-patches` is also mirrored to a
`git format-patch` file in `fleet-patches/*.patch` (a real directory in this
repo, same name as the branch -- don't confuse the two). The git branch is
still the source of truth; the files exist so a patch survives without a
live clone of the branch, and so a rebase conflict has something static to
work from instead of only `git show` on a branch mid-rebase.

**After adding, amending, or squashing any fork-exclusive commit**, run
`fleet-patches/regenerate.sh` and commit the result in the same PR/commit as
the code change -- the mirror is not automatically kept in sync.

**Adding a new patch**: commit it same as any of the existing ones (see
`git log --oneline origin/fleet-patches --not upstream/master` for the
current set) -- own commit, real commit message with root cause +
reproduction + fix rationale (see any existing patch for the house style),
`Assisted-by: Claude Sonnet` not `Co-Authored-By:` per `AGENTS.md`'s hard
rule for this repo. Regenerate the mirror afterward.

**No `git push`/PR without Doug's explicit go-ahead each time** -- this
applies to this fork too, not just upstream contributions (`AGENTS.md`'s
push/PR restriction is written for upstream, but this fork follows the same
discipline by standing convention).

## K-pool layout cost under speculative decode (cherry-picks, added 2026-12-02)

Both cherry-picks are upstream since the 2026-12-04 sync; the fork keeps only the `seq_rm` refusal and the extended
tests below.

On gabesrv10, Qwen3.8-Flash-Next (qwen4exp) with speculative decode left the GPU idle 43% of the time: each rejected draft
is a sequence edit, and `kpool_layout_update` rebuilt the whole k-pool layout, a cost linear in context. Measurement:
home-infrastructure `docs/work-in-progress/Vulkan-AMD-Optimization/TRACK-vulkan-amd-stats.md`.

Cherry-picked from upstream, both without conflicts, ahead of the next sync (drop in favor of upstream's copy then):
- `08a9b3589` (#32137): an edit after `pos_min` keeps the layout before the edited position.
- `6792507b7` (#32519): the indexer scores only the pools of the ubatch's sequences.

Fork commits: `4c2b9bf62` (#32137) and `74a08fb53` (#32519), mirrored as patches 0350 and 0351 ; the review follow-up below is patch 0352 (mirror = 352 patches).
Rollback anchor: `93a546f15`.

No semantic conflict with fork changes: only these two commits change `src/llama-memory-hybrid-idx.*` after the
`202c1a229` base, the fork has no patch on those files, and a state restore still stales the whole sequence.

Checked on CPU: `ctest -LE model` 71/73 (`test-conversion-fp8` and `test-kv-cache-scales` need `torch`, not installed);
`test-llama-archs` all 151 pass, with the new draft rollback check for qwen4exp and glm5-next. With a temporary assert, the
updated layout matched a full rebuild in a random mix of rollbacks, `seq_rm`, `seq_cp`, `seq_keep` and state save/restore
(unified and per-stream) on a random qwen4exp model. Mean `kpool_layout_update` time after a rollback, same model:
239 us -> 4.3 us at 7K cells, 1317 us -> 5.3 us at 32K cells. These timings are CPU only, on a random model. The build
type, the host and the timing harness were not recorded, and the temporary assert and harness are not in the tree.

`test-llama-archs --kpool` (ctest `test-llama-archs-kpool`: drafts with partial accept, sequence edits, shared contexts,
top-k 131072 and 8) passes 20/20 on CPU (2026-12-03). Mutation check: with the staling in `seq_rm` removed, the edits
check fails at top-k 8 for both models. The qwen4exp test model reacts weakly to block selection, so its limit is 1e-9.

Fork change on top: `seq_rm` refuses (returns false) a removal in a qwen4exp sequence that leaves a hole before cells
shared with another sequence. Before this, removing 4 tokens from the middle of a `seq_cp` copy overwrote a pooled key
and changed the output of the source sequence.

Flash run 2026-12-03 (8060S): Vulkan `--kpool` is correct, but qwen4exp needs a Vulkan limit (about 2e-07, same as a
build that always rebuilds). Perplexity and speculative parity match. Fleet spec bench 1.015x. 140K tg 1.096x. Idle share
at 140K 15.1% to 4.6% (the bench did not reproduce the 43% production idle). Save/restore text differs from live text in
the deployed build too. The 2 active slot throughput gate failed as written, but the control build also varies run to run.
Numbers: home-infrastructure `TRACK-vulkan-amd-stats.md`.

## Upstream sync 2026-12-08 (merged upstream `0a59041a3` = b13457, added 2026-12-08)

Branch `upstream-sync-2026-12-08`: `git merge upstream/master` into `fleet-patches` @ `5904bff61` (118 upstream commits
since `c3e91d61a`; merge commit, no rebase). Rollback anchor: tag `pre-merge-2026-12-08`. Brings for Qwen4:
#33778 (MTP hidden state normalized over the full hc*n_embd width, the GGUF stores it flat so no re-conversion;
upstream reports better draft acceptance), #33702 (MTP projection as one matmul), #33853 (fused QKV), #34101 (context
checkpoints thinned by the min-step spacing on hybrid models), #33777 (slot prompt cleared after a failed decode),
#33948 (single Anthropic text blocks normalized for prompt caching), #33800 and #33267 (Vulkan vision encoder on
RDNA3/4, flash attention split_k).

**Conflicts (4 files, resolved against upstream's new structure):**
- `common/chat.cpp`, `chat.h`: `common_chat_prompt_part` has a `mark` bitmask (`COMMON_CHAT_MARK_INPUT`,
  `COMMON_CHAT_MARK_MEDIA`) instead of `is_input`. `substr()`, `common_chat_literal_segments()` and the tokenizers use it;
  literal segments carry `COMMON_CHAT_MARK_INPUT` only, so a media-marked input part still joins its neighbours.
- `server-common.cpp`, `server-context.cpp`: upstream tokenizes chat media in `process_mtmd_chat_prompt()` with a
  per-request media marker. `--literal-input-tokens` passes its segments into it (`literal_segments`), cuts each at that
  marker, sets `parse_special` off for input text and uses `mtmd_tokenize_joined_parts` (adjacent text parts stay one
  text). `process_mtmd_prompt()` keeps its `segments` argument for the other callers (rerank, decision). The
  count-tokens route does the same.
- `qwen3-coder.cpp`: our string-argument delimiter comment and upstream's empty-string lead (#33772) both kept.

**Fork patches the merge broke without a conflict, fixed in the merge commit:**
- `create_checkpoint()` (ours takes an absolute `n_tokens_ckpt`): upstream's new min-step thinning (#34101) used
  `n_tokens_cur`; it now uses `n_tokens_ckpt`. Compile error, not a silent bug.
- Every other `is_input` use (`server-decision.cpp`, `server-realtime.cpp`, `test-chat.cpp`, `test-literal-input.cpp`).

**Checks (CPU only, Vulkan build compiled, no GPU compute):** build clean; ctest subset (chat, chat-peg-parser,
chat-auto-parser, chat-template, literal-input, server-component, jinja, peg-parser, reasoning-budget,
empty-reply-guard, sampling, grammar, json-schema, arg-parser, mtmd, kv-cache) 20/20, `test-chat` includes the K2 blocks
and `test_k2_guard_fields`; `test-llama-archs -b CPU` all 163; `LLAMA_STATE_SEQ_VERSION` stays 4 and
home-infrastructure's `test-slot-state-version-pin.py` passes; no flag was removed or renamed in `common/arg.cpp`
since `c3e91d61a`, so every `extraArgs` flag in the values files still exists. The mirror regenerates to the same 130
patches. Server pytest without the slow tests (`GGML_VK_VISIBLE_DEVICES=1`, the NVIDIA card only): 737 passed, 7 skipped,
2 failed. The two (`test_n_probs_post_backend_sampling`, `test_grammar_drafts_unless_no_spec_grammar`) fail the same way
on pristine upstream `0a59041a3` on that GPU, and pass on the CPU backend and on the pre-merge fork binary: an upstream
Vulkan numerics change on NVIDIA, not the merge. Not checked on AMD. **Not run:** a Qwen4 model, the slot save/restore
proof, anything on an AMD GPU, the draft acceptance rate.

## Upstream sync 2026-12-04 (merged upstream `c3e91d61a` = b12994, added 2026-12-04)

Branch `upstream-sync-2026-12`: `git merge upstream/master` into `fleet-patches` @ `4a0b1606f` (720 upstream commits
since `202c1a229`; merge commit, no rebase). Rollback anchor: tag `pre-merge-2026-12-04`. Brings #33626 (qwen4),
#31669 (GDN replay instead of rollback), #28841 (recurrent states read in place), #29307 (token aware chat parsing),
#32154 (server slot scheduler), #31323, #30190.

**Conflicts (22 files, resolved against upstream's new structure):**
- `ggml.h`, `ggml.c`, `ggml-rpc.h`: `GGML_OP_SSM_CONV_SPLIT` stays last, `GGML_OP_COUNT` 102, RPC protocol major 11
  (upstream), patch 1 (fork). `include/llama.h`: upstream pruned the deprecated declarations.
- `ggml-rpc.cpp`: fork multi-client server on upstream's request checks (`rpc_check_*`) and typed helpers. Also fixes a
  fork bug: `comm_init` read a per-device backend that was still null before the first compute (always with
  `--serialize-compute`).
- `ggml-vulkan.cpp`: upstream's narrow-N tiles (#31990) moved into the fork's occupancy tile selector.
- `llama-mmap.cpp`, `llama-model.cpp`: both sides kept.
- `delta-net-base.cpp`, `qwen4exp.cpp`: upstream removed the non-fused GDN and replaced rollback snapshots by replay for
  these models, so the fork's per-slot snapshot loops are dropped. With `rs_replay` the upstream path is used as is;
  without it the fork's `ggml_ssm_conv_split` path stays (`build_state_conv` picks the op). `zonos3` ported.
- `gpt-oss.cpp`, `k2-horizon.cpp`, `qwen3-coder.cpp`: fork behaviours on upstream's token parsers. Qwen4's compact
  think block is upstream's; the reasoning still ends only at a real `<tool_call>\n<function=` opener.
- `server-task.*`, `server-context.cpp`: upstream moved the prompt cache and slot selection to `server-slot-sched.*`.
  The disk spill hooks (`on_evict`, `lcp_best`, now lora aware, `keeps_enough`) moved with it; the disk lookup and
  `prompt_cache_save` now run from `update_prompt_cache` and `cache_idle_slots`. Upstream already returns a busy slot
  untouched.
- Tests: both sides kept; the k-pool rollback check is the fork's superset of upstream's.

**Fork patches the merge broke without a conflict, fixed on top of the merge:**
- Conv split + #28841: `build_rs` now returns a view of the cache row, and the split path stores the new tail into that
  row before the conv reads the history. Wrong logits after every ubatch of `qwen35`, `qwen35moe`, `qwen3next`,
  `qwen4exp`, `clover-moe`, `zonos3` without `rs_replay` (no speculative decoding). The split path now gathers a copy.
  New `check_split_decode` in `test-llama-archs` fails without the fix. Note: ctest only runs `--kpool` and the model
  generators; run `build/bin/test-llama-archs -b CPU` on every sync.
- `tool_choice:"none"` drop/cut/ban did nothing for parsers that now have a scanning grammar (see that section).

**Only in the merge commit (`64100edd4`), so not in the patch mirror:** the `comm_init` fix in `ggml-rpc.cpp` (above)
and `common_peg_arena::trigger_starts()` with its use in `common_chat_session`. Re-check both on the next sync.

**Cherry-pick on top: upstream PR #33710** (`dd9dcae6f`, open upstream at the time). Since #31028 `qwen4exp` builds the
hc_post weights as `2*sigmoid(inject)`, so Vulkan's `HC_POST_GATE` fusion no longer matched; the PR adds the
`SIGMOID -> SCALE -> DSV4_HC_POST` pattern and `test-backend-ops` cases. The author measured decode +3.1% (d0) and
+1.2% (d8192) on an R9700 over Thunderbolt. Built here; not run on a GPU and not measured on the fleet. Drop it when
upstream merges it.

**Behaviour changes to know:**
- With speculative decoding (`n_rs_seq > 0`) these models use upstream's replay path, which materializes the conv input:
  the `SSM_CONV_SPLIT` gain only applies without it. Not measured, not extended into the replay path.
- `LLAMA_STATE_SEQ_VERSION` stays 4, but with `rs_replay` the recurrent state layout differs from the deployed build
  (row sizes, `rs_pend`, pending rows). Read from code, not tested: slot files of the old build will not restore and the
  version gate does not keep mixed nodes apart. Flush `slotSavePath` on rollout and rollback (runbook section 6).

**Qwen4 (qwen4exp):** the dense FFN path applies when the model has no experts at all (`n_expert` is model wide).
The Qwen4-35B-A3B GGUFs are MoE (256 experts, all 41 blocks), so they take the MoE path. `test-llama-archs` now runs
qwen4exp both dense and MoE. No Qwen4 GGUF was loaded in these checks.

**New upstream workflows (keep disabled):** `ci-self-hosted-hrx.yml`, `ui-chat-publish.yml`, `ui-lib-publish.yml`,
`ui-storybook.yml`. home-infrastructure's image `HF_UI_VERSION=b12274` should become `b12994` with the bump.

**Checks (CPU, no GPU; build with Vulkan and RPC on, UI off):** ctest without the model tests 80/82 (the two failures
are Python tests that need `torch`); `test-llama-archs -b CPU` all 163 architectures; server pytest without the slow
tests 694 passed, 8 skipped, 2 failed (`test_no_ui`, `test_access_static_assets_without_api_key`: 404 because the UI
was not built); home-infrastructure's `test-slot-state-version-pin.py` passes. Rerun after the #33710 cherry-pick: the
build (Vulkan backend and `test-backend-ops` included) is clean; ctest without the model tests 79/82, where
`test-rpc-client-timeout` hit `bind: Address already in use` on its stub port and passed on rerun; `test-chat` and
`test-llama-archs --kpool` pass; `test-llama-archs -b CPU` all 163. Server pytest was not rerun. **Not run:** anything
on a GPU, a real Qwen4 model, and the comparison of `llama-server --help` with the chart's `extraArgs` (checklist
item 5).

## Upstream sync 2026-11-10 (merged upstream `202c1a229`, added 2026-11-10)

Branch `upstream-sync-2026-11-10` (worktree `.worktrees/2026-11-10-d5271ec7-upstream-sync`): `git merge upstream/master`
into `fleet-patches` @ `d50c868ea` (merge commit, no rebase, no force-push; 433 upstream commits since the 2026-10-23
merge `36e36e63a`, 1231 files changed). Rollback anchor: tag `pre-merge-2026-11-10`. Mirror = 347 patches (two new:
0346, 0347; regenerated with `BASE=202c1a229f5a83d1c9d758ed0f2d43760fa4bab0 TIP=HEAD`, no `EXCLUDE`).

**Conflicts (15 files, resolved against upstream's new structure):**
- `ggml/include/ggml-rpc.h` / `ggml/src/ggml-rpc/ggml-rpc.cpp`: `RPC_PROTO_MAJOR_VERSION` -> 9 (upstream's "RPC: Improve
  loading times"), `RPC_PROTO_PATCH_VERSION` -> 1 (upstream's new patch base 0 + 1 for the fork's extra
  `GGML_OP_SSM_CONV_SPLIT`). `set_tensor` re-derived on upstream's new streamed-recv body with the fork's atomic
  cache-write kept. `comm_init`'s bound check took upstream's generalized N-way form. A stale duplicate `comm_allreduce`
  definition on the fork's conflict side (referencing a removed `state.peer` field) was deleted outright; the real,
  already-auto-merged definition using `state.allreduce_fn`/`state.backend_comm_ctx` was the only one kept.
- `ggml/src/ggml-vulkan/ggml-vulkan-types.h`, `ggml-vulkan.cpp`, `vulkan-shaders-gen.cpp`: additive, both concat
  pipeline families kept (upstream's `concat_transpose_*`, 2D-only, tried first; the fork's `concat_tiled_*`, for
  `ne[2]`/`ne[3]` > 1, as fallback). Submit-batching sizes from the current graph's flops (the fork's own fix, since
  upstream's conflicting side still referenced `last_total_flops`, a field the fork had already deleted) fed into
  upstream's new small-graph-skip optimization.
- `tests/CMakeLists.txt`: upstream moved `test-llama-archs`/`test-generate-models`/`test-llama-context`/`test-fusion`
  out of the Windows-shared-lib conditional (a TODO the fork's own pre-merge text already named); re-inserted the
  fork's `test-state-capture` registrations into the new unconditional location.
- `tools/rpc/CMakeLists.txt`: additive, fork's `test-rpc-server-multiclient`/`test-rpc-client-timeout` kept alongside
  upstream's new `test-rpc-unreachable`.
- `common/fit.cpp`: upstream renamed `path_model` (`const char *`) to `paths_model` (`const std::vector<std::string> &`)
  and added an `hp_nsk` (skipped-layer) parameter throughout; re-applied the fork's UMA proactive-clamp block
  (`common_fit_clamp_ctx_to_free_memory`, [mem0:e511296e]) over the new signature, dropped upstream's now-superseded
  pre-fork `n_streams > 1` re-measure block, and fixed a silent (unmarked) stale `path_model` call in the fork's own
  retry loop found by grepping the file after the marked conflicts.
- `common/common.cpp`: upstream extracted the inline fit+split-balance block into `common_fit_apply()` (also called
  by `common_measure_memory()`, which must not trigger split-balance); re-derived the fit call plus a separate
  split-balance block, and updated `common_fit_extra_model`'s field and the final model-load call to the new
  paths-based API.
- `common/peg-parser.cpp`: upstream added a `COMMON_PEG_PARSE_FLAG_COMPLETE`/`is_complete()` gate around the
  until_one_of partial-match branch; nested the fork's existing "don't prematurely close on an ambiguous partial
  delimiter" lenient-check inside it.
- `common/parsers/qwen3-coder.cpp`: upstream extracted a shared `reasoning_extracted` local keyed on a bare
  `<tool_call>` boundary; kept the fork's `REASONING_CALL_END` ("don't end reasoning only at a real call opener") fix
  instead, folding in upstream's added `\n</think>` alternative, and removed the now-unused `reasoning_extracted`.
- `common/chat.cpp`: additive, upstream's new `tts` template load and the fork's K2-Horizon startup self-check kept
  in sequence.
- `ggml/src/ggml-cpu/ops.cpp`: upstream's "rewrite concat as one row kernel for all types" (#31179) already handles a
  non-contiguous/transposed source row generically; **dropped** the fork's own inline strided-copy patch to
  `ggml_compute_forward_concat_any` as fully superseded.
- `src/llama-mmap.cpp`: upstream's conflict side was a textual-alignment artifact (empty); kept the fork's direct-I/O
  bounce-buffer fix verbatim.
- `src/models/delta-net-base.cpp`, `src/models/qwen4exp.cpp`: upstream added a generic
  `llm_graph_context::build_conv_state_store()` ([TAG_RECURRENT_ROLLBACK_SPLITS] via `ggml_set_rows`); the merge
  initially switched both files to it, but **that regresses them** (see "Post-merge regressions" below) because
  `build_conv_state_store()` needs the materialized concat(prefix, tokens) the fork's own `ggml_ssm_conv_split`
  design deliberately avoids. Reverted both to `build_conv_window()`/`build_token_cols()`.
- `tools/server/server.cpp`: textual-alignment artifact around the `start_loop()`/`clean_up()` shutdown sequence
  (present exactly once on every side); inserted the fork's `flush_prompt_cache_to_disk()` call ahead of upstream's
  trailing memory-breakdown print.
- `tools/server/server-context.cpp` (3 conflicts): upstream moved `slot.prompt.checkpoints` from
  `std::list<common_prompt_checkpoint>` (by value) to `std::list<std::shared_ptr<const common_prompt_checkpoint>>`;
  `save_slot_checkpoints`/`slot_file_save`/`prompt_cache_disk_save` kept the fork's nullable-slot, explicit-checkpoints
  signature (load-bearing for the prompt-cache-disk-spill feature, where no live `server_slot` exists) with their
  parameter and loop types updated to the shared-ptr list. The fork's `mark_captures_decoded`/`create_captured_checkpoints`
  (in-batch checkpoint capture) and upstream's new `process_realtime_slots()` sat at the same spot; kept both. The
  fork's in-batch-capture extension to the "break at last user message" checkpoint logic is a strict superset of
  upstream's simpler unconditional-break version (reduces to it when `ckpt_capture` is off); kept the fork's.
- `tests/test-backend-ops.cpp`, `tests/test-chat.cpp`: both additive (fork's `test_concat_transposed`/
  `test_qwen3_coder_arg_tags` alongside upstream's `test_concat`/`test_chat_json_depth`); kept both.

**Post-merge regressions found by `ctest` (none were flagged as conflicts):**
- `src/models/clover-moe.cpp` (upstream's new Clover MoE model) called the fork's `build_conv_state()` expecting the
  old concatenated-tensor return; ported it to `{prefix, new_tokens}` + `ggml_ssm_conv_split`, like qwen35/qwen3next
  (compile error).
- `common_prompt_checkpoint::data_tgt`/`data_dft` became `common_state_data` (a no-init-allocator vector) upstream;
  the server's captured-checkpoint, slot-save and prompt-cache-spill paths still used `std::vector<uint8_t>` in several
  places outside any conflict marker (compile error).
- `common_get_device_memory_data_with_extra` (split-balance's probe) still took a single `path_model`; ported to
  `paths_model`/`hp_nsk` like the rest of `fit.cpp` (compile error).
- `build_conv_state_store()`'s generic store assumes a materialized concat buffer; `build_conv_state`/`build_conv_state_split`
  deliberately never build one (that's the point of `ggml_ssm_conv_split`), so the initial merge resolution crashed
  `test-state-capture` on `GGML_ASSERT(a->nb[0] == ggml_type_size(a->type))` inside `ggml_view_impl` the first time a
  qwen35-dense graph ran. Reverted to the fork's own per-slot `build_conv_window()` loop (see conflict list above).
- `common/peg-parser.cpp`'s new recursion-depth check indexes `ctx.rule_depth`, which only the root `arena.parse()`
  sizes; the K2-Horizon lenient-fallback parse in `chat.cpp` starts at a rule on a fresh context, so `rule_depth` was
  empty and `test-chat` segfaulted. The rule-parser branch now grows `rule_depth` on demand.
- `tests/test-backend-ops.cpp`'s `test_ssm_conv_split_graph` cut a view from a transposed tensor and hand-patched its
  `nb[0]`; upstream's new view-bounds assert (#31584, `ggml_view_impl`) rejects that. Now cuts from the contiguous rows
  and transposes, like `build_token_cols`.
- `tests/test-llama-context.cpp` runs four model threads in one process with `fit_params = false` to avoid swapping a
  stack-local log callback from a non-owning thread; `--split-balance`'s default (`auto`) memory probe does the same
  swap and crashed the run. The test now also sets `split_balance = 0` (`COMMON_SPLIT_BALANCE_MEMORY`).

Fixed in commits `ea3f2dc9a` and `7571530fa` on top of the merge commit `d50c868ea`.

**Checklist item 5 (fleet flag list) also updated in this same edit** -- see item 5 below; re-extracted from
home-infrastructure's values*.yaml/templates with the corrected `rg` invocation (the previous command used `-h`,
which in ripgrep 14 means "show help," not "no filename" -- it had been printing ripgrep's own usage text, not any
real flags, so the list below is the first one actually drawn from the fleet's files rather than carried over by
hand). Every extracted flag confirmed present in the new `llama-server --help`.

**Checks:** `LLAMA_STATE_SEQ_VERSION`/`LLAMA_SESSION_VERSION`/`*_FLAGS_*` unchanged in `include/llama.h`. KV-cache
`state_write`/`state_write_meta`/`state_write_data`/`state_read*` bodies in `llama-kv-cache.cpp` are byte-identical
between `36e36e63a` and `upstream/master` (diffed function-by-function). `llama-memory-recurrent.cpp`/
`llama-memory-hybrid*.cpp`/`llama-kv-cache-iswa.cpp` changed only constructor plumbing for a new `no_alloc` parameter
and an `rs_max`-bounded rollback window, not wire format. `llama-context.cpp`'s `io_magic` (`0xaf143cd8`) and the
`/slots`/`/props` JSON keys the fork's SCKP appendix and `litellm_custom_callbacks.py` depend on are unchanged.
`ggml.h`'s `GGML_OP_COUNT` is unchanged (both fork ops already counted from the 2026-10-23 sync); no new RPC op
`static_assert` bump needed. K2: `test-chat`'s K2 blocks and `test_k2_guard_fields` pass, startup log `K2-Horizon
parser: guard inert=6 hold=10` (no specialized parser pre-empts the fork's K2 handling).

**Verified (Vulkan `GGML_VULKAN=ON GGML_RPC=ON` build, tests on; NVIDIA RTX 3080 Ti Laptop + Intel UHD iGPU):**
`ctest` 81/83 (the 2 failures are `test-conversion-fp8`/`test-kv-cache-scales`, both `ModuleNotFoundError: torch` in
this environment, not a merge regression). `test-backend-ops -o "CONCAT|SSM_CONV"` 587/587 on Vulkan0, Vulkan1 and
CPU. `tools/server/tests` pytest `-m "not slow"`: 483 passed, 5 skipped, 2 failed (reconfirmed in a clean rerun after
fixing this write-up below; same two tests, same counts). One failure
(`test_n_probs_post_backend_sampling`) reproduces identically on the pre-merge tip `8cc736031` -- pre-existing, not a
merge regression. The other (`test_speculative.py::test_grammar_drafts_unless_no_spec_grammar`) is new: with
`--spec-grammar` on (the fork's default), the greedy completion under a grammar now differs, token-for-token, from
plain (no-draft) greedy decode on the same prompt/seed -- both outputs are still grammar-valid, but speculative
decoding with grammar no longer reproduces what plain decode would have produced.

**CORRECTED 2026-11-10 (same-day follow-up investigation):** the first write-up above blamed `src/llama-grammar.cpp`
having zero fork code/conflicts and upstream's `48c9f08b7` rewrite of `llama_grammar_reject_candidates_for_stack`.
That attribution was wrong, disproven empirically: checking out `src/llama-grammar.cpp` *and* `src/llama-grammar.h`
from `pre-merge-2026-11-10` onto the post-merge tree (rebuild, rerun) still reproduces the exact same divergence.
`common/sampling.cpp`/`.h` (the fork's grammar-first/resample drafting logic) have zero diff between
`pre-merge-2026-11-10` and this merge's `HEAD` -- also ruled out. See "Known-fragile areas" below for the real
(verified) cause: it does not reproduce on CPU at all, and on Vulkan it is isolated to the NVIDIA coopmat1 matmul
path specifically (passes with `GGML_VK_VISIBLE_DEVICES=0` / Intel UHD iGPU, or with `GGML_VK_DISABLE_COOPMAT=1` on
the NVIDIA device; `GGML_VK_DISABLE_COOPMAT2=1` alone does not help). No fleet production node runs NVIDIA (AMD UMA
nodes only; the RTX 3080 Ti Mobile this was reproduced on is Doug's workstation GPU), so this has no known
production impact and was not mitigated (no coopmat1 disable, no upstream revert -- see "Known-fragile areas").
Not yet: production-image build, canary, Dawn QA pass, AMD-path verification (out of scope for this sync per the
task that requested it; the fleet's actual backend was not available to test against here).

## Upstream sync 2026-10-23 (merged upstream `36e36e63a`, added 2026-10-23)

Branch `upstream-sync-2026-10-23` (worktree `.worktrees/2026-10-23-upstream-sync`): `git merge upstream/master` into
`fleet-patches` @ `96cde51a3` (merge commit, no rebase, no force-push; 135 upstream commits since the 2026-10-17 merge
`ea0c4c2c8`). Rollback anchor: tag `pre-merge-2026-10-23` (`96cde51a3`, pushed). Mirror = 106 patches (one new: 0106).

**Conflicts (3, all textual):**
- `tests/CMakeLists.txt`: upstream added `LABEL` args to every test; took upstream's lines and re-added the fork tests
  (`test-empty-reply-guard`, `test-split-balance`, `test-fit-clamp`, `test-cpu-device-split`) with `LABEL behavior`.
- `tools/server/server-context.cpp`: fork `mark_captures_decoded`/`create_captured_checkpoints` and upstream's new
  `process_tts_slots` sat at the same spot; kept both.
- `tools/server/tests/utils.py`: fork `cpu_split`/`cpu_locality_sysfs_root` plus upstream `llama_cache`; kept both.

**Semantic fix (patch 0106):** upstream added `GGML_OP_TOP_K_MASK` (QSA mask, d454a204e) and the fork has
`GGML_OP_SSM_CONV_SPLIT`; `GGML_OP_COUNT` is 103, so the two `static_assert`s in `ggml/src/ggml.c` and the one in
`ggml/include/ggml-rpc.h` were bumped, and `RPC_PROTO_PATCH_VERSION` 1 -> 2 (op enum changed; `RPC_PROTO_MAJOR_VERSION` stays 8).
Both ops stay at the enum end; the fork's op is last.

**Checks:** `LLAMA_STATE_SEQ_VERSION` 4 (unchanged, deployed 4), `LLAMA_SESSION_VERSION` 11. Every flag in
`deployments/llamacpp-rpc/values-*.yaml` args is still in `llama-server --help`. K2: `test-chat` K2 blocks and
`test_k2_guard_fields` pass, startup log `K2-Horizon parser: guard inert=6 hold=10` (no specialized parser pre-empts the fork K2
handling). qwen4exp: upstream d9ee007a0 (DFlash layer inputs, `hc_stream_mean`) and d454a204e (fused QSA mask) auto-merged
with the fork's `ggml_ssm_conv_split` use intact.

**Verified (CPU-only build `GGML_RPC=ON`, no GPU):** `test-chat`, `test-chat-auto-parser`, `test-chat-peg-parser`,
`test-chat-template`, `test-grammar-integration`, `test-json-schema-to-grammar`, `test-empty-reply-guard` pass;
`test-backend-ops -b CPU -o CONCAT` 225/225 and `-o SSM_CONV_SPLIT` 136/136. Not yet: Vulkan compile of this tree, GPU parity/perf
on the 8060S (concat/ssm_conv_split A+B), MTP/DFlash smoke, slot save/restore, image CI, canary.

## Upstream sync 2026-10-17 (merged upstream `ea0c4c2c8`, added 2026-10-17)

Branch `upstream-sync-2026-10b`: `git merge upstream/master` into `fleet-patches` (merge commit, no rebase). Rollback
anchor: tag `pre-merge-2026-10-17` (`a1dc7a9f9`). `regenerate.sh` now takes `BASE=ea0c4c2c85fb183ec0fbd30a1af4e4275a18a064`
(same `EXCLUDE`); mirror = 89 patches.

**Superseded by upstream (dropped from the mirror):** `server: fix slot save/restore losing checkpoint-based cache reuse`
(vendored PR #26004 checkpoint appendix + the `.dft` companion file). Upstream now writes checkpoints and the draft state
into the slot file itself (`save_slot_checkpoints`/`save_slot_draft`); old saves with a `.dft` companion restore without
the draft state.

**Re-derived:**
- K2-Horizon parser (`common/parsers/k2-horizon.cpp`): fork lenient logic on upstream's index-based rule names
  (`foreach_function`/`foreach_parameter` now pass indexes).
- Empty-reply guard fields (`stops_after_reasoning`, `no_empty_reply_*`) travel through `common_chat_session` getters into
  the same request fields the schema reads; `common_chat_params::parser` is now a `common_peg_arena`.
- `common_chat_peg_parse` lenient fallback uses `ctx.input` (the input is moved into the parse context upstream).
- RPC: multi-client server kept; upstream `ggml/src/ggml-rpc/log.h` macros adopted (`GGML_RPC_DEBUG` is a level now).
- Vulkan `ggml_backend_vk_get_device_memory`: upstream's heap-budget clamp (#29277) combined with the iGPU host-RAM cap.
- Tests: upstream folded the state tests into `test-llama-context`; the truncated-state-file cases were ported to
  `tests/llama-context/cases-kv.cpp`; `test-chat.cpp` fork tests use `common_chat_session`.

Verified: build with `GGML_VULKAN=ON GGML_RPC=ON`; ctest `test-chat`, `test-chat-peg-parser`, `test-chat-auto-parser`,
`test-chat-template`, `test-empty-reply-guard`, `test-cpu-device-split`, `test-llama-context`, `test-generate-models`.
Not yet: GPU benchmark on the 8060S, image CI, deploy.

## Upstream sync 2026-10 (rebased onto upstream `4f5406761`, added 2026-10-06)

Branch `upstream-sync-2026-10` = upstream `4f5406761517648c23dbd60ea5ade37f77a316c9`
(`HIP: use -O0 for host code in debug builds (#29795)`, tag **b11444**; the
trial notes called it b11439, the SHA is authoritative) + 100 fork commits
(`fleet-patches/` was rebuilt from scratch; patch numbers changed, refer to
patches by subject). It was built by cherry-picking the 103 code/test fork
commits of `fleet-patches` @ `25d47f832` and skipping the ~56 mirror/FLEET.md
bookkeeping commits. Rollback anchor: tags `pre-merge-2026-10-06`
(`25d47f832`) and `pre-merge-2026-10-06-deployed` (`b16c58a80`, the deployed
`LLAMACPP_REF`).

**Dropped patches (3):**
- `ggml-alloc: finalize view init in a pass after all buft max_size splits`
  -- superseded by upstream #23671 (`ggml_backend_buft_alloc_buffer_n_default`
  initialises views inside each split item, `ggml/src/ggml-backend.cpp`). Needs
  the MTP + `--parallel 3` checkpoint-creation canary (the original
  `GGML_ASSERT(tensor->data != NULL)` repro) before it is considered verified.
- `server: fix 2 test_completion.py tests broken by test-only bugs` -- upstream
  rewrote the same assertion.
- the second copy of `server: don't update the prompt cache of a busy slot picked
  by id_slot` (hotfix cherry-pick with identical content).

**Re-derived against upstream (no behaviour change intended):** `-fit` probe/clamp
(`common/fit.cpp`) uses upstream's `n_streams` again (#29437 revert); `n_ctx_max`
stays non-const. (Superseded by the K2 adoption section below: K2-Horizon model, conversion
and tokenizer code is upstream's now, so the fork's `pytorch_model*.safetensors` fallback
in `conversion/base.py` is gone; convert future K2 weights with upstream's converter, which
takes the chat template from the HF tokenizer.) Compile fixes folded into their owning
commits: CPU locality `layer_buft` initialiser gets `.alloc_buffer_n`/`.get_alloc_size_n`
(#23671); `fs_get_cache_directory()` returns `std::filesystem::path` (#29595);
`tests/test-state-capture.cpp` fills `llama_batch` directly (`common_batch_add`
removed by the `llama_batch_ext` migration).

**New slot-save format (breaking):** upstream #28498 bumped `LLAMA_STATE_SEQ_VERSION`
3 -> 4 and `LLAMA_SESSION_VERSION` 10 -> 11 and writes two extra u32 (`n_rot_k`,
`n_rot_v`) after `v_trans`/`n_layer` in every attention KV block. v3 and v4
`.bin` files are not interchangeable in either direction; flush `slotSavePath`
on rollout and on rollback, and update `kvrepl_nstream_convert.py` before the
image bump (see checklist). The fork's SCKP checkpoint appendix (version 1) is unchanged.

## Upstream sync 2026-10 K2 adoption (rebased onto upstream `4625240437` = tag b11454, added 2026-10-07)

Branch `upstream-sync-2026-10-k2` = upstream `4625240437c6821ee5c2da99e12d4817c6a8f07f`
(`model : add K2 Horizon dense and MoVA support (#29535)`, tag **b11454**) + the fork
commits of the 2026-10 sync (base b11444) re-applied on top. Upstream's native K2-Horizon
support (model, conversion, tokenizer, EOG, chat parser) replaces the fork's copy of it;
the fork keeps what upstream does not have. `LLAMA_STATE_SEQ_VERSION` is **4 at b11444
and at b11454** (no change; `include/llama.h` has no `VERSION`/`FLAGS` diff, and
`src/llama-kv-cache.cpp` / `src/llama-context.cpp` are untouched), so the slot-save
format, `kvrepl_nstream_convert.py` and `stateSeqVersion: 4` carry over unchanged.

**K2 patches dropped (6), upstream has the same code:** `k2-horizon: adapt to
hparams.n_ff_exp API drift` (upstream reads `n_ff_exp_arr`), `unicode: add the K2-Horizon
pre-tokenizer splitter`, `tests: expand K2 Horizon unicode splitter coverage`,
`unicode: handle K2 Horizon case folding and empty input` (upstream carries all three; token
ids identical on the real 250,624-token vocab), `vocab: recognize K2-Horizon's <|ifm|im_end|>
as an EOG token` (same line upstream), `conversion: fix flake8 lint violations in
k2_horizon.py` (upstream rewrote the file).

**K2 patches replaced by upstream's (6):** `model: K2 Horizon gguf conversion code`,
`model: loading hparams and tensors in k2-horizon.cpp`, `model: K2 Horizon compute graph`,
`model: K2 Horizon compute graph adjustment and registering tokenizers`,
`model: K2 Horizon chat template and accomodate safetensors naming` (upstream's
`conversion/k2_horizon.py`, `src/models/k2-horizon.cpp`, `models/templates/IFM-K2-Horizon.jinja`),
and `chat: add K2-Horizon workaround for reasoning-tag auto-detection` (upstream's
`common/parsers/k2-horizon.cpp` detects the tag per effort). The fleet GGUFs need no
regeneration: same arch string, KV keys, tensor names and pre-tokenizer enum 61 (checked
against the official IFM Q4_K_M header; greedy and seeded output identical to the fork's
graph on a GGUF with the 7B's layout, CPU).

**K2 patches kept and re-derived onto `common/parsers/k2-horizon.cpp` (19):** the chat
tolerance (any effort's close tag, repeated open tag, tool call with no reasoning close,
optional section/call end tags, always-parallel calls, args in any order, Kimi-form calls,
stray tags and harmony delimiters, no tool markup in content without tools, complete-JSON
gate, never-throw `lenient-fallback`), the sampler guard feeds (`no_empty_reply_inert` /
`hold` / `open`, `stops_after_reasoning`) and the sampler itself (unchanged),
`k2_history_reasoning` (`common/chat.cpp`, unchanged). The autoparser K2 block in
`common/chat-diff-analyzer.cpp` and its K2-only fields are gone. Upstream's
`common/parsers/k2-horizon.cpp` is the single source for the K2 tag lists.

**Why a plain rebase is not enough (do not "simplify" this away):** upstream routes any
template containing `<|ifm|im_start|>` and `<ifm|tool_calls>` to its own specialized parser in
`common_chat_try_specialized_template`, BEFORE the autoparser runs. A rebase that keeps the
autoparser K2 block applies clean, compiles, and silently disables it: 12 of the 35 QA-proven
behaviours pass instead of 34, and the EOG-guard inputs come back empty (guard disarmed). The
fork's `tests/test-chat.cpp` K2 blocks catch the clash, and `test_k2_guard_fields` pins the
guard inputs. At startup `common_chat_templates_init` renders a K2 template once and the
server log carries `K2-Horizon parser: guard inert=6 hold=10`; home-infrastructure's
`deploy-llamacpp-rpc.yml` fails a `k2horizon7b-*` leg without that line. Fixture: `models/templates/k2-horizon.jinja` is the template the official GGUF
embeds (md5 `2aafe220`), kept only for tests; the K2 blocks run against it and against
upstream's `IFM-K2-Horizon.jinja`.

**RPC `-sm tensor` (upstream #26610, b11450, RPC protocol major 8):** async graph compute
with per-uid stored graphs conflicted with the multi-client patches (`rpc : serialize backend
compute`, `rpc : per-connection backends`, `rpc : keep one bad client from taking down the
whole server`). Re-derived: every connection owns its backends (created on first compute,
`comm_states` per connection); `--serialize-compute` keeps one shared backend per device and
now synchronizes under the device lock (async compute would otherwise let connections
interleave on it); a failed compute drops the connection (and its stored graph) instead of
asserting. `sync_all_backends` only touches the backends the connection has. Protocol major is
8, so masters and workers must run the same image (one fleet image already). Tests:
`test-rpc-server-multiclient`, `test-rpc-client-timeout`, `test-rpc-multi-server`. No RPC
worker pool is deployed today, so live exposure is low.

### Upstream-sync compatibility checklist (run on every sync, before the image bump)

Our patches must stay 100% compatible with what home-infrastructure consumes.
On every sync, diff `OLD_BASE..NEW_BASE` for the items below; any change means a
home-infrastructure artifact must change in the same series.

1. `include/llama.h`: `LLAMA_STATE_SEQ_VERSION`, `LLAMA_SESSION_VERSION`,
   `LLAMA_STATE_SEQ_FLAGS_*`. `git diff OLD..NEW -- include/llama.h | rg 'VERSION|FLAGS'`.
2. `src/llama-kv-cache.cpp`: `state_write_data` / `state_read_data` field order
   (v_trans, n_layer, then K rows, V rows) and `state_write_meta`.
3. `src/llama-memory-recurrent.cpp`, `llama-memory-hybrid*.cpp`,
   `llama-kv-cache-iswa.cpp`: `state_write*` order and what each writes (r/s
   rows, per-seq headers).
4. `src/llama-context.cpp` `state_seq_*` header (magic `ggsq`, version check,
   `.dft` companion handling) and `tools/server/server-context.cpp`: our SCKP
   appendix (`SLOT_CKPT_VERSION`, `save_slot_checkpoints`) and the `/slots`,
   `/slots/<id>?action=save|restore` and `/props` JSON keys
   (`id_slot`, `is_processing`, `n_saved`, `n_restored`, `filename`, `n_ctx`).
   Also the file-local `io_magic` (`0xaf143cd8`) in `src/llama-context.cpp`, which
   `llama_state_seq_get_data_ext` writes ahead of the seq_id: our
   `LLAMA_STATE_SEQ_IO_MAGIC` in `server-context.cpp` duplicates it, and the prompt
   cache spill (`prompt_cache_disk_evict`) refuses every entry whose first 4 bytes
   differ, so a change upstream turns the spill of evicted entries off with only a
   warning in the log (`unexpected state layout`); only the pytest
   `test_prompt_cache_disk_restores_evicted_prompt` catches it, and only when it runs.
   `git diff OLD..NEW -- src/llama-context.cpp | rg io_magic`, and check the
   `get_data_ext` output still starts with magic + seq_id (8 bytes) before the payload.
5. Flags the fleet uses (values-*.yaml `extraArgs`, chart templates): extract with
   `rg -oNI -- '(^|[\s"=,\[])-{1,2}[a-z][a-z0-9-]+' deployments/llamacpp-rpc/values*.yaml deployments/llamacpp-rpc/templates`
   in home-infrastructure (`-I`, not `-h`: in ripgrep 14 `-h` prints the help, so the previous form of this command
   printed ripgrep's own usage; the output also holds shell flags from the CronJobs, `-exec`, `-mmin`, `-type`, ...: ignore those),
   then confirm every `llama-server` flag appears in the new `llama-server --help`. Current set (extracted 2026-11-10 from
   the values files and chart templates, every one present in `--help` after the 2026-11-10 sync): `--parallel/-np`,
   `--batch-size`, `--ubatch-size`, `--ctx-size/-c` (built by the chart from `ctxSize`), `--model`, `--model-draft`,
   `--mmproj`, `-hf/--hf-repo`, `--models-preset`, `--models-dir`, `--host`, `--port`, `--api-key`, `--metrics`,
   `--embeddings`, `--pooling`, `--spec-type {ngram-mod,draft-mtp,draft-dflash}`, `--spec-draft-n-max`, `--spec-grammar`,
   `--chat-template-kwargs`, `--reasoning`, `--reasoning-format`, `--cache-ram`, `--cache-reuse` (chart default 256),
   `--slot-prompt-similarity` (chart default 0.5), `--ctx-checkpoints`, `--no-cache-idle-slots`, `--slot-save-path`,
   `--load-mode`, `--cpu-split`, `--split-balance`, `--split-workload`, `--cache-type-k/v` (`-ctk/-ctv`), `-fa`, `-ngl`,
   `--n-cpu-moe/-ncmoe`, `-ts`, `--rpc`, `--fit`, `--rope-scaling`, `--rope-scale`, `--yarn-orig-ctx`, and the sampling
   defaults `--temp`, `--top-k`, `--top-p`, `--presence-penalty`. (`--split-calibrate`, listed here before, is no
   longer passed by any values file or template.)
6. Buffer-type / backend interface (`ggml/src/ggml-backend-impl.h`), batch API
   (`llama_batch_ext`) and `common/` helper signatures: these produce compile breaks
   in our out-of-tree initialisers and tests; a clean `git merge`/rebase is not proof.
   Always build (`GGML_VULKAN=ON GGML_RPC=ON`, tests on) and run `ctest` + the
   llama-server pytest suite (`tools/server/tests`, `-m "not slow"`).
7. Conflicts are resolved against upstream's new structure, never by preserving old
   shape (operator rule); drop a patch outright when upstream made it redundant.
8. A specialized parser upstream (`common_chat_try_specialized_template`, `common/parsers/`)
   can pre-empt a fork autoparser workaround: it compiles and applies clean and the
   workaround never runs. On every sync run `tests/test-chat` (the K2 blocks and
   `test_k2_guard_fields`) and check the deploy log for `K2-Horizon parser: guard inert=6 hold=10`.

home-infrastructure artifacts to update **before** the `LLAMACPP_REF` bump lands:
- `deployments/llamacpp-rpc/scripts/kvrepl_nstream_convert.py` (`BIN_VERSION`, any new
  per-attention-block fields, `_copy_attn_section`, layout doc) and
  `tests/test-kvrepl-nstream-convert.py` fixtures; real round trip with
  `tests/kvrepl-real-restore-proof.py`.
- `slot-cache-sync` / `slot-cache-gc` CronJobs (`templates/master/`): version gate so
  mixed-version nodes do not exchange saves; plan the `slotSavePath` flush.
- `scripts/litellm_custom_callbacks.py` (consumes `id_slot`, `/slots` `is_processing`,
  slot save/restore `filename`) and the `tests/test_litellm_*slot*.py` tests.
- `values-*.yaml` `extraArgs` (flag check above).
- Then bump `LLAMACPP_REF` in `deployments/llamacpp-rpc/image/Dockerfile` (40-char SHA of
  the merged fork commit) and let CI build the image.

## QA requirement for every fork-exclusive change (added 2026-09-18)

**With every change to this fork (a new patch, an amend, a `LLAMACPP_REF`
bump into `home-infrastructure`), Murat (the `bmad-tea` test-architect
persona) must update the e2e test plan
(`home-infrastructure/docs/architecture/litellm-fleet-e2e-test-plan.md`)
and Dawn (the `bmad-dawn-qa-executor` persona) must execute that test plan
AND perform exploratory/adversarial testing beyond its written coverage.**
Standing requirement, not a one-off -- this is the loop that caught every
real regression/gap this fleet found this session (the system-message
hook's `role=="developer"` gap, the `n_parallel` cross-node replication
mismatch, the slot-action queue-timeout gap), each time on a change that
looked complete from build+unit-test success alone. Applies regardless of
how small the change looks or how confident the build/local-test result
is -- a green `tests/test-chat.cpp`/`test_slot_save.py` run is necessary,
not sufficient, evidence for a fleet-facing change.

## CPU locality-domain split ("Track A", added 2026-09-18)

New `--cpu-split auto|off` flag (default `auto`). Extends the CPU backend
device registry from a hardcoded 1 device to N, one per detected "locality
domain" -- a group of cores sharing an L3 cache slice (proxy for a CCD/die
boundary on multi-chiplet CPUs like AMD Strix Halo/gabesrv10's two CCDs).
Detection parses `/sys/devices/system/cpu/cpu*/cache/index3/shared_cpu_list`
(`GGML_CPU_LOCALITY_SYSFS_ROOT` overrides the root for testing) and collapses
to the existing single-device behavior on any monolithic die (every other
current fleet node) or any `/sys` read failure -- `auto` is a verified no-op
there, safe as the fleet-wide default. On a real multi-domain box, startup
calibration (`common_cpu_split_calibrate()`, reusing
`tools/tuning/bench.h`'s benchmark primitives) times a representative FFN
matmul per domain and weights each domain's share of CPU-resident layers
(`src/llama-model.cpp`'s `get_layer_buft_list`/`dev_layer`) proportionally,
the same `splits[]`/`upper_bound` mechanism already used for multi-GPU
`--tensor-split`. Device count is locked to real detected domains only --
no override to split finer than that (a single sequential generation's
per-token layer dependency means there's no known benefit to splitting a
shared-L3 domain further). See
`~/.claude/plans/create-a-plan-to-abundant-whistle.md` for the full design
and the "Strix Split" research artifact
(https://claude.ai/artifact/Mht44KMMnoWH8DbnVvUUYk) for the prior-art
investigation (RPC-over-loopback already works but is the wrong tool; this
is the maintainers' own previously-proposed real fix, upstream discussions
#12303 and #19102).

**Known caveat, not yet resolved**: on a real multi-domain box, a layer
whose CPU-resident tensors land on a non-domain-0 device
(e.g. `CPU1`) can trigger the existing `resolve_fused_ops`
(`src/llama-context.cpp`) device-mismatch fallback for Flash Attention --
`ggml_backend_sched_get_tensor_backend()` resolves that layer's FA fused-op
tensor to a different device than `model.dev_layer(il)` reports for the
layer as a whole, and the existing safety net gracefully disables FA for
that context rather than crashing (confirmed live on a mocked 2-domain
fixture: `resolve_fused_ops: layer 3 is assigned to device CPU1 but Flash
Attention is assigned to device CPU`). This is a real, if silent,
performance regression (FA off) on any node where this feature is both
enabled (`auto`) and actually engages a >1-domain split, not a correctness
bug -- the existing fallback is doing exactly what it's designed to do.

**Decision (2026-09-18, Doug): ship as-is.** Don't block the gabesrv10
rollout fixing this preemptively -- the whole point of Track A is measuring
instead of assuming, so let the real gabesrv10 A/B (`--cpu-split auto` vs
`off`, per the plan's verification section) show whether the split's net
gain still wins with FA off on cross-domain layers, before spending effort
on a fix that might not be needed.

**TODO: investigate co-locating a layer's fused ops with its own CPU
tensors (a `dev_layer`-level change to `resolve_fused_ops` or the per-layer
split logic) if we run into issues** -- i.e. if the gabesrv10 benchmark
shows the FA-off cost is eating into or exceeding the split's own gain.
Don't implement this speculatively; it's a real design decision, not
obvious from the code alone. Flag this caveat to Murat/Dawn explicitly when
testing this on gabesrv10 -- the A/B tok/s comparison is what determines
whether the TODO is needed at all.

## rpc-server multi-client (added 2026-09-23)

Upstream `ggml-rpc-server` served one connection at a time
(`while (true) { accept(); rpc_serve_client(); }` with `listen(fd, 1)`), and a
llama-server master holds its RPC socket for the model's whole lifetime. So
once a master connected, everything else sat in the kernel backlog: a second
master, `--list-devices` (about 127s of SYN retries, then `GGML_ABORT "Failed
to connect"`), and k8s `tcpSocket` probes. That's the root cause of the
Aug-2026 worker liveness-kill problem (the chart's `failureThreshold: 45`
workaround) and of the 2026-09-23 gabesrv10->gabesrv06 Thunderbolt test
failures. Upstream issue ggml-org/llama.cpp#28908.

Patches 0057-0061 and 0063 (see `fleet-patches/README.md`):

- **Thread per connection** (0057-0058, upstream PR #28916 cherry-picks),
  then 0059 replaces #28916's detached threads and global compute mutex
  with a tracked connection list (joined, reaped, logged with id + peer),
  `listen(fd, SOMAXCONN)`, and **per-connection backend instances**: each
  connection gets its own `ggml_backend_dev_init()` backend, so clients
  compute concurrently with no server-side lock. The device-level
  queue/submit locking in the backends (e.g. Vulkan's `device->mutex`,
  `device_submit_mutex`) handles the sharing, same as several llama
  contexts on one GPU.
- **New rpc-server flags:** `--max-clients N` (default 8, 0 = unlimited;
  over the cap the socket is accepted and closed immediately),
  `--keepalive N` (TCP keepalive idle seconds, default 30, so a vanished
  master's buffers are freed in about 60s instead of never), and
  `--serialize-compute` (fallback: one shared backend per device plus a
  per-device mutex, in case a backend proves unsafe with several
  instances).
- **One client can't kill the others** (0060): `MSG_NOSIGNAL` on send (a
  client that FIN-closed before its reply killed the server with SIGPIPE,
  exit 141), transient `accept()` errors (fd exhaustion etc.) no longer end
  the accept loop, and out-of-bounds tensors and failed graph computes now
  close only that connection instead of `GGML_ASSERT`-aborting.
  Tensor-cache writes are atomic (tmp + rename).
- **Test:** `test-rpc-server-multiclient` (0061, label `main`, UNIX only).
  Every case in it fails against the pre-fix server.

No wire-protocol change; old clients work unchanged. Still open,
client-side: the coordinator aborts when a worker dies (client half of
upstream PR #26724), and `get_dispatcher` holds its global mutex during a
blocking `connect`.

**Live results (2026-09-23, gabesrv10 master -> gabesrv06 worker over
Thunderbolt, hostNetwork raw pods, test image
`llamacpp-rpc-server:commit-2120ac537...@sha256:2e6b361d...`):**

- `--list-devices` from a second process while a master is connected:
  0.24s (was a ~127s hang, then `GGML_ABORT "Failed to connect"`).
- Two masters on one worker (Qwen3.8-27B + K2-Horizon-7B), concurrent
  chat requests: correct answers, no worker errors. Per-connection backend
  instances cost no measurable extra device memory (~28 MiB difference vs
  `--serialize-compute`).
- Dead master (flow black-holed with iptables, then SIGKILL, so no
  FIN/RST reaches the worker): dropped by keepalive after ~36s, and worker
  free memory returned to the expected level.
- Probe racing a client at the cap got the client rejected; fixed in
  patch 0063 (reap grace at the cap) with a regression test.
- Throughput, Qwen3.8-27B Q4_K_XL, ~1.9k-token prompt + 256 tokens,
  median of 3:

  | setup | pp t/s | tg t/s | load |
  |---|---|---|---|
  | gabesrv10 alone | 283 | 11.6 | |
  | split over Thunderbolt | 139 | 7.0 | 25s |
  | split over LAN (192.168.1.x) | 124 | 6.9 | 64s |
  | TB split, 2 masters concurrent, per-connection backends | 114 | 6.3 | |
  | TB split, 2 masters concurrent, `--serialize-compute` | 112 | 6.6 | |

  So: a split is much slower than one node for a model that fits on one
  node. Only use RPC for models that don't fit. Thunderbolt mostly speeds
  up loading. Steady-state speed is close to LAN, because a layer split
  only sends activations per token. With two masters the GPU is the
  bottleneck, so per-connection backends vs `--serialize-compute` is a
  wash on throughput. Per-connection backends stay the default for
  isolation, not speed.

## Speed-aware split and pipeline fixes (added 2026-09-24)

Why a gabesrv10 (8060S) + gabesrv06 (780M, RPC over Thunderbolt) split of
Qwen3.8-27B ran at about half of gabesrv10 alone: **not RPC.** A decoded
token needs one round trip and ~40 KB of inputs. A layer split runs the
devices one after another, and the default split (proportional to free
memory) put 23 of 64 layers on a GPU that is ~2.6x slower per layer for
decode and ~3.7x for prefill. Prompt processing can overlap the devices
across ubatches, but four things stopped that overlap:

1. **`GGML_VK_MAX_NODES_PER_SUBMIT=1`** (fleet env). Every node became a
   job in amdgpu's 32-job ring queue (`sched_jobs`), so `vkQueueSubmit`
   blocked and `graph_compute` turned synchronous.
2. **Vulkan sized submits from the previous graph's flops.** The first
   prompt ubatch after a 1-token decode went out node by node, which is
   the same blocking as item 1.
3. **Too many flop-sized submits.** ~110 per 512-token ubatch on the 8060S,
   so the queue filled anyway.
4. **Scheduler reallocs and checkpoint breaks.** Scheduler reallocs synced
   all backends when the ubatch shape changed. llama-server also split
   every prompt at its context checkpoints, and each break drained the
   pipeline.

Patches (see `fleet-patches/README.md`):

- **vulkan: size submits from the current graph** fixes item 2.
- **llama: restore the worst-case sched plan before large ubatches** fixes
  the reallocs.
- **vulkan: keep a graph's flop-sized submits below the job queue** (at
  most 12) fixes item 3. The weak-AMD timeout cap stays as it was.
- **llama, server: capture context checkpoints inside a batch.** New
  experimental `llama_state_seq_capture_add/get/clear`: the ubatch is cut at
  the checkpoint token, and the state is copied on the device in stream
  order. The server no longer splits the prompt for checkpoints.
  - Saves are byte-identical to the old behavior when ubatch boundaries
    match.
  - `LLAMA_SERVER_CKPT_CAPTURE=0` restores the old behavior.
  - eagle3 still splits.
- **common: `--split-balance auto|decode|prefill|memory`**, default `auto`.
  - At startup it times each device on the model's own layers (RPC devices
    over the normal protocol, so the worker needs no change; see
    "Per-layer calibration" below) and caches the result in
    `~/.cache/llama.cpp/split-balance.json`, keyed by device, model shape
    and build and re-measured after 7 days (`--split-calibrate force` to
    redo it now).
  - It picks layer counts that minimize the predicted time of a
    `--split-workload P:G` request (default 4096:256), capped by the fit
    memory projection.
  - `memory` is the old behavior, for when the model only fits split.
    An explicit `-ts` always wins.

**Results (Qwen3.8-27B Q4_K_XL, llama-server, 1.9K / 8.1K-token prompts +
256 generated tokens):**

| config | layers on 06 | pp 1.9K | pp 8.1K | tg |
|---|---|---|---|---|
| before: memory split, old binary | 23 | 164* | | 7.2 |
| `--split-balance memory` (new binary) | 23 | 175 | 185 | 6.8 |
| `auto` (default, 4096:256) | 0 | 309 | 294 | 12.0 |
| `auto`, `--split-workload 32768:16 -b 8192` (570db1ff4 only) | 13 | 261 | 312 | 7.8 |
| fit-limited (`-fitt 1024,100000`), `memory` | 23 | 172 | 184 | 6.8 |
| fit-limited, `auto` | 21 | 172 | 199 | 7.0 |

\* at 20/80, the earlier measurement. The same split with the capture and
scheduler fixes: 262.

The 32768:16 row is from 570db1ff4. From d7cd53de7 on (dominant-type and
n_batch-drain cost model), `auto` keeps that workload on gabesrv10 too.

**Before/after, measured by QA (2026-09-24, image d963996 vs b5f1d1bd,
llama-server, median of 3, drift 3%):**

| config | pp 1.9K | pp 8.1K | tg |
|---|---|---|---|
| production today: old image, memory split (23 on 06), submit env on | 138.6 | 141.5 | 6.7 |
| new image, `memory` split, capture on | 180.0 | 186.5 | 7.1 |
| old image, 20/80 | 170 | 183 | 7.9 |
| new image, 20/80 | 265 | 305 | 8.4 |
| new image, `auto` (0 on 06) | 352 | 335 | 12.2 |
| gabesrv10 alone, old image | 284 | 317 | |
| gabesrv10 alone, new image | 347 | 330 | |

**Using it in the chart:**

- A master that reaches a worker over the Thunderbolt link must run with
  `hostNetwork`. From the pod network, packets forwarded from `tb-*`
  (MTU 65520, GRO) into the Calico veth (MTU 1450) are fragmented and dropped
  (16% retransmits, pp 2.7 t/s).
- `-ncmoe`/`-ot` patterns that match no tensor of the model (the chart's
  `nCpuMoe` default on a dense model) don't disable balancing. Patterns that
  do match keep the memory split.

**In-batch checkpoint capture is for multi-device models only.** On one
device it cost 12-15% prompt speed. The worst case was the gabesrv10 router
(Qwen3.8-27B, MTP draft, `--parallel 3`, `-b/-ub 1024`), where QA measured
0.85x on 1.5K-token prompts. llama-server now captures only when the model
spans several non-CPU devices (`llama_model_n_devices_used`).
`LLAMA_SERVER_CKPT_CAPTURE=1` forces it on anyway, and `=0` turns it off.

A capture is read after the next `llama_decode()` has been submitted, and it
waits on an event instead of synchronizing the context. Slot saves stay
byte-identical to the split path.

**Direct I/O (`--load-mode dio`)** now goes through a bounce buffer where the
destination refuses DMA (EFAULT on amdgpu pinned memory). Before, the whole
file fell back to buffered reads and filled the page cache.

**MoE calibration:** MoE models are timed with `mul_mat_id` over their expert
shape. gpt-oss-20b on a 3080 Ti:

| | pp | tg |
|---|---|---|
| predicted | 1535 | 98.1 |
| measured | 1796 | 99.6 |

The dense matmul used before was off by about 2x.

**Per-layer calibration (added 2026-09-25):** the calibration times every
repeating layer kind the model has (hybrid models have several), with the
real weight shapes and types, the real expert count, flash attention at the
workload's context, and GDN (`ssm_conv` + `gated_delta_net`). It also times
a slice of the output layer, which decode runs once per token on the last
device. The layer's other ops (norms, RoPE, elementwise) are charged per
node: the fit probe records the real graph's compute node count
(`llama_graph_n_compute_nodes`) and a chain of small ops measures their cost
on each device. The fixed cost of a graph run plus readback is measured and
subtracted.

Layers are grouped by structure, not by weight types. Mixed quants vary the
types per layer: Qwen3.8 UD-Q4_K_XL has 53 type layouts over 3 structures,
which took 118 s to calibrate on a 780M worker. Each structure is timed on
its most common type layout, with decode *and prefill* scaled by the
structure's mean bytes (added 2026-09-25, pp-predict fix: prefill was left
unscaled at first, so a structure whose untimed types were the heavier ones
had its prefill rate under-measured -- both the memory-bound decode matmul
and the dequant work a prefill matmul pays scale with weight size, not just
element count). Graphs over 50 ms are timed once per round.

**Busy nodes:** after a warm-up pass each timing runs up to 4 rounds and
keeps the fastest. A load that lasts the whole calibration slows every round
alike, so the check is against the cache instead:

- `ref|<device, model, workload>`: the device's last calibration that didn't
  look busy. It is not keyed by build, so it survives image bumps.
- A new calibration more than 1.25x slower than the reference logs "probably
  busy" and is cached for 1 hour.
- On a cache hit, a device more than 1.25x faster than cached is calibrated
  again. So is one more than 1.5x slower, as before.
- After a build change, a device whose quick check is within 10% of its
  reference reuses it: about 2 s instead of a full calibration.
- `--split-calibrate force` re-measures without dropping other cache entries.

The cache is `split-balance.json` under `LLAMA_CACHE` (default
`~/.cache/llama.cpp`). The home-infrastructure chart mounts it on a node-local
hostPath (`master.calibrationCache`); in a bare container it's lost on every
restart.

Round 5 of QA found a use-after-free in `read_model_layers`: the GGUF context
was freed before the per-layer key reads, and 10 of 17 fleet starts crashed.
An ASan build with two CPU `rpc-server` workers reproduced it on every start.

Predicted vs measured on a 3080 Ti:

| model | pp | tg |
|---|---|---|
| gpt-oss-20b | 1745/1915 | 89/103 |
| Qwen3-1.7B | 8918/7088 | 209/192 |
| K2-Horizon-7B | 2305/1734 | 60/56 (was 153/56) |
| Qwen3.5-4B (hybrid) | 3960/2867 | 85/100 (was 232/96) |

pp still reads 20-40% high on three of the four; the error is similar
across devices, so the chosen split is affected less than the numbers.

**Calibration overrated a Vulkan device 6-8x under `GGML_VK_MAX_NODES_PER_SUBMIT=1`
(fixed 2026-09-25, `vk-calib-overrate` branch):** on gabesrv01 (gfx90c, where
production sets the env var as the DeviceLost mitigation above), per-layer
calibration predicted K2-Horizon-7B tg 7.1 and Qwen3.5-4B tg 10.9, while real
`llama-server` measured 0.89 and 1.63 -- `auto` put every layer on it. Root
cause: the untimed-op probe (the `t_op_tg`/`t_op_pp` chain of scale ops that
prices the layer's norms/RoPE/elementwise nodes per node) was only 64 nodes
long. On a backend that submits one command buffer per node, that's too short
to reach the same submit-queue depth a real decode/prefill graph runs at, so
it measured the cheap, unsaturated per-submit cost instead of the real one --
the same class of problem `GGML_VK_MAX_NODES_PER_SUBMIT=1`'s own fleet-wide
note above describes for pipeline parallelism, just inside calibration's own
timing instead of the real graph. Fixed by lengthening the chain to 256 nodes
(8x amdgpu's 32-job `sched_jobs` ring), which required accounting for its
tensors in `calibrate_device`'s `ggml_context` sizing too -- the untouched
budget was tight enough that a MoE model with an output layer configured
(gpt-oss-20b) overflowed it and crashed (`GGML_ASSERT` in `ggml_scale` /
`ggml_new_graph_custom`); `tests/test-split-balance.cpp` gained a regression
test for that (`test_calibrate_context_memory_budget`, a synthetic one-layer
MoE model on the CPU backend, no GPU needed). Verified on an RTX 3080 Ti
Laptop GPU (real per-node submit cost is much smaller there than on gfx90c's
weak amdgpu ring, so the predicted/measured gap the env var causes is only
~10-19%, not 6-8x, but it moves in the right direction and by roughly the
right amount for K2-Horizon-7B, Qwen3.5-4B and gpt-oss-20b); the severity on
gfx90c itself needs the cluster QA loop (Dawn) to confirm against a real
`--split-balance auto` start with the env var set.

**pp "regression" after `dd5756d58` (round 9 QA, 2026-09-26) was a QA
measurement bug, not a cost-model bug.** Round 9 (`layer-calibration-dawn-qa-
round9-2026-09-26.md` section 1, gabesrv01 master + gabesrv07 RPC worker,
`GGML_VK_MAX_NODES_PER_SUBMIT=1`) reported pp off by -74% to -93% (e.g.
K2-Horizon-7B: predicted 197, measured 50.8) on the same 3 models whose tg
the decode-calibration fix had just brought inside +8-18%. That pp figure
came from **one `/completion` call with a short, few-dozen-token prompt**
(`n_predict 64, fresh prompt`) -- `prompt_per_second` from a prompt that
short is dominated by the fixed per-request cost (slot init, batch build,
one graph submit/fence), not steady-state prefill throughput, so it reads
far below the model's real rate. Reproduced live on the identical
gabesrv01+07/r9-image setup: an 17-18 token prompt measured `prompt_per_
second` 23-73 t/s on K2-Horizon-7B and Qwen3.5-4B (matching round 9's 50.8 /
20.5 almost exactly), while a fresh, genuinely long prompt (~2400 tokens,
`cache_prompt: false`, median of 5 reps) on the *same pod, same calibration,
same placement* measured:

| model | predicted pp4096 | short-prompt (~18 tok) pp | long-prompt (~2400 tok) pp, median of 5 |
|---|---|---|---|
| K2-Horizon-7B | 202 | 23-73 (med. 72.7), matches round 9's 50.8 | 119.8-190.0 (med. 138.3, -32%) |
| Qwen3.5-4B | 309 | 23-27 (med. 27.1), matches round 9's 20.5 | 197.4-281.5 (med. 281.0, -9%) |

So with a realistic prompt the error collapses from -74%/-93% to -9%/-32% --
Qwen3.5-4B lands inside the test plan's +-25% dense bar outright, and
K2-Horizon-7B's best individual rep is -6%, with the median dragged down by
real run-to-run throughput variance on this iGPU under
`GGML_VK_MAX_NODES_PER_SUBMIT=1` (successive identical requests measured
~120 t/s and ~190 t/s in a roughly bimodal pattern, unexplained by node CPU
load, which stayed under 1.0 loadavg throughout) rather than by anything the
cost model gets wrong. Code-level suspects named for this investigation were
checked and are NOT the cause: `9ecf429da`'s `byte_scale` is already applied
to prefill (`common/split-balance.cpp`, the `case 1`/`case 2` lines in
`calibrate_device`), and the untimed-op probe already has a ubatch-sized,
256-node-long prefill variant (`t_op_pp`, built from `x_hop` rather than a
single-token view) mirroring the one `vk-calib-overrate` added for decode --
prefill's own real hardware numbers above confirm that probe is adequate,
unlike decode's before `dd5756d58`. No code change follows from this: the
existing cost model is accurate to within the same ballpark FLEET.md already
documents for other hardware (the 3080 Ti's post-`9ecf429da` +-9%).

**Corrected pp measurement method for QA** (supersedes the single-short-
prompt method used through round 9): measure `prompt_per_second` from the
server's own `/completion` response over a **fresh prompt of at least 2000
tokens** (`cache_prompt: false`, new content per rep so llama.cpp's prefix
cache can't shortcut it), and take the **median of at least 5 reps**, not
one -- a single rep on this class of hardware can land anywhere in a ~50%
band. `llama-bench -p 2048` on the same placement is the ideal cross-check
but is **not available in the `llamacpp-rpc-server` runtime image**
(`/app` ships only `llama-server` and `rpc-server`, no `llama-bench`
binary) -- a local build (e.g. this repo's own `build/bin/llama-bench`) is
the only way to run it, and only reaches non-fleet hardware unless a debug
image is built specifically for it.

**Placement verified correct for Qwen3.5-4B** (round 9 flagged the `auto`
placement change -- old 9/23 (worker/master) split vs new 0/32 all-master --
as a literal violation of that round's "placement unchanged" pass criterion
and asked for confirmation this isn't leaving throughput on the table).
Forced the old split back with `-ts 9,23` on the identical gabesrv01+07/r9
pod and measured both ways:

| placement | tg (n_predict 64) | pp (median of 5, ~2400-tok prompt) |
|---|---|---|
| `auto` (0/32, all-master) | 13.23 (round 9) | 281.0 |
| forced `-ts 9,23` (old split) | 10.41 | 164.8 |

`auto`'s new choice is faster on **both** axes -- +27% tg, +70% pp -- not a
regression. This confirms `dd5756d58`'s own reasoning: once decode
calibration correctly prices RPC0's real per-hop cost under
`GGML_VK_MAX_NODES_PER_SUBMIT=1`, keeping this pairing's layers off the RPC
worker is the right call, not a side effect to work around. gpt-oss-20b's
half of this same check was **not** run here -- its GGUF was not staged in
`/var/tmp/dawn` on gabesrv01/07 at the time of this investigation (only
`m6/{K2-Horizon-7B,Qwen3.5-4B,Qwen_Qwen3-1.7B}-*.gguf` were present) -- the
same conclusion very likely holds (same worker/master pair, same underlying
fix), but treat it as unverified until re-run once the model is staged
again.

**rpc-server admission:** a connection takes a `--max-clients` slot only
once its HELLO arrives, within 10 s. Probes and silent sockets never hold a
slot. At most 64 connections wait for their HELLO; the oldest is closed to
make room. A client refused at the cap gets an all-zero HELLO version and
reports "all of its client slots are in use".

So for a model that fits on one node, `auto` keeps it there. RPC helps
throughput only for long-prompt workloads, and only over Thunderbolt:
over 1 GbE, prefill loses 9-21% and tg ~1.4%.

**`GGML_VK_MAX_NODES_PER_SUBMIT=1` on gabesrv06/10 (B4):** stress-tested
without it on this build, with the incident profile of 36-51K-token prompts:

- gabesrv10: production Qwen3.8-27B flags (`--parallel 3`, draft-mtp,
  `-b/-ub 1024`, 786K ctx). 6 prompts, 3 at a time.
- gabesrv06: production gpt-oss-20b flags. 8 prompts.

No DeviceLost and no amdgpu reset/timeout in dmesg. Both hosts already run
`amdgpu.lockup_timeout=10000`, and each submit is capped far below that.
The env can go from the 06/10 values. Keep it on gfx90c (gabesrv01/04),
where the incident happened and the 2 s default timeout applies.

**Not done, measured:**

- **The KQ mask over RPC** costs ~0.13% of tg at 12K context over LAN
  (below the 1% bar).
- **`-sm tensor`** aborts on qwen35 hybrid ("view of permuted tensor not
  implemented", `ggml-backend-meta.cpp:702`). It would also need an
  all-reduce per layer over RPC.

## RPC client receive timeout (added 2026-09-26)

`rpc_dispatcher`, the RPC client that a llama-server master uses for each
`--rpc` worker, had no receive timeout and no TCP keepalive.
`socket_t::connect()` sets neither, and every dispatcher call blocks in
`std::future::wait()` with no deadline. The server side already drops dead
or idle clients, but nothing protected the client from a worker that
accepts a request and then stops answering without closing the socket.
The master then hangs forever. The stack is in `rpc_dispatcher::send()` →
`future.wait()`, and the log freezes with no `predicted` line.

- **Fix:** `rpc_dispatcher::start()` sets `SO_RCVTIMEO` and TCP keepalive on
  the client socket right after `connect()`, before the HELLO handshake.
  - The timeout bounds only a `recv()` made while a request is
    outstanding, so an idle client is never cut off.
  - Default 180 s. `GGML_RPC_CLIENT_TIMEOUT_SEC` overrides it, and `0`
    restores the old unbounded behavior.
  - On timeout the master logs `Lost the connection to the RPC server` /
    `recv failed` and aborts through the existing `RPC_STATUS_ASSERT`. So a
    dead worker now causes a pod restart, not a wedged pod.
- **How it was found:** QA round 8 (R1) saw K2-Horizon-7B hang the RPC
  transfer against two CPU-only `rpc-server` workers. That happened while
  the workstation was thrashing under OOM. On a clean machine the hang
  would not reproduce by just loading or calibrating. The mechanism was
  proved by SIGSTOP-ing one worker mid-transfer: the master hung before
  the fix and failed within the timeout after it.
- **Regression test:** `tests/test-rpc-client-timeout.{cpp,sh}`, label
  `main`. A stub server completes the handshake and then goes silent, and
  the client must fail within the window.
- **Before raising or disabling the timeout:** the 180 s bound is per
  request/response exchange, not per model load. The largest single
  exchange in practice is one weight chunk or one ubatch compute, and both
  are far shorter. If a real workload ever hits it, increase
  `GGML_RPC_CLIENT_TIMEOUT_SEC` for that release rather than setting it
  to 0.
- **Not done:** making RPC errors recoverable instead of aborting, which
  would mean replacing `RPC_STATUS_ASSERT`'s `GGML_ABORT` at every call
  site. Aborting is acceptable under k8s, which restarts the pod.
- **ASan gotcha:** `test-rpc-multi-server` and `test-rpc-server-multiclient`
  report the RPC backend's intentionally never-freed registries as leaks.
  Run ctest under ASan with `ASAN_OPTIONS=detect_leaks=0:abort_on_error=1`.

## Truncated slot-save restore no longer aborts (D1, added 2026-10-06)

Branch `upstream-sync-2026-10-d1` (one commit on `upstream-sync-2026-10`).
Dawn QA defect D1: `/slots/<id>?action=restore` of a save file truncated by 1
byte, 4096 bytes or half hit `GGML_ASSERT(nread <= state_size)` in
`llama_context::state_seq_load_file` and killed llama-server (the file stays
on disk, so a restart does not clear it; this fleet replicates saves between
nodes, so a half-written copy is a real input). Reproduces on the old fleet
build (state v3) and the 2026-10 sync (state v4); the fix is format-independent.

Root cause: `llama_file::read_raw` deliberately tolerates reading past EOF
(zero-fills, so model loading can read direct-I/O alignment padding).
`llama_io_read_file` (the sequence-state file reader) inherited that, so a
short file "read" fine, `nread` overran `state_size` and the assert fired. The
in-memory reader (`llama_io_read_buffer`) already bounds-checks and throws.

Fix (no on-disk format change, v3 and v4 files behave the same):
- `src/llama-context.cpp`: `llama_io_read_file::read` / `read_tensor` throw
  when the request exceeds the bytes left in the file (checked before the
  `read_tensor` staging allocation, so a corrupt length cannot drive a huge
  allocation). The existing catch in `llama_state_seq_load_file` turns it into
  a return of 0, which the server reports as HTTP 400 "Unable to restore
  slot: ...". `state_seq_read_data` now also `seq_rm`s the sequence when the
  restore throws part-way, so a short read leaves no partial sequence (this
  was visible on DeepSeek-V4, whose last-read component left cells behind).
- `tools/server/server-context.cpp`: the SCKP checkpoint appendix reader
  bounds a buffer length by the bytes left in the file instead of a fixed
  16 GiB cap (a corrupt length of a few GiB could OOM a memory-limited pod).
  A bad appendix is still just ignored (restore succeeds without
  checkpoints, as before). The `.dft` companion is read whole by size and
  already validated, so it needed no change.
- Tests: `test-save-load-state` (case "file, truncated by 1 byte / 4096 bytes
  / half" across all 129 arch models) and `test_slot_save.py::test_slot_restore_truncated_file`.
  Both fail before the fix (abort) and pass after.

Upstream check (b11445+11, `51ce9c11a`, 2026-10-06): no fix or open PR for the
truncated-file assert (related but different: #27530 merged, #29723/#29700
closed). Would be offered upstream as a PR; not opened.

## Atomic slot save (added 2026-10-25)

`/slots/<id>?action=save` wrote the llama state straight to `<file>`, then appended the SCKP checkpoints and the
SDFT draft state to it. A save that failed or was killed part-way left a cut-off file in place of the previous good
one (the D1 loader restores it as main state only, or rejects it). The save now writes all three parts to
the dot-file `<dir>/.<file>.tmp`, fsyncs it, renames it over `<file>` only when everything was written, then fsyncs
the directory; on any failure the temp is removed and `<file>` is unchanged. The temp is a dot-file so the chart's
slot-cache manifest/sync (`"$DIR"/*` globs, `ls -1tr` gc) never publish or pick it up; the age gc (`find -mmin`)
still removes a stale one left by a crash. The bytes written are the same as before (same writers, other path), so the
converter (`home-infrastructure` `kvrepl_nstream_convert.py`) and restore need no change. No draft companion file is
written any more (the draft state lives in the SDFT appendix), so there is no second path to make atomic. Windows:
no fsync, the rename alone. Test: `test_slot_save.py::test_slot_save_failure_keeps_previous_file` (a directory at
`<dir>/.<file>.tmp` makes the second save fail; the first file must be unchanged and restorable), fails before the fix.

## Prompt cache spills to the slot dir (added 2026-11-03)

With `--slot-save-path` set and `--cache-ram` on, the RAM prompt cache no longer just frees an entry it evicts. The
entry is written to the slot dir as an ordinary slot save file, `prompt-cache-<16 hex>.bin`. The same happens to an
entry the cache skips because it is larger than the whole `--cache-ram` limit. When a request then misses the RAM
cache, the server scans the slot dir and restores the file whose token list shares the longest prefix with the
request. The scan covers every `*.bin` there, including the LiteLLM hook's session saves and files pulled from peers.
Why: Loki on gabesrv06 (qwen38-27b, `--parallel 1`) and gabesrv10 (qwen38-flash, `--parallel 2`), both with
`--cache-ram 8192`, showed entries of 3.2-7.6 GiB, so a second conversation evicts the first. Both models are
hybrid-recurrent, so a miss is a full re-prefill: 50K-170K tokens, 8-47 minutes on the 27B, 13.7 minutes on flash
right after a "making room for prompt cache entry" line.

- Format: the slot save format, unchanged: the `ggsq` header with `LLAMA_STATE_SEQ_VERSION` (4), the serialized
  token list, the state, then the SCKP checkpoints and the SDFT draft appendix. The RAM entry holds
  `llama_state_seq_get_data_ext` output, which is `io_magic` + `seq_id` (8 bytes) followed by the same payload
  `llama_state_seq_save_file` writes, so the spill writes the header and tokens and then the entry minus those 8
  bytes. The draft context goes to SDFT with an empty speculative state, because the RAM cache keeps none. The save
  goes through the atomic-save path above, shared with `action=save` (`slot_file_save`). The restore is the
  `action=restore` path (`slot_file_restore`), so checkpoint-based reuse (patch 0002) works the same on a disk hit.
  `kvrepl_nstream_convert.py`, the slot-cache gc and the sync treat these files like any other save.
- Thresholds: prompts under 4096 tokens are neither spilled nor looked up. The disk is looked up before the RAM cache
  loads anything, and a disk hit must beat both what the slot holds and the best RAM cache entry by 4096 tokens, and
  must keep at least a quarter of the file (`server_prompt_cache::MIN_KEEP_RATIO`, the RAM cache's own rule). If the
  restore fails, the RAM cache load runs as if the disk had not been tried (the slot's own state was saved to the RAM
  cache first). A prompt that a slot file already contains whole is not written again. A file that fails to restore
  is skipped until its mtime changes, and forgotten once it is deleted. The file name is a hash of the token list; a
  name taken by a file with other tokens is never overwritten (a `-<n>` suffix is added). One prompt cache pass (slot
  selection, idle or child slot save) scans the slot dir once, shared by its spills and its lookup.
- Disk: nothing deletes these files except the slot-cache gc (age cap, size cap, free-space floor). Each spill is as
  large as the RAM entry (GiBs on the 27B). With `slotCacheReplication` on (gabesrv06 and the gabesrv10 router),
  spills replicate to the peer like any save.
- Known ceiling: the spill write (with fsync) and the lookup run synchronously on the server loop, so every slot
  stalls while a multi-GiB state is written or read. A writer thread would lift this, at the cost of holding one
  more entry in RAM above `--cache-ram` until the write finishes.
- Tests: `test_slot_save.py::test_prompt_cache_disk_restores_evicted_prompt` (evicted, oversized and draft-model
  cases plus a no-disk control; it asserts on `prompt_n`/`cache_n`/`prompt_ms`) and
  `test_prompt_cache_disk_skips_short_prompts`. Live on Qwen3.5-0.8B (CPU): an evicted 4.8K-token prompt came back
  as 4 processed tokens in 0.37 s, against 4817 tokens and 11.7 s without the patch. A spill converted to 2 streams
  by kvrepl was restored by the first request on a fresh `--parallel 2` server. Not yet measured on
  production-size states (3-8 GiB) or on the fleet's own disks.
- SIGTERM flush (added 2026-11-03): without it, a restart (deploy, canary, crash) lost whatever the RAM cache had
  not yet evicted, since eviction is the only thing that spilled to disk and a process kill saves nothing. Flash
  hit this live: two back-to-back restarts for a fleet bump wiped an in-flight OpenCode session's RAM entry, and
  the next request did a full cold prefill despite the spill/restore feature being deployed. `server_context::flush_prompt_cache_to_disk()`
  (`server-context.h`/`.cpp`) runs once, in the main thread, right after `start_loop()` unblocks and before
  `clean_up()` frees the llama_context (`server.cpp`): it writes every slot's current prompt (>=4096 tokens,
  unconditionally, unlike `prompt_cache_save()` which skips a slot that still fits the RAM cache limit) and every
  RAM-only `server_prompt_cache::states` entry (already serialized, no live context needed) to the slot dir, reusing
  `prompt_cache_disk_save`/`prompt_cache_disk_evict`. SIGKILL (double Ctrl-C, OOM kill) still loses everything; only
  SIGTERM/SIGINT run the main thread far enough to reach this. Test: `test_slot_save.py::test_prompt_cache_disk_flushes_on_sigterm`
  (cache_ram=-1 so the RAM cache never evicts on its own; asserts no spill file exists before `srv.stop()` and
  exactly one exists after, then that a restart restores it from disk). Skips a slot that is `is_processing()`
  (mid-generation or mid-chunked-prefill, same as the `update_cache` guard elsewhere: its prompt is incomplete and
  its own next request redoes it) and skips entirely when `ctx_tgt == nullptr` (`--sleep-idle-seconds`: sleeping
  frees the context and the model but leaves stale tokens on the slots; `llama_state_seq_save_file` would otherwise
  be called on a null context). Wrapped in one `slot_files_pass` so the multi-save does one directory scan, not one
  per slot/state.

## Known-fragile areas (real bugs found here, not upstream-tracked until filed)

- **gpt-oss-20b writes `<|channel|>commentary (analysis)<|message|>`** (2026-09-26):
  at long context (44K-token agent prompts) the model sometimes writes the
  analysis header with a stray "commentary" and "(analysis)". The strict
  gpt-oss PEG parser rejected the whole reply, so llama-server returned an
  error ("unparsed peg-native output") and LiteLLM retried in a loop.
  `common/parsers/gpt-oss.cpp` now accepts that exact header as reasoning.
  Seen on gpt-oss-20b via `gpt-oss-20b-split`: 5 of 6 logged failures; the
  sixth was `<|channel|>commentary**commentary**<|end|>`, not handled.
  `test-chat` has the real output as a case.

- **Views over transposed tensors** (2026-09-24, `41b2ad40d`): `ggml_view_*`
  always gives dim 0 the element stride, so slicing a transposed tensor
  along dim 0 with more than one element reads the wrong memory. The
  SSM_CONV_SPLIT patch's `build_conv_window` did this, and saved a garbage
  conv state after every multi-token ubatch. draft-mtp verification (a
  3-token ubatch) hit it on every step: Qwen3.8 leaked repeated `</think>`
  and draft acceptance fell to ~0.37. To slice one, view the untransposed
  tensor and transpose the view. A useful check for any speculative
  decoding change: re-score its output with the plain target model and
  count emitted tokens the target gives p < 0.002 (22 broken, 0 fixed).

- **Prompt cache update on a busy slot** (2026-09-25, `0ab13d2bb`, upstream
  bug, still in upstream master): a request pinned with `id_slot` to a slot
  that is still generating is deferred, but slot selection first ran the
  prompt cache update on that slot, loading the cached prompt that best
  matches the pinned request into the running task. The running task then
  finished on another conversation's context. Any model, any
  `--cache-ram` > 0 (the default), triggered by the LiteLLM slot-persistence
  hook's `id_slot` pins. Symptom: a reply that quotes another client's
  conversation, and a slot whose `n_tokens` at release does not equal its
  prompt plus generated tokens. When testing a server fix against an
  unfixed binary, copy the whole `bin/` directory: `llama-server` loads
  `libllama-server-impl.so` through its build-tree RUNPATH, so a copied
  binary alone runs whatever library is currently built.

- **K2-Horizon reasoning tags** (2026-09-25, `8519f34e6`): the template
  opens the reasoning with the tag for the request's `reasoning_effort`, but
  the model does not always close with the same one. At the fleet's "low"
  it often ends with the "high" tag `</ifm|think>`. The parser
  (`common/parsers/k2-horizon.cpp` since the 2026-10 K2 adoption; formerly the autoparser
  workaround in `chat-diff-analyzer.cpp`) accepts all three close tags.
  Symptom when it breaks: empty `content`, the whole reply plus a raw
  `</ifm|...>` tag in `reasoning_content`. The model also sometimes answers,
  emits a second close tag and starts over with a garbled copy. Content ends
  at any close tag after the reasoning (`stray_ends` in `common/parsers/k2-horizon.cpp`), and
  generation stops there too. The server gets the same tags as
  `stop_after_reasoning`: stop strings that count only once one of them has
  closed the reasoning, so the dropped remainder is never decoded. Neither
  applies with `reasoning_format: none`, which returns the raw text.

- **K2-Horizon-7B official IFM weights: three output quirks** (2026-09-26,
  branch `k2-official-parse`). Symptoms in opencode via LiteLLM: "it kept
  stopping" (finish=stop, 0 tokens, the whole tool call inside
  `reasoning_content`; or a 1-token stop with nothing at all), and a literal
  `<ifm|think>` as `reasoning_content` on most turns. Evidence: opencode DB
  copy `/home/dgabehar/k2-evidence/opencode.db`, session
  `ses_f20feb08dffeFXf2LgNbTMHzCd`. Reproduced locally (3080 Ti, opencode-shaped
  requests built from that session, `-fa on -ctk/-ctv q4_0 --spec-type ngram-mod`,
  reasoning_effort low) with the raw text from `/completion`. What the model
  really emits after the template's `<ifm|think_faster>\n`:
  - `</ifm|think_faster>` + answer or `<ifm|tool_calls>` (the normal case,
    ~70%);
  - `<ifm|tool_calls>...` with NO close tag at all (~20% in agentic turns with
    tool results in the history): the parser was still inside reasoning, so the
    call became `reasoning_content`, nothing was emitted, and the client saw a
    plain stop. Fix: `analyze_reasoning::implicit_ends_with_tools` -- with tools
    offered, `<ifm|tool_calls>` ends the reasoning (zero-width, the tool parser
    then reads it);
  - `<ifm|think>\n</ifm|think>...` (the "high" open tag repeated, then closed):
    the parser only knew the start tag of the effort in the prompt, so the
    repeat landed in `reasoning_content`. Fix: `analyze_reasoning::start_alts`,
    repeated open tags (any of the three) after the start are consumed. The
    generation prompt's own `\n` sits between them, hence `space()` before each;
  - an end-of-turn token as the very FIRST token (id 1 `<|ifm|endoftext|>` or
    id 250019 `<|ifm|im_end|>`, both EOG): 1 output token, empty reply. It is
    the model, not the parser: measured 4-12% first-token probability (temp 1,
    no truncation) after an empty assistant turn in the history, i.e. it
    cascades once problem 1 has put empty turns into the conversation. The
    "close tag then EOG" variant is ~0.2-3%. Fix: sampler-side
    `common_params_sampling::no_empty_reply` (`common_sampler::eguard` in
    `common/sampling.cpp`): EOG tokens are masked until a token that is neither
    whitespace nor one of the reasoning tags has been generated. Fed from the
    K2 workaround via `common_chat_params::no_empty_reply_inert` -> the
    `no_empty_reply_inert` request field. It sits beside the grammar and the
    reasoning budget rather than in the chain because the chain also accepts
    prompt tokens (a first attempt in the chain saw "output" before generation
    started and never masked anything).
  Numbers (42 opencode-shaped runs per row, stream and non-stream each, low):
  official file before the fix 13 leaks / 9 tool calls stuck in reasoning / 9
  empty stops; after 0 / 0 / 0. The community quant is NOT clean in this
  harness either (before: 15 / 4 / 4), so the quirks are model behavior, not a
  regression of the official weights; the earlier "0 in 359 messages" on the old
  quant does not reproduce with an opencode-shaped 16k-token context and
  temperature 0.6. The two GGUFs have identical tokenizer, EOG/special-token
  metadata and chat template (only the imatrix keys differ), so there is no
  file-level difference to work around. Tests: `tests/test-chat.cpp` K2 block
  ("official weights" cases, real raw output, streaming + non-streaming).
  Known remaining edge: with NO tools offered, a `<ifm|tool_calls>` right after
  the open tag still ends up in `reasoning_content` (harmless, no leak into
  content). A required tool argument the model leaves out (opencode's bash has
  `description` optional, but a schema requiring it) makes the server return
  500 "does not match the expected peg-native format" -- schema strictness, not
  a K2 issue.

- **K2-Horizon-7B: Kimi-style tool-call opener, then EOG** (2026-09-28, branch
  `k2-kimi-opener`). Live incident (opencode via LiteLLM, ctx ~28K, effort
  low, 3 stalls in ~1 minute): a reasoning part that is exactly
  `\n<|tool_calls_section_begin|><|tool_call_begin|>`, then EOG (output 0,
  reasoning 15, finish=stop). Those markers are NOT vocab tokens of the GGUF
  (they are plain pieces; `<ifm|tool_calls>` is the model's own format), so
  they cannot be banned by id, and the empty-reply guard already treated them
  as "real output" and let EOG through. Fix, part 1: the same guard
  (`common_empty_reply_guard`) keeps a rolling tail of the generated text and
  masks EOG inside an unfinished Kimi opener (`<|tool_calls_section_begin|>`
  until `<|tool_calls_section_end|>`, or a bare `<|tool_call_begin|>` until
  `<|tool_call_end|>`). Part 2 (Doug, 2026-09-29; request field
  `no_empty_reply_hold`, set by the chat handling only when the request offers
  tools): from a native `<ifm|tool_calls>` or a Kimi opener, EOG stays masked
  until the native section is closed AND every inner tag pair is balanced
  (`tool_call`, `arg_key`, `arg_type`, `arg_value`; the json call format only
  uses `tool_call`), because after a Kimi opener the model usually rewrites
  the call in its own format, which the parser understands. A close without
  its opener closes nothing. Hard cap `k_hold_cap` = 2048 generated tokens in
  an open section (real opencode tool-call arguments: p50 157 / p95 1635 /
  p99 3500 chars, ~1200 tokens at p99, x2), then EOG is released again and a
  debug line is logged; the cap only restores the old behaviour, it never
  truncates. Still out of the sampler chain, cloned/reset with the sampler,
  never masks the last candidate. The tag list lives once, in
  `common/parsers/k2-horizon.cpp` (upstream's K2 parser, ggml-org/llama.cpp#29535).
  Reproduction: NOT reproduced naturally in ~220 opencode-shaped runs (replay
  of the stalled turns, padded 0-50K ctx, stream + non-stream, effort low,
  temp 0.6-1.0: 0 Kimi openers; the trigger probably needs opencode's real
  system prompt/tool schemas). Reproduced by forcing the opener into the
  stalled turn's prompt (`/completion`, 40 samples, temp 0.8): 23/40 EOG
  immediately (the incident), 7/40 native call, 4/40 Kimi call only, 6/40
  other. With the guard state seeded as "inside the opener": kimi-only guard
  0/40 EOG but 14/40 Kimi-form call left as reasoning text (still a stall);
  hold-until-native-close 34-35/40 complete native call, 5/40 (500-token
  window) Kimi loops; with the balanced-tags hold and 2600 tokens: 36/40
  complete native call, 4/40 Kimi loops/garbage that ran to the cap, 0/40 EOG.
  Follow-up (2026-09-29, live): with the hold, the fleet turned the silent stall
  into a ~1500-token loop of the opener (`ses_f16214d2...`), so the Kimi hold now
  has its own cap `k_kimi_hold_cap` = 192 tokens (117 complete Kimi calls in the
  harness: median 42, longest 115; native switch after the opener p90 118, max
  255) and a REPEATED unfinished opener releases EOG at once (real loop text is
  a test fixture). Release only permits EOG: forced Kimi-garbage samples that
  never choose EOG still run to the client limit (5/40 ran to 2600 tokens in the
  forced harness, same as before), so this is a safety net, not the fix; the
  root-cause work is why the model leaves the native format at all.
  Residual: those ~10% never switch to the native format, run to the cap and
  then end the turn; parsing the Kimi form (which varies: `<|sep|>`, missing
  `functions.` prefix) would be the next step. Inner-tag balance in the
  harness: no unclosed inner tag in any complete native call; 2/40 native
  calls emitted an EXTRA `</ifm|tool_calls>` (harmless). Tests:
  `tests/test-empty-reply-guard.cpp` (vocab-only, real incident text).

- **K2-Horizon-7B root cause of the Kimi-opener stalls: replayed history** (2026-09-29,
  commits `5864976f9`, `282ab87a9`). The EOG holds (above) are safety nets; the
  cause is in the prompt. (1) The template renders every past assistant turn's
  reasoning with `<ifm|think>` whatever the effort, while the low-effort
  generation prompt opens `<ifm|think_faster>`; (2) opencode replays a stalled
  turn's junk reasoning (`<|tool_calls_section_begin|>...`, `<|close|>`) as
  `reasoning_content`, which the model imitates: junk begets junk (live session
  `ses_f16214d2...`: 25 of 26 replayed reasonings were junk). Evidence, raw
  `/completion` sampling of that session's real history, 40 runs each, same
  cuts/seed: as sent 10/40 Kimi openers; reasoning stripped 0/40; junk
  reasoning stripped 0/40; history tag matched to the generation tag with the
  junk kept 0/40. Fix 1 (`common/chat.cpp` `k2_history_reasoning`, K2 templates,
  effort low/medium): history reasoning goes to the template's `think_faster` /
  `think_fast` field, `<|...|>` / `<ifm|...>` markup is stripped from it, and
  assistant turns left with nothing are dropped. Side effect measured with
  first-token probes: with matching tags the model's first token after the open
  tag skips ahead ("<ifm|tool_call>" 0.10-0.62, "</ifm|tool_calls>" 0.07-0.22,
  vs "<ifm|think>" 0.45-0.78 repeat before), 11/40 empty turns on the garage
  replay. Fix 2 (`common/sampling.cpp`): the tags are single vocab tokens, so
  the armed guard masks every tool tag except the section opener while no
  native section is open (a strict, token-level, non-lazy piece of the tool
  grammar). Ablation on the garage replay (40 stream runs, empty turns): all off
  0, tag match only 10, tag match + strip + drop 11, strip + drop only 0 but
  live-session Kimi 5/60 (new spellings `<|open|>...`). A full non-lazy
  grammar was not built: the trigger is lazy on `<ifm|tool_calls>` by design
  (`chat-auto-parser-generator.cpp`), but with the token mask the failing
  spellings are unreachable at the cheap layer. Result (chat endpoint, tools
  offered, effort low, guard + normalisation): garage replay 0/40 stream, 0/40
  non-stream; live-session replay 0/60 stream, 0/60 non-stream empty / stuck /
  Kimi (before the fix: live stream 16/60 Kimi, 1 empty, 2 stuck).

- **K2-Horizon-7B fix build F2: parser gaps, reasoning-block guard, repetition
  breaker** (2026-09-30, patches 0146-0152, fork commits `11e9b4b63`,
  `0088f823d`, `3449022c9`, `d5812222e`, `f893af144`, `59b910d75`, `ed3ab13ad`).
  - 0146 (`11e9b4b63`): the armed empty-reply guard / tag mask did a
    `std::find` over the EOG and tag id lists per candidate per token (about
    +1.5 ms/token on a ~250k vocab); now a per-vocab flag table, same behavior.
    Test: `test-empty-reply-guard` (200 randomized candidate layouts vs the old
    rule, plus a 250k-candidate timing print).
  - 0147 (`0088f823d`): K2 parser gaps. Reasoning open tag taken from the
    generation prompt (low/medium/high all parse); bare `<ifm|tool_call>` block
    (no section opener/end) is a call; a complete Kimi-form call is surfaced;
    stray `</ifm|think*>`, `<|close|>`, `<|sep|>`, EOG text dropped; a parse
    failure falls back to reasoning + content instead of throwing. Test:
    `tests/test-chat.cpp` (efforts, bare/Kimi calls, stray tags, fallback, 18000-case
    no-throw fuzz).
  - 0148 (`3449022c9`): with tools offered, EOG inside an unclosed reasoning
    block is held; only known K2/Kimi markup is stripped from replayed reasoning
    (was: any `<|...|>`).
  - 0149 (`d5812222e`): a call cut off by EOG/max_tokens (arguments healed to
    `{`) is no longer surfaced as a call; falls back to reasoning/content at the
    end of generation.
  - 0150 (`f893af144`): tagged-args parser takes the arguments in any order
    (was required-first in schema order; K2 writes e.g. `path` before the
    required `pattern`, which surfaced a call with arguments `{`, Grafana F7 t3).
  - 0151 (`59b910d75`): masking EOG alone in an open reasoning block pushed
    replayed turns into 4096-token loops; the close tag now takes the best EOG
    logit while the block is open (capped), so "stop" becomes "close reasoning".
  - 0152 (`ed3ab13ad`): repetition breaker: a reasoning line of 16+ chars written
    three times in the block the prompt opened forces the close tag (R17 live
    seed 0 looped on "Let me check the GitHub releases..." from turn 31).
    Known gap: only identical repeated lines are caught.
  Tests for 0147-0152: `tests/test-chat.cpp`, `tests/test-empty-reply-guard.cpp`.
  QA (Dawn, K2 results doc in home-infrastructure
  `docs/architecture/model-test-plan-k2-horizon-7b-results.md`): GO for a canary.
  R17 live 4 independent seeds 0 empty / 0 runaway / 0 badcall; F7 t3 19/20 OK;
  R01 0/48, R01b 0/48 (baseline fleet build: 4/144 on junk-history replay, 20/20
  leaks at medium/high effort). Pending: garage R17 and a decode-speed check.
  **Upstream:** ggml-org/llama.cpp PR
  [#29535](https://github.com/ggml-org/llama.cpp/pull/29535) landed (b11454, 2026-10-07 sync).
  Model/conversion/tokenizer/EOG are upstream's now; the EOG guard, bare `<ifm|tool_call>`,
  Kimi-form opener, `<|close|>` leak, optional-before-required argument order and the
  repetition breaker stay ours, re-derived onto upstream's `common/parsers/k2-horizon.cpp`
  (see "Upstream sync 2026-10 K2 adoption").

- **draft-mtp + `--parallel>1` + split (non-unified) KV cache on
  hybrid/linear-attention architectures** (Qwen3.5/Qwen3.6/Qwen3.8's
  `qwen35`/`qwen3_5` family) is a genuinely fragile combination this fleet
  runs in production. Two real bugs found and patched here (`a1e979568`,
  `b74b2e31c`), both around checkpoint-based slot save/restore interacting
  with the draft model's own KV state.

- **Tool-call tag corruption under speculative decoding (2026-09-15) and the
  grammar guard.** On gabesrv06, MTP speculative decoding on qwen3-coder-format
  tool calls re-emitted structural tags (`<parameter=...>`, `</function>`,
  `<tool_call>`) inside string arguments and ran away. Not reproducible with
  spec off.
  - **Root cause (established 2026-10-26): the SSM_CONV_SPLIT conv-window
    bug**, fixed in `0359ec5d4` (2026-09-24). `7f64d1946` (SSM_CONV_SPLIT)
    reached gabesrv06 on 2026-09-14 (home-infrastructure #38), the day before.
    Its `build_conv_window` saved a garbage conv state for any window wider
    than one token. Plain decode only takes 1-token windows; every
    speculative verify step is a multi-token ubatch, so only spec decode
    corrupted the state, on grammar and plain requests alike (the 2026-09-24
    think-tag leak was the plain-request face of it). The 2026-09-15
    write-up blamed near-tied logits (margins ~0.03) tipped by batch-size
    numerics (cf. upstream #23335, #23577); such flips are real but happen
    equally with and without a grammar and do not make output invalid.
  - **Why drafting under a grammar is safe once the state bug is gone**: the
    verify path samples each position through the grammar and accepts it
    before checking the next, a rejected draft token never reaches the
    grammar, and a hybrid checkpoint restore copies the whole sampler back
    (grammar including the lazy trigger buffer, reasoning budget):
    `tests/test-sampler-copy-grammar.cpp`, and
    `test_speculative.py::test_grammar_spec_checkpoint_restore_hybrid`
    (opt-in, `LLAMA_TEST_HYBRID_MODEL`). Synthetic acceptance
    (`--spec-synth-*`, bench only) does skip the grammar.
  - **The guard** (`3e7b73528`, `server: disable speculative decoding for
    grammar-constrained requests`): `get_n_draft_max()` returns 0 for any
    request with a grammar (tool calls, JSON schema), so agent traffic
    decodes plainly (27B on gabesrv06: ~4.5 tok/s vs ~14 with drafts).
    **Default flipped 2026-10-27: `--spec-grammar` is now ON** (env
    `LLAMA_ARG_SPEC_GRAMMAR`; `--no-spec-grammar` is the escape hatch and
    restores the guard). Evidence: live Vulkan 27B, 17 requests, 0 tag
    corruption, 72% accept, 13.6 vs 4.47 tok/s; fleet smoke 54 PASS / 0 FAIL;
    K2 on 3 backends, 80% accept with valid tool-call args. The earlier
    corruption was the SSM_CONV_SPLIT conv-window bug fixed in `0359ec5d4`.
    Under `--spec-synth-*` (bench only) the guard still applies, now with an
    info line instead of a warning (the flag is on by default, so it cannot
    tell an explicit request).
  - **Parser-side hardening, reverted** (`2d13e476c` bounded the
    xml-arg-string with `until_one_of`; reverted 2026-10-26 by `qwen3-coder:
    let a string argument hold the format's own tags as text`). The rule is
    wrapped in `p.ac(.., "\n</parameter>\n")`, which emits the sampling
    grammar from that delimiter alone, so the tag exclusions never reached
    the grammar (GBNF byte-identical with and without them). They only made
    the final parse reject what the grammar allowed: a value holding
    `<tool_call>`/`<function=` as text (writing a chat template) returned
    HTTP 500. Nothing in the parser or grammar stops a tag-repetition
    runaway; with the state bug fixed, drafting under the grammar is the
    default and `--no-spec-grammar` the opt-out.
    `test_qwen3_coder_arg_tags` (`tests/test-chat.cpp`) pins what the
    grammar still bounds.
  - **Reasoning end, same class** (`qwen3-coder: end the reasoning only at a
    real call opener`, `k2-horizon: end the reasoning only at a real call
    start`; test-chat plus CPU llama-server on Qwen3.5-0.8B/4B, K2
    unit-tested only). A bare `<tool_call>` / `<ifm|tool_calls>` /
    `<ifm|tool_call>` written as prose in the thinking ended the reasoning:
    a 500 on Qwen3.5, the thinking turned into content on K2. Qwen3.5 now
    ends at `</think>` or `<tool_call>\n<function=` (parser, peek and
    `thinking_end_tags`); K2 at a close tag or the section opener + call tag
    / call tag + `{` or a tool name, whitespace allowed.
  - **Known limits.** Under tool_choice auto, a call opened from inside
    unclosed thinking in a non-canonical form (JSON form or an extra blank
    line on Qwen3.5, which its call grammar rejects anyway; an odd
    tokenization of the end tag) does not end the reasoning budget, so it is
    not grammar-constrained, and on Qwen3.5 it stays in the reasoning.
    Quoting the exact call-start string in the thinking (K2's system prompt
    contains `<ifm|tool_calls>\n<ifm|tool_call>`) still ends the reasoning
    there. Other `p.ac` sites (swept 2026-10-26): auto-parser, minimax-m3,
    minicpm5, muse-glimmer, muse-spark use a bare `until` on the ac
    delimiter, so parser and grammar agree; `harmony-xml.cpp` still differs
    from its grammar (upstream-identical, no fleet model uses it).
  - **CPU A/B** (`tools/server/bench/spec_grammar_stress.py`), Qwen3.5-0.8B
    with MTP head, `--spec-type ngram-mod,draft-mtp --spec-draft-n-max 4`,
    `tool_choice` auto (lazy grammar), temp 0.6, 40 requests per arm,
    `--max-tokens 1536`. "Truncated" means the reply hit max-tokens; the
    tool cannot tell a long valid answer from a runaway, so read it next to
    the tag/no-call columns.

  | arm | valid | truncated (tpl.jinja) | tag in arg / no call | tok/s | wall s | restores |
  | --- | --- | --- | --- | --- | --- | --- |
  | guard (default) | 34 | 6 (1) | 0 / 0 | 29.9 | 757 | 0 |
  | `--spec-grammar` | 34 | 6 (1) | 0 / 0 | 33.3 | 715 | 73 |

  Sequential arms on a shared workstation are noisy (an earlier run put the
  guard arm at 19.1 tok/s); 24 requests interleaved between two live servers
  gave 28.4 tok/s guard vs 40.2 with `--spec-grammar` (1.42x), draft
  acceptance 0.60. With SSM_CONV_SPLIT's bug put back (pre-`0359ec5d4`
  graph, same flag), 1 of 40 was valid: 29 runaways to max-tokens, 3 tags in
  arguments, 7 no call. The remaining tpl.jinja truncation (1 of 5 in each
  arm, the same seed) is the 0.8B model looping on Jinja text inside the
  argument (`{% set ... %}` lines), with no template tags, in both arms;
  the reasoning-end fix holds (the thinking closed normally).

- **`--spec-grammar` is not bit-exact on near-tied logits on NVIDIA's Vulkan coopmat1 path (found 2026-11-10,
  not fixed, no fleet impact known).** `tools/server/tests` `test_speculative.py::test_grammar_drafts_unless_no_spec_grammar`
  fails deterministically on this workstation's Vulkan build (`GGML_VULKAN=ON GGML_RPC=ON`, NVIDIA RTX 3080 Ti Mobile +
  Intel UHD 770 iGPU) since the 2026-11-10 upstream sync (`202c1a229`): with `--spec-grammar` on, the greedy
  completion under `grammar: "root ::= [a-z]+ (\" \" [a-z]+)*"` diverges from plain (no-draft) greedy decode at token
  index 1 (`322` vs `297` in one capture) -- both outputs stay grammar-valid, only the token sequence differs.
  Repro: `GGML_VK_VISIBLE_DEVICES=1 LLAMA_SERVER_BIN_PATH=<path>/llama-server python3 -m pytest
  unit/test_speculative.py::test_grammar_drafts_unless_no_spec_grammar -x` from `tools/server/tests`, with a Vulkan
  build (CPU-only never reproduces it).
  - **Ruled out (verified, not hypothesis):** `src/llama-grammar.cpp`/`.h` (checked out from `pre-merge-2026-11-10`
    onto the post-merge tree, still fails identically); `common/sampling.cpp`/`.h` (zero diff across the merge); the
    fork's own flop-based Vulkan submit-batching/graph-splitting in `ggml_vk_graph_compute`, `ggml-vulkan.cpp` (forced
    `flops_per_submit = 0`, still fails -- not a scheduling/sync bug in the fork's own merge-conflict resolution); the
    KQ attention matmul's explicit accumulation-precision request in `src/llama-graph.cpp`'s `build_attn_mha`
    (upstream `d6be06557` changed it `GGML_PREC_F32` -> `GGML_PREC_BF16`; reverting that one line back to F32 has no
    effect, and reading `ggml_vk_prec_allows_f16acc()` in `ggml-vulkan.cpp` shows F32 and BF16 both map to
    `return false` there, so the two values are equivalent for this path); and `459a1ba54`'s small-matmul-tile
    rederivation specifically (`s_warptile_wm_8 = 32 * subgroup_size_8 / subgroup_size_32` reduces to the old
    `device->subgroup_size == 8 ? 8 : 32` formula's value exactly on a 32-wide-subgroup device, which the NVIDIA GPU
    here is -- the commit targets Mali/mobile 8/16-wide subgroups, not NVIDIA).
  - **Isolated (verified):** `GGML_VK_VISIBLE_DEVICES=0` (Intel UHD iGPU) passes; `=1` (NVIDIA) fails. On the NVIDIA
    device, `GGML_VK_DISABLE_COOPMAT=1` alone makes it pass; `GGML_VK_DISABLE_COOPMAT2=1` alone does not. So the cause
    is specifically in the `VK_KHR_cooperative_matrix` (coopmat1) matmul path on NVIDIA, not coopmat2, not a generic
    GPU-vs-CPU numeric difference, and not the fork's own code anywhere in the merge's conflict resolutions.
  - **Not pinned down further (reported, not verified):** which exact upstream commit inside the coopmat1 path is
    responsible was not isolated past the point above -- the likeliest remaining candidate in the merge's commit set
    is `8e5a58df8` ("vulkan: ggml src1 precision support", #30656), which reworked the coopmat1
    accumulator-precision/kernel-selection logic (`ggml_vk_get_mul_mat_mat_f16acc` and friends) for *many* matmuls
    throughout the graph, not just KQ; `70c5f2632` ("vulkan: rms norm optimization using subgroup reductions", #29882)
    is a second, weaker candidate (changes RMS-norm summation order, not matmul, and isn't obviously coopmat-gated).
    Neither was reverted, and no fleet-impact bisection beyond this was run.
  - **Why this was reported rather than patched:** this reads as the *same* category this section already documents
    above for SSM_CONV_SPLIT/qwen3-coder -- near-tied logit margins tipped by batch-size-dependent GPU matmul
    numerics (plain decode is M=1, speculative verify is M>1, and different M routes through different
    Vulkan/coopmat kernel variants) -- not a new logic bug in the grammar engine or in the fork's drafting path.
    `8e5a58df8`'s own commit message describes fixing real fp16-overflow correctness bugs for production models
    ("handle fp32 overflows through scaling", "handle overflows in copy-to-fp16 activations"); reverting it (or
    disabling coopmat1) to chase a tie-flip in a tiny test model is not a safe minimal fix, and the production fleet
    runs AMD UMA nodes only -- no NVIDIA in production, so this has no known fleet impact and was deliberately left
    unmitigated rather than traded against that upstream fix. The AMD/coopmat path was not available to test here.
    Confirmed not fixed upstream as of this sync: only 4 commits exist between `202c1a229` and `upstream/master`
    (`582eab718`, `7c2653acc`, `7592b61d3`, `cd4ed902e`), none touching `src/llama-grammar.cpp`,
    `ggml/src/ggml-vulkan/`, or `src/llama-graph.cpp`.

- **CPU locality-domain split ("Track A") caused a real production outage
  on first rollout (2026-09-18) -- crash-looped BOTH gabesrv06 and
  gabesrv10 on model load, `GGML_ASSERT(ggml_backend_supports_buft(
  backends[b], sched->bufts[b]))` in `ggml_backend_sched_new`, even though
  gabesrv06 is a monolithic-die node where the feature should have been a
  complete no-op (1 detected domain, identical to pre-feature behavior).
  Root cause, FIXED (`5f25d2b3e`, `fix: don't reject a GPU's host buffer
  type in ggml_backend_cpu_device_supports_buft`): a device-identity guard
  added for this feature (`buft->device != nullptr && buft->device != dev`
  -> reject) was meant to stop domain N's private `layer_buft` from being
  accepted by domain M's CPU backend, but `llama-context.cpp`'s
  pre-existing, unrelated optimization -- substituting a GPU's own host
  buffer type for the CPU backend's buft whenever `model.devices` is
  non-empty, for fast CPU<->GPU transfer -- also produces a buft with a
  non-null `->device` (the GPU itself). The guard rejected that too, on
  every GPU-offload node regardless of CPU domain count. Fix narrows the
  rejection to only a buft whose device is itself a *CPU*-type device
  different from `dev`. **Process gap that let this reach production**: a
  first fix attempt (the `GGML_BACKEND_DL` link error, `33581fbd8`) was
  verified with a full CI-flag build + `--help` + a mocked CTest, but never
  a real model load -- rolled straight to gabesrv06/gabesrv10 and crashed
  both immediately. Rolled back via `helm rollback` within minutes (no
  extended outage), fixed, and re-verified with a real GGUF, `-ngl 999`
  GPU offload, `--cpu-split auto` explicitly enabled, and a real
  `/v1/chat/completions` round-trip before the next deploy attempt. **Any
  future change to this feature's `ggml_backend_cpu_device_supports_buft`/
  `ggml_backend_cpu_device_get_buffer_type` logic needs a real model-load
  smoke test with GPU offload before being considered verified** -- a
  passing build or a synthetic unit test does not exercise the real
  `llama_context::sched_reserve()` path this bug lived in.

- **`tests/test-chat.cpp`'s `test_template_output_peg_parsers()` crashed
  (uncaught `std::terminate`) on `models/templates/Qwen3-Coder.jinja`'s
  `html` tool.** Found 2026-09-17 while fixing the server-side "now finding
  less tool calls" invariant crash (see `35e651927`, `server: end
  generation cleanly on a tool-call-diff inconsistency`); that fix alone
  didn't cover this test since it calls `compute_diffs()` directly, not
  through the server's `update_chat_msg()`. **FIXED** (see the commit
  titled `peg-parser: don't prematurely close an until_one_of span on an
  ambiguous partial delimiter match`) -- this genuinely was a fixable
  PEG-parser bug, not an inherent property of incremental parsing. Root
  cause, traced with `--template Qwen3-Coder --detailed`: the html markup
  value's content starts with a literal `<`, which is also the first
  character of several of `xml-arg-string`'s `until_one_of` terminators
  (`<tool_call>`, `<function=`, `<parameter=`). At the exact byte-offset
  where only that lone `<` has streamed in so far, `common_trie::check_at`
  correctly reports `PARTIAL_MATCH` (ambiguous -- could still complete into
  a real terminator, or turn out to be ordinary content), but
  `common_peg_until_parser`'s executor (`common/peg-parser.cpp`) treated
  `PARTIAL_MATCH` the same as `COMPLETE_MATCH` and returned `SUCCESS` with
  an empty captured span right there. That made the immediately-following
  `arg_close` literal (`\n</parameter>\n`) get tested against the real next
  characters (`html>...`) and fail outright (not "need more input"), which
  collapsed the whole in-progress tool call from the AST instead of just
  waiting for one more byte to disambiguate. Fixed by making the
  `PARTIAL_MATCH` branch return `NEED_MORE_INPUT` (matching the existing
  ran-off-the-end-of-input fallback a few lines below) whenever
  `ctx.is_lenient()`, so `SEQUENCE`/`REPEAT` correctly stay pending instead
  of hard-failing. Confirmed via the same before/after
  build-and-run-test-chat method as `35e651927`.

- **`-fit`'s own oversized-context probe aborted the whole server on a
  laptop with an RTX 3080 Ti + an Intel iGPU** (2026-09-25, `fit-abort`
  branch), on plain default startup (`llama-server -m K2-Horizon-7B...
  --jinja -c 8192`, no special flags) -- not upstream-tracked. Not actually
  about having two GPUs: reproduced identically with `--device Vulkan1`
  alone (still crashed), and this fork's own device-selection code already
  drops the iGPU whenever a discrete GPU is present (`gpus.empty()` check in
  `llama_prepare_model_devices`, `src/llama.cpp` -- upstream PR #23897), so
  K2-Horizon-7B was already running on the 3080 Ti alone either way. Root
  cause: llama-server's `n_parallel=auto` picked 4, and K2-Horizon-7B's
  native `n_ctx_train` is 524288, so `-fit`'s own auto-context measurement
  probed at `524288 * 4 = 2097152`. With `kv_unified`, layer 0's K cache
  tensor at that size is `1024 * 2097152 * 2 bytes = 4294967296` -- exactly
  one byte over Vulkan's `maxStorageBufferRange` (`4294967295` on this
  GPU). `ggml_backend_vk_device_supports_op` correctly rejects the op for
  being oversized, `ggml_backend_sched_backend_id_from_cur` finds no backend
  willing to run it, and hits the "pre-allocated tensor ... that cannot run
  the operation" `GGML_ABORT` (`ggml-backend.cpp:941`) -- a hard process
  abort, not a catchable error, the first time that KV cache tensor is
  scheduled (traced live with gdb: `ggml_backend_supports_buft` returns true
  for the GPU backend, `ggml_backend_supports_op` is what returns false).
  Same mechanism would hit any backend with a per-op size ceiling and any
  model whose `n_ctx_train * n_parallel` crosses it; Vulkan/this GPU is just
  where the numbers lined up. Fixed two places:
  - `src/llama-kv-cache.cpp`: check `ggml_backend_dev_supports_op` on each
    layer's K/V tensor right after creating it, before it becomes a
    pre-allocated leaf the scheduler can hard-abort on. Throws a normal,
    descriptive `std::runtime_error` instead (already caught by
    `llama_init_from_model`'s existing try/catch, which logs it and returns
    `nullptr` -- this alone turns the abort into a clean failed-to-load
    instead of a crash, for both `--fit`'s probe and a real model load).
  - `common/fit.cpp`: `common_params_fit_impl`'s auto-context measurement
    (`n_ctx_auto && n_seq_max > 1`) now catches that failure and backs off
    geometrically (halving, floored at `n_ctx_min_total`) until the probe
    succeeds, so `-fit` actually finds a working context size instead of
    just failing to start. Verified: K2-Horizon-7B and Qwen3.5-4B both start
    clean on default flags (no `-c`, no `--device`, no `-fit off`) after the
    fix; K2-Horizon-7B's probe now logs one backoff (2097152 -> 1048576) and
    settles on a real `n_ctx` sized by the existing free-memory-margin logic
    (unchanged). `ctest -L main` (59/59) and `ctest -R split-balance` (1/1)
    both pass.
