# Recovery - measured, three corpora, one definition

Captured 2026-11-17/18 by `audit.py`. Tokenizer: tiktoken o200k_base.
Corpus pins: MegaBit = megabit-trajectories @ `70e02abacb4f961cc943e6a135b4812f7e6eeefc`, read-only; SWE-Gym = `SWE-Gym/OpenHands-SFT-Trajectories`, revision captured in `../results/swe_gym.json` (491 trajectories, split `train.success.oss`).

## Headline (same detector, same definitions, same tokenizer)

| metric | SWE-smith (24,100 trajs) | SWE-Gym (491) | MegaBit (66) |
|---|---|---|---|
| rows with >=1 error signal | 68.8% | 79.4% | **89.4%** |
| error results observed | 58,837 | 1,409 | 228 |
| recovery pairs (error -> corrective action) | 58,728 | 1,406 | 197 |
| per-row recovery pairs | 2.4 | 2.9 | 3.0 |
| assistant tokens | 145,672,361 | 1,311,456 | 303,997 |
| **recovery density (pairs /10k assistant tokens)** | **4.03** | **10.72** | **6.48** |
| rows with error -> another action | 68.8% | 79.4% | 89.4% |
| longest error->retry chain | 64 | 9 | 4 |

Detector coverage note (SWE-smith): its `tool` split mixes two SWE-agent output formats — structured `tool_calls` (shard 0) and inline `<function=...>` XML with `OBSERVATION:`/`Observation:`/`Your command ran ...` user-role observations — both were normalized to the same roles before measuring.

Byte-complete MegaBit raw logs: 60/66 (90.9%) hit the detector across 2,541 tool results.

## Confidence intervals

Percentile bootstrap over rows, 10,000 resamples, seed 17; ratio-of-sums statistic for density. Computed in the same `audit.py` code path as the point estimates.

- failing-run rate: MegaBit [81.82, 95.45] | SWE-smith [68.25, 69.42] | SWE-Gym [75.76, 82.89]
- error -> another action: MegaBit [81.82, 95.45] | SWE-smith [68.25, 69.40] | SWE-Gym [75.76, 82.89]
- recovery density: MegaBit [4.597, 9.012] | SWE-smith [3.944, 4.120] | SWE-Gym [9.459, 12.107]

## Definitions

- Unified error detector (identical everywhere): `Traceback (most recent call last)`, `^Tool execution failed:`, `={2,}\s*\d+\s+(failed|error)` (pytest summary), `^FAILED\b`, `^ERROR\b`, `command not found`, `SyntaxError`, `[Ee]xited with (code|exit code) [1-9]`, `exit code: [1-9]`.
- Row with an error signal = one transcript containing >=1 detector hit on a tool result/observation.
- Recovery pair = one error result followed later in the same row by an assistant turn that issues another tool call.
- Recovery density = recovery pairs per 10k assistant tokens. This is the headline metric.
- Assistant tokens = tokens of assistant messages in the transcript (content + serialized tool calls).

## Honest caveats

- Error-signal rate measures how often errors occur along the path — task difficulty, agent choice, and scaffold behavior all contribute.
- Recovery density is the comparable, denominator-normalized number. SWE-Gym leads there.
- MegaBit's failure signal is training data, not noise. A model cannot learn what a wrong tool call looks like unless it sees one in context. MegaBit keeps them: the raw logs keep the one unparseable call verbatim and indexed in `failures.jsonl` (`args_corrupt: true`), the samples carry 60 real failed tool executions (rejected edits, blocked writes, failing test runs), the retry journals log malformed-argument events, and both iteration-cap episodes ship as `retained` — kept, labelled, not curated out.
- Neither competitor's artifact distinguishes a rejected call from a passing one: SWE-smith trajectories carry `resolved: true/false` per episode and SWE-Gym trajectories carry no failure label at all. Both show failing commands (68.8% / 79.4% error-signal rates) but nothing tells the consumer which calls failed, which were rejected, or which were malformed — the failure structure is visible only if you re-derive it yourself from raw text.

## What this can claim

- Can claim: identical measurement, three corpora, one detector.
- Can claim: MegaBit is the only artifact here that labels and indexes failed/rejected/malformed tool calls; in the others the failure structure must be re-derived by the consumer, if at all.
- ToolACE and CommitPackFT cannot produce this metric at all: no real errors exist in either. Their cell is N/A by construction, never 0.
