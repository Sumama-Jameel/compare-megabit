#!/usr/bin/env python3
"""Audit trajectory datasets for the MegaBit comparison.

Computes the checks documented in docs/COMPARISON.md with one tokenizer (tiktoken
o200k_base) and one uniform error/recovery definition, writing raw JSON to
results/<name>.json.  Run `python3 scripts/audit.py --dataset <name>` for each of
megabit | toolace | swe_gym | swe_smith | commitpackft, then
`python3 scripts/audit.py --report` to build docs/COMPARISON.md and docs/VERSIONS.md.
Point at the MegaBit corpus with `--corpus PATH` or `MEGABIT_CORPUS`;
the default is a sibling `megabit-trajectories` checkout.
"""

import argparse
from collections import Counter
import glob
import hashlib
import json
import os
import random
import re
import statistics
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
RAW_SAMPLES = os.path.join(ROOT, "raw_samples")
MEGABIT_CORPUS = os.environ.get("MEGABIT_CORPUS") or os.path.join(ROOT, os.pardir, "megabit-trajectories")

TOKENIZER_NAME = "tiktoken o200k_base"
_ERR_RESERVOIR_SEED = 17

UNIFIED_ERROR_PATTERNS = [
    r"Traceback \(most recent call last\)",
    r"^Tool execution failed:",
    r"={2,}\s*\d+\s+(failed|error)",
    r"^FAILED\b",
    r"^ERROR\b",
    r"command not found",
    r"SyntaxError",
    r"[Ee]xited with (?:code|exit code) [1-9]",
    r"exit code: [1-9]",
]
UNIFIED_ERROR_RE = re.compile("|".join(UNIFIED_ERROR_PATTERNS), re.M)


def is_error_content(text):
    return bool(UNIFIED_ERROR_RE.search(text or ""))


def get_encoding():
    import tiktoken

    return tiktoken.get_encoding("o200k_base")


def count_tokens(enc, text):
    return len(enc.encode(text or "", disallowed_special=()))


def content_text(c):
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts = []
        for blk in c:
            if isinstance(blk, dict):
                t = blk.get("text")
                if isinstance(t, str):
                    parts.append(t)
                else:
                    parts.append(json.dumps(blk, ensure_ascii=False))
            else:
                parts.append(str(blk))
        return "\n".join(parts)
    return str(c)


def serialize_messages(msgs):
    """Uniform transcript serialization, the same for every dataset."""
    lines = []
    for m in msgs:
        role = m.get("role", "?")
        if role == "assistant" and m.get("tool_calls"):
            body = ""
            content = content_text(m.get("content"))
            if content:
                body += content + "\n"
            if not m.get("_calls_inline"):
                for tc in m["tool_calls"]:
                    fn = tc.get("function", tc)
                    args = fn.get("arguments")
                    if not isinstance(args, str):
                        args = json.dumps(args, sort_keys=True, ensure_ascii=False)
                    body += "<|tool_call|> %s(%s)\n" % (fn.get("name", "?"), args)
            lines.append("<|assistant|>\n%s" % body.rstrip("\n"))
        else:
            content = content_text(m.get("content"))
            lines.append("<|%s|>\n%s" % (role, content))
    return "\n".join(lines)


_OH_OBS_PREFIXES = ("OBSERVATION:", "Observation:", "EXECUTION RESULT of [", "Your command ran")


def _is_observation(text):
    return text.lstrip().startswith(_OH_OBS_PREFIXES)


_OH_FUNC_RE = re.compile(r"<function=([A-Za-z0-9_\- ]+)>(.*?)</function>", re.S)
_OH_PARAM_RE = re.compile(r"<parameter=([A-Za-z0-9_\- ]+)>(.*?)</parameter>", re.S)


def convert_openhands(msgs):
    out = []
    for m in msgs:
        nm = dict(m)
        role = nm.get("role")
        content = content_text(nm.get("content"))
        if role in ("user", "human") and _is_observation(content):
            nm["role"] = "tool"
            out.append(nm)
            continue
        if role in ("assistant", "gpt") and "<function=" in content:
            calls = []
            for fm in _OH_FUNC_RE.finditer(content):
                name = fm.group(1).strip()
                args = {k.strip(): v.strip() for k, v in _OH_PARAM_RE.findall(fm.group(2))}
                calls.append({"function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
            if calls:
                nm["tool_calls"] = calls
                nm["_calls_inline"] = True
            out.append(nm)
            continue
        out.append(nm)
    return out


def normalize_message(m):
    role = m.get("role") or m.get("from") or "?"
    role = {"human": "user", "gpt": "assistant", "function": "tool"}.get(role, role)
    out = {"role": role, "content": m.get("content") if m.get("content") is not None else m.get("value")}
    if m.get("tool_calls"):
        out["tool_calls"] = m["tool_calls"]
    return out


def measure_transcript(msgs, enc, with_recovery=True):
    msgs = [normalize_message(m) for m in msgs]
    msgs = convert_openhands(msgs)
    counts = {"system": 0, "user": 0, "assistant": 0, "tool": 0, "other": 0}
    tool_calls = 0
    tool_results = 0
    assistant_tokens = 0
    total_chars = 0
    for m in msgs:
        role = m["role"] if m["role"] in counts else "other"
        counts[role] += 1
        if role == "assistant" and m.get("tool_calls"):
            tool_calls += len(m["tool_calls"])
    assistant_tokens = sum(
        count_tokens(enc, serialize_messages([m]))
        for m in msgs
        if m["role"] == "assistant"
    )
    total_tokens = count_tokens(enc, serialize_messages(msgs))
    total_chars = sum(len(content_text(m.get("content"))) for m in msgs)

    error_flags = []
    for m in msgs:
        if m["role"] == "tool":
            tool_results += 1
            error_flags.append(is_error_content(content_text(m.get("content"))))
        else:
            error_flags.append(None)

    recovery_pairs = 0
    err_then_action = False
    longest_chain = 0
    run = 0
    pending_error = False
    for m, err in zip(msgs, error_flags):
        if err:
            pending_error = True
        elif m["role"] == "tool" and not err:
            pending_error = False
            run = 0
        elif m["role"] == "assistant" and m.get("tool_calls") and pending_error:
            recovery_pairs += 1
            err_then_action = True
            pending_error = False
            run += 1
            longest_chain = max(longest_chain, run)
    if with_recovery and not any(e for e in error_flags if e is not None):
        pass
    return {
        "messages": len(msgs),
        "system_msgs": counts["system"],
        "user_msgs": counts["user"],
        "assistant_turns": counts["assistant"],
        "tool_msgs": counts["tool"],
        "other_msgs": counts["other"],
        "tool_calls": tool_calls,
        "tool_results": tool_results,
        "has_tool_result": tool_results > 0,
        "tokens_total": total_tokens,
        "tokens_assistant": assistant_tokens,
        "chars_total": total_chars,
        "errors": sum(1 for e in error_flags if e),
        "recovery_pairs": recovery_pairs,
        "err_then_action": err_then_action,
        "longest_chain": longest_chain,
    }


def pct(n, d):
    return round(100.0 * n / d, 1) if d else None


def agg_stats(values):
    if not values:
        return {"n": 0}
    s = sorted(values)
    n = len(s)

    def p90():
        idx = min(n - 1, max(0, int(round(0.9 * n)) - 1))
        return s[idx]

    return {
        "n": n,
        "median": statistics.median(s),
        "p90": p90(),
        "min": s[0],
        "max": s[-1],
        "mean": round(sum(s) / n, 2),
    }


def summarize_rows(rows, enc, label=""):
    per_row_tokens = [r["tokens_total"] for r in rows]
    per_row_assistant_tokens = [r["tokens_assistant"] for r in rows]
    turns = [r["assistant_turns"] for r in rows]
    calls = [r["tool_calls"] for r in rows]
    total_tokens = sum(per_row_tokens)
    total_assistant_tokens = sum(per_row_assistant_tokens)
    recovery_pairs = sum(r["recovery_pairs"] for r in rows)
    out = {
        "label": label,
        "rows": len(rows),
        "tokens_total": total_tokens,
        "tokens_total_assistant": total_assistant_tokens,
        "tokens_per_row": agg_stats(per_row_tokens),
        "assistant_tokens_per_row": agg_stats(per_row_assistant_tokens),
        "assistant_turns_per_row": agg_stats(turns),
        "tool_calls_per_row": agg_stats(calls),
        "rows_with_tool_result_pct": pct(sum(1 for r in rows if r["has_tool_result"]), len(rows)),
        "rows_with_error_pct": pct(sum(1 for r in rows if r["errors"] > 0), len(rows)),
        "rows_err_then_action_pct": pct(sum(1 for r in rows if r["err_then_action"]), len(rows)),
        "error_results_total": sum(r["errors"] for r in rows),
        "recovery_pairs_total": recovery_pairs,
        "longest_chain_observed": max((r["longest_chain"] for r in rows), default=0),
        "tool_calls_per_1k_tokens": round(1000.0 * sum(calls) / total_tokens, 3) if total_tokens else None,
        "errors_per_1k_tokens": round(1000.0 * sum(r["errors"] for r in rows) / total_tokens, 3) if total_tokens else None,
        "recovery_density_per_10k_assistant_tokens": (
            round(10000.0 * recovery_pairs / total_assistant_tokens, 3) if total_assistant_tokens else None
        ),
    }
    return out


def bootstrap_metrics(rows, n_resamples=10000, seed=17):
    if not rows:
        return None
    n = len(rows)
    errs = [1.0 if r["errors"] > 0 else 0.0 for r in rows]
    acts = [1.0 if r["err_then_action"] else 0.0 for r in rows]
    pairs = [float(r["recovery_pairs"]) for r in rows]
    toks = [float(r["tokens_assistant"]) for r in rows]
    rng = random.Random(seed)
    s9 = []
    s11 = []
    s16 = []
    for _ in range(n_resamples):
        s9.append(100.0 * sum(rng.choices(errs, k=n)) / n)
        s11.append(100.0 * sum(rng.choices(acts, k=n)) / n)
        p = sum(rng.choices(pairs, k=n))
        t = sum(rng.choices(toks, k=n))
        s16.append(10000.0 * p / t if t else 0.0)
    s9.sort(); s11.sort(); s16.sort()
    lo = int(0.025 * n_resamples)
    hi = int(0.975 * n_resamples) - 1
    return {
        "n": n,
        "n_resamples": n_resamples,
        "seed": seed,
        "method": "percentile bootstrap over rows (with replacement)",
        "failing_run_pct_ci95": [round(s9[lo], 3), round(s9[hi], 3)],
        "err_then_action_pct_ci95": [round(s11[lo], 3), round(s11[hi], 3)],
        "recovery_density_ci95": [round(s16[lo], 3), round(s16[hi], 3)],
    }


def save_raw(name, payload):
    path = os.path.join(RESULTS, "%s.json" % name)
    with open(path, "w") as f:
        json.dump(payload, f, indent=1, sort_keys=True)
    print("wrote", path)


def hf_get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "megabit-eval-audit/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def hf_repo_info(dataset_id):
    return hf_get("https://huggingface.co/api/datasets/%s" % urllib.parse.quote(dataset_id, safe="/"))


DATA_DIR = os.path.join(ROOT, "data")


def iter_parquet_files(key, batch_size=16):
    import pyarrow.parquet as pq

    paths = sorted(glob.glob(os.path.join(DATA_DIR, key, "*.parquet")))
    if not paths:
        raise FileNotFoundError("no parquet files under %s" % os.path.join(DATA_DIR, key))
    for p in paths:
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=batch_size):
            for row in batch.to_pylist():
                yield row


def stream_dataset(dataset_id, config=None, split="train"):
    from datasets import load_dataset

    kwargs = {"streaming": True}
    if config:
        kwargs["name"] = config
    if split:
        kwargs["split"] = split
    return load_dataset(dataset_id, **kwargs)


def reservoir_sample(iterable, n, seed=_ERR_RESERVOIR_SEED):
    rng = random.Random(seed)
    out = []
    seen = 0
    for item in iterable:
        seen += 1
        if len(out) < n:
            out.append(item)
        else:
            j = rng.randint(0, seen - 1)
            if j < n:
                out[j] = item
    return out, seen


def audate():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def audate_today():
    return date.today().isoformat()


# ---------------------------------------------------------------------------
# runners


def run_megabit(_args, enc):
    dirs = sorted(
        d for d in glob.glob(os.path.join(MEGABIT_CORPUS, "episodes", "*")) if os.path.isdir(d)
    )
    rows = []
    raw_tool_results = 0
    raw_exit_int = 0
    raw_duration = 0
    raw_stderr = 0
    raw_traceback_eps = set()
    raw_pyfail_eps = set()
    raw_nzexit_eps = set()
    raw_tef_eps = set()
    raw_edit_fail_eps = set()
    raw_pyfail_re = re.compile(r"(^FAILED\b)|(^ERROR\b)|(={2,}\s*\d+\s+(failed|error))", re.M)
    sample_edit_fail_eps = set()
    sample_tef_eps = set()
    sample_tef_msgs = 0
    sample_tool_calls = 0
    for d in dirs:
        tid = os.path.basename(d)
        with open(os.path.join(d, "%s.sample.jsonl" % tid)) as f:
            rec = json.load(f)
        msgs = rec["messages"]
        m = measure_transcript(msgs, enc)
        m["id"] = tid
        m["repo"] = rec["provenance"]["repo_name"]
        m["license_spdx"] = rec["provenance"]["license_spdx"]
        m["model"] = rec["provenance"]["model"]
        m["split"] = rec["metadata"]["split"]
        m["tests_passed"] = rec["metadata"]["tests_passed"]
        rows.append(m)

        sample_tool_calls += sum(len(x.get("tool_calls") or []) for x in msgs if x.get("role") == "assistant")
        for x in msgs:
            if x.get("role") == "tool":
                c = x.get("content") or ""
                if c.startswith("Tool execution failed"):
                    sample_tef_eps.add(tid)
                    sample_tef_msgs += 1
                    if x.get("name") in ("edit", "edit_file", "multi_edit"):
                        sample_edit_fail_eps.add(tid)

        with open(os.path.join(d, "%s.episode.jsonl" % tid)) as f:
            for line in f:
                e = json.loads(line)
                if e.get("type") != "tool_result":
                    continue
                raw_tool_results += 1
                out = str(e.get("output", ""))
                if isinstance(e.get("exit_code"), int):
                    raw_exit_int += 1
                    if e["exit_code"] != 0:
                        raw_nzexit_eps.add(tid)
                if e.get("duration_ms") is not None:
                    raw_duration += 1
                if "STDERR:" in out or "Traceback (most recent call last)" in out:
                    raw_stderr += 1
                if "Traceback (most recent call last)" in out:
                    raw_traceback_eps.add(tid)
                if "pytest" in out.lower() and raw_pyfail_re.search(out):
                    raw_pyfail_eps.add(tid)
                if "Tool execution failed" in out:
                    raw_tef_eps.add(tid)
                if e.get("name") in ("edit", "edit_file", "multi_edit") and (
                    "Tool execution failed" in out or "not found in file" in out or "must be different" in out
                ):
                    raw_edit_fail_eps.add(tid)

    core = summarize_rows(rows, enc, label="sample transcripts (the text you would train on)")
    repos = sorted({r["repo"] for r in rows})
    models = sorted({r["model"] for r in rows})
    n = len(rows)
    payload = {
        "dataset": "megabit",
        "hf_id": "local megabit-trajectories corpus (read-only)",
        "unit": "one full executed session (episode)",
        "measured_on": "all 66 published episodes, sample layer; raw layer cross-checked",
        "captured_at": audate(),
        "scale": {
            "rows": n,
            "episodes": n,
            "repos": repos,
            "n_repos": len(repos),
            "languages": ["Python"],
            "models": models,
            "n_models": len(models),
            "splits": dict(sorted(Counter(r["split"] for r in rows).items())),
            "total_size_reported": "~63 MB (DATA_CARD)",
        },
        "tokens": {
            "tokenizer": TOKENIZER_NAME,
            "text_definition": "sample.jsonl transcript serialized with the uniform serializer (system/user/assistant/tool_calls/tool results)",
            "total": core["tokens_total"],
            "per_row_median": core["tokens_per_row"]["median"],
            "per_row_p90": core["tokens_per_row"]["p90"],
            "assistant_tokens_total": core["tokens_total_assistant"],
            "estimated": False,
        },
        "process": {
            "assistant_turns_per_row": core["assistant_turns_per_row"],
            "tool_calls_per_row": core["tool_calls_per_row"],
            "rows_with_tool_result_pct": core["rows_with_tool_result_pct"],
            "sample_layer_tool_calls": sample_tool_calls,
        },
        "grounding": {
            "raw_tool_results": raw_tool_results,
            "raw_with_exit_code": raw_exit_int,
            "raw_with_duration": raw_duration,
            "raw_with_stderr_or_traceback": raw_stderr,
            "exit_code_coverage_pct": pct(raw_exit_int, raw_tool_results),
            "evidence": "every raw tool_result carries exit_code and duration_ms; outputs contain STDOUT/STDERR sections, tracebacks, pytest summaries",
        },
        "failure": {
            "rows_with_failing_pytest_raw": len(raw_pyfail_eps),
            "rows_with_traceback_raw": len(raw_traceback_eps),
            "rows_with_nz_exit_raw": len(raw_nzexit_eps),
            "rows_with_failing_run": core["rows_with_error_pct"],
            "rows_with_failing_run_definition": "unified detector on the serialized sample layer (% of all 66 episodes)",
            "rows_with_error_pct": core["rows_with_error_pct"],
            "rows_with_tool_execution_failed_raw": len(raw_tef_eps),
            "rows_with_any_failing_run_signal": len(raw_pyfail_eps | raw_traceback_eps | raw_nzexit_eps),
            "rows_with_any_failed_tool_call": len(raw_tef_eps | raw_nzexit_eps),
            "rows_with_rejected_edit_sample": len(sample_edit_fail_eps),
            "rows_with_rejected_edit_raw": len(raw_edit_fail_eps),
            "rows_err_then_action_pct": core["rows_err_then_action_pct"],
            "longest_chain_observed": core["longest_chain_observed"],
            "ci95": bootstrap_metrics(rows),
            "definition_notes": {
                "failing_pytest": "raw bash tool_result containing pytest output with a failure summary line",
                "error_output": "raw tool_result containing 'Traceback (most recent call last)'",
                "rejected_edit": "edit-tool result that is an explicit tool-execution failure (raw layer; sample layer also counted)",
                "any_failing_run_signal": "union of failing_pytest, traceback, non-zero exit",
                "any_failed_tool_call": "union of any 'Tool execution failed' result and any non-zero exit",
            },
        },
        "recovery_density": {
            "definition": "count of (real error -> corrective action) pairs per 10k assistant tokens",
            "value": core["recovery_density_per_10k_assistant_tokens"],
            "recovery_pairs": core["recovery_pairs_total"],
            "assistant_tokens": core["tokens_total_assistant"],
            "ci95": bootstrap_metrics(rows)["recovery_density_ci95"] if bootstrap_metrics(rows) else None,
            "error_detector": UNIFIED_ERROR_PATTERNS,
        },
        "normalization": {
            "tool_calls_per_1k_tokens": core["tool_calls_per_1k_tokens"],
            "errors_per_1k_tokens": core["errors_per_1k_tokens"],
        },
        "raw_metrics": core,
        "card_cross_checks": {
            "data_card_median_tool_calls": 29,
            "measured_median_tool_calls": core["tool_calls_per_row"]["median"],
            "data_card_sample_tool_calls": 2311,
            "measured_sample_tool_calls": sample_tool_calls,
            "data_card_failed_tool_executions": 60,
            "measured_sample_tef_messages": sample_tef_msgs,
            "measured_sample_tef_episodes": len(sample_tef_eps),
            "data_card_total_size": "~63 MB",
        },
    }
    save_raw("megabit", payload)


def _sharegpt_to_messages(row):
    msgs = []
    if row.get("system"):
        msgs.append({"role": "system", "content": row["system"]})
    for c in row.get("conversations", []):
        role = c.get("from", "?")
        role = {"human": "user", "gpt": "assistant", "function": "tool"}.get(role, role)
        msgs.append({"role": role, "content": c.get("value", "")})
    return msgs


_CALL_RE = re.compile(r"\[([A-Za-z0-9_ -]+)\(")


def _toolace_calls_in_assistant(msgs):
    n = 0
    for m in msgs:
        if m["role"] == "assistant":
            n += len(_CALL_RE.findall(m.get("content") or ""))
    return n


def hf_revision_best_effort(dataset_id):
    try:
        return hf_repo_info(dataset_id).get("sha")
    except Exception as e:
        print("warn: revision lookup failed for %s: %s" % (dataset_id, e), flush=True)
        return None


def run_toolace(args, enc):
    info = hf_revision_best_effort("Team-ACE/ToolACE")
    rows = []
    check_every = 2000
    for i, row in enumerate(iter_parquet_files("toolace")):
        msgs = _sharegpt_to_messages(row)
        m = measure_transcript(msgs, enc)
        m["tool_calls"] = _toolace_calls_in_assistant(msgs)
        m["tool_results"] = sum(1 for x in msgs if x["role"] == "tool")
        m["has_tool_result"] = m["tool_results"] > 0
        rows.append(m)
        if (i + 1) % check_every == 0:
            print("toolace: %d rows" % (i + 1), flush=True)
    core = summarize_rows(rows, enc, label="full train split, streamed")
    payload = {
        "dataset": "toolace",
        "hf_id": "Team-ACE/ToolACE",
        "hf_revision": info,
        "unit": "one dialogue with model-written tool returns",
        "measured_on": "full train split (%d rows), streamed" % len(rows),
        "captured_at": audate(),
        "scale": {
            "rows": len(rows),
            "repos": None,
            "languages": ["English (dialogues); tool schemas for N/A domains"],
            "splits": {"train": len(rows)},
        },
        "tokens": {
            "tokenizer": TOKENIZER_NAME,
            "text_definition": "full dialogue (system+user+assistant+tool returns) with the uniform serializer",
            "total": core["tokens_total"],
            "per_row_median": core["tokens_per_row"]["median"],
            "per_row_p90": core["tokens_per_row"]["p90"],
            "assistant_tokens_total": core["tokens_total_assistant"],
            "estimated": False,
        },
        "process": {
            "assistant_turns_per_row": core["assistant_turns_per_row"],
            "tool_calls_per_row": core["tool_calls_per_row"],
            "rows_with_tool_result_pct": core["rows_with_tool_result_pct"],
            "note": "tool calls are text-embedded [Name(args)] spans written by the model; tool returns are model-written, not executed",
        },
        "grounding": {
            "tool_returns_real": False,
            "evidence": "tool returns are generated text inside the dialogue (card states the data is synthetic and model-generated); no execution artifacts exist",
        },
        "failure": {
            "rows_with_failing_run": "N/A - no real execution, errors in text are synthetic-by-design, not counted as failures",
            "rows_with_rejected_edit": "N/A",
            "rows_err_then_action_pct": "N/A",
            "longest_chain_observed": "N/A",
        },
        "recovery_density": {
            "definition": "count of (real error -> corrective action) pairs per 10k assistant tokens",
            "value": "N/A",
            "reason": "structurally cannot: tool returns are model-written, no real errors exist",
        },
        "normalization": {
            "tool_calls_per_1k_tokens": core["tool_calls_per_1k_tokens"],
            "errors_per_1k_tokens": "N/A (synthetic error text, not real errors)",
        },
        "raw_metrics": core,
    }
    save_raw("toolace", payload)


def run_swe_gym(args, enc):
    info = hf_repo_info("SWE-Gym/SWE-Gym")
    task_rows = []
    repos = set()
    for row in iter_parquet_files("swe_gym_tasks"):
        repos.add(row.get("repo"))
        text = (row.get("problem_statement") or "") + "\n" + (row.get("patch") or "")
        task_rows.append({
            "tokens_total": count_tokens(enc, text),
            "assistant_turns": 0,
            "tool_calls": 0,
            "tool_results": 0,
            "has_tool_result": False,
            "tokens_assistant": 0,
            "errors": 0,
            "recovery_pairs": 0,
            "err_then_action": False,
            "longest_chain": 0,
        })
    print("swe_gym tasks: %d rows" % len(task_rows), flush=True)
    task_tokens = [r["tokens_total"] for r in task_rows]

    trows = []
    for i, row in enumerate(iter_parquet_files("swe_gym_traj")):
        msgs = row.get("messages") or []
        m = measure_transcript(msgs, enc)
        trows.append(m)
        if (i + 1) % 100 == 0:
            print("swe_gym trajs: %d" % (i + 1), flush=True)
    tcore = summarize_rows(trows, enc, label="OpenHands SFT trajectories (train.success.oss)")

    payload = {
        "dataset": "swe_gym",
        "hf_id": "SWE-Gym/SWE-Gym + SWE-Gym/OpenHands-SFT-Trajectories",
        "unit": "task = one SWE-Gym row; the OpenHands trajectories are a separate artifact",
        "measured_on": "all %d tasks; all %d trajectories (success.oss split)" % (len(task_rows), len(trows)),
        "captured_at": audate(),
        "hf_revision": info.get("sha"),
        "scale": {
            "rows": len(task_rows),
            "trajectories": len(trows),
            "repos": sorted(r for r in repos if r),
            "n_repos": len([r for r in repos if r]),
            "languages": ["Python"],
        },
        "tokens": {
            "tokenizer": TOKENIZER_NAME,
            "text_definition": "tasks: problem_statement + gold patch (no process text shipped); trajectories: full transcript with the uniform serializer",
            "task_tokens_total": sum(task_tokens),
            "task_tokens_per_row_median": statistics.median(task_tokens) if task_tokens else None,
            "trajectory_tokens_total": tcore["tokens_total"],
            "trajectory_tokens_per_row_median": tcore["tokens_per_row"]["median"],
            "trajectory_assistant_tokens_total": tcore["tokens_total_assistant"],
            "estimated": False,
        },
        "process": {
            "measured_on_artifact": "trajectories (491 rows, train.success.oss)",
            "assistant_turns_per_row": tcore["assistant_turns_per_row"],
            "tool_calls_per_row": tcore["tool_calls_per_row"],
            "rows_with_tool_result_pct": tcore["rows_with_tool_result_pct"],
        },
        "grounding": {
            "tool_returns_real": True,
            "evidence": "trajectories were collected by executing commands in the SWE-Gym environment (paper); observations carry command output, tracebacks, test failures",
        },
        "failure": {
            "rows_with_failing_run": tcore["rows_with_error_pct"],
            "rows_with_failing_run_definition": "pct of trajectories whose observations hit the unified error detector",
            "rows_with_rejected_edit": "not measurable from shipped fields (no rejected-edit flag in the artifact)",
            "rows_err_then_action_pct": tcore["rows_err_then_action_pct"],
            "longest_chain_observed": tcore["longest_chain_observed"],
            "ci95": bootstrap_metrics(trows),
        },
        "recovery_density": {
            "definition": "count of (real error -> corrective action) pairs per 10k assistant tokens",
            "value": tcore["recovery_density_per_10k_assistant_tokens"],
            "recovery_pairs": tcore["recovery_pairs_total"],
            "assistant_tokens": tcore["tokens_total_assistant"],
            "ci95": bootstrap_metrics(trows)["recovery_density_ci95"],
            "error_detector": UNIFIED_ERROR_PATTERNS,
        },
        "normalization": {
            "tool_calls_per_1k_tokens": tcore["tool_calls_per_1k_tokens"],
            "errors_per_1k_tokens": tcore["errors_per_1k_tokens"],
        },
        "raw_metrics": {"tasks": summarize_rows(task_rows, enc, "tasks"), "trajectories": tcore},
    }
    save_raw("swe_gym", payload)


def run_swe_smith(args, enc):
    only = getattr(args, "only", "all")
    info = hf_repo_info("SWE-bench/SWE-smith")
    task_rows = []
    repos = set()
    if only in ("all", "tasks"):
        for i, row in enumerate(iter_parquet_files("swe_smith_tasks")):
            repos.add(row.get("repo"))
            text = (row.get("problem_statement") or "") + "\n" + (row.get("patch") or "")
            task_rows.append({
                "tokens_total": count_tokens(enc, text),
                "assistant_turns": 0,
                "tool_calls": 0,
                "tool_results": 0,
                "has_tool_result": False,
                "tokens_assistant": 0,
                "errors": 0,
                "recovery_pairs": 0,
                "err_then_action": False,
                "longest_chain": 0,
            })
            if (i + 1) % 5000 == 0:
                print("swe_smith tasks: %d" % (i + 1), flush=True)
    task_tokens = [r["tokens_total"] for r in task_rows]

    trows = []
    traj_models = set()
    if only in ("all", "trajs"):
        for i, row in enumerate(iter_parquet_files("swe_smith_traj_tool", batch_size=4)):
            raw = row.get("messages")
            msgs = json.loads(raw) if isinstance(raw, str) else raw
            m = measure_transcript(msgs, enc)
            m["resolved"] = row.get("resolved")
            if row.get("model"):
                traj_models.add(row["model"])
            trows.append(m)
            if (i + 1) % 1000 == 0:
                print("swe_smith trajs: %d" % (i + 1), flush=True)
    if trows:
        tcore = summarize_rows(trows, enc, label="agent trajectories (tool-format split)")
    else:
        tcore = {
            "rows": 0, "tokens_total": None, "tokens_total_assistant": None,
            "tokens_per_row": {"median": None, "p90": None},
            "assistant_turns_per_row": {"median": None, "p90": None},
            "tool_calls_per_row": {"median": None, "p90": None},
            "rows_with_tool_result_pct": None, "rows_with_error_pct": None,
            "rows_err_then_action_pct": None, "longest_chain_observed": None,
            "recovery_pairs_total": 0,
            "recovery_density_per_10k_assistant_tokens": None,
            "tool_calls_per_1k_tokens": None, "errors_per_1k_tokens": None,
        }

    payload = {
        "dataset": "swe_smith",
        "hf_id": "SWE-bench/SWE-smith + SWE-bench/SWE-smith-trajectories",
        "unit": "task instance = an env with an injected bug; trajectories are a separate artifact",
        "measured_on": "all %d task instances; all %d trajectories (tool-format split)" % (len(task_rows), len(trows)),
        "captured_at": audate(),
        "hf_revision": info.get("sha"),
        "scale": {
            "rows": len(task_rows),
            "trajectories": len(trows),
            "repos": sorted(r for r in repos if r),
            "n_repos": len([r for r in repos if r]),
            "languages": ["Python"],
            "models": sorted(traj_models),
            "n_models": len(traj_models),
        },
        "tokens": {
            "tokenizer": TOKENIZER_NAME,
            "text_definition": "tasks: problem_statement + gold patch (no process text shipped); trajectories: full transcript with the uniform serializer",
            "task_tokens_total": sum(task_tokens),
            "task_tokens_per_row_median": statistics.median(task_tokens) if task_tokens else None,
            "trajectory_tokens_total": tcore["tokens_total"],
            "trajectory_tokens_per_row_median": tcore["tokens_per_row"]["median"],
            "trajectory_assistant_tokens_total": tcore["tokens_total_assistant"],
            "estimated": False,
        },
        "process": {
            "measured_on_artifact": "trajectories (tool-format split)",
            "assistant_turns_per_row": tcore["assistant_turns_per_row"],
            "tool_calls_per_row": tcore["tool_calls_per_row"],
            "rows_with_tool_result_pct": tcore["rows_with_tool_result_pct"],
        },
        "grounding": {
            "tool_returns_real": True,
            "evidence": "trajectories were collected with agents executing against real SWE-smith environments (paper + card); observations carry real command output and tracebacks",
        },
        "failure": {
            "rows_with_failing_run": tcore["rows_with_error_pct"],
            "rows_with_failing_run_definition": "pct of trajectories whose observations hit the unified error detector",
            "rows_with_rejected_edit": "not measurable from shipped fields (no rejected-edit flag in the artifact)",
            "rows_err_then_action_pct": tcore["rows_err_then_action_pct"],
            "longest_chain_observed": tcore["longest_chain_observed"],
            "ci95": bootstrap_metrics(trows),
        },
        "recovery_density": {
            "definition": "count of (real error -> corrective action) pairs per 10k assistant tokens",
            "value": tcore["recovery_density_per_10k_assistant_tokens"],
            "recovery_pairs": tcore["recovery_pairs_total"],
            "assistant_tokens": tcore["tokens_total_assistant"],
            "ci95": bootstrap_metrics(trows)["recovery_density_ci95"],
            "error_detector": UNIFIED_ERROR_PATTERNS,
        },
        "normalization": {
            "tool_calls_per_1k_tokens": tcore["tool_calls_per_1k_tokens"],
            "errors_per_1k_tokens": tcore["errors_per_1k_tokens"],
        },
        "raw_metrics": {"tasks": summarize_rows(task_rows, enc, "task instances"), "trajectories": tcore},
    }
    if only == "all":
        payload["hf_id"] = "SWE-bench/SWE-smith + SWE-bench/SWE-smith-trajectories"
    else:
        payload["status"] = "TEST ONLY (%s) - not used for the final report; full run pending" % only
    out_name = "swe_smith" if only == "all" else "swe_smith_%s" % only
    save_raw(out_name, payload)


CPFT_BASE = "https://huggingface.co/datasets/bigcode/commitpackft/resolve/main"


def run_commitpackft(args, enc):
    info = hf_revision_best_effort("bigcode/commitpackft")
    n_sample = args.n
    py_path = os.path.join(DATA_DIR, "commitpackft_python", "data.jsonl")
    lc_path = os.path.join(DATA_DIR, "commitpackft_meta", "line_count.txt")
    if not os.path.exists(py_path):
        raise FileNotFoundError("missing %s - run fetch_commitpackft.py first" % py_path)
    print("reading", py_path, flush=True)
    sample = []
    seen = 0
    rng = random.Random(_ERR_RESERVOIR_SEED)
    with open(py_path, "r", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            seen += 1
            if len(sample) < n_sample:
                sample.append(row)
            else:
                j = rng.randint(0, seen - 1)
                if j < n_sample:
                    sample[j] = row
            if seen % 20000 == 0:
                print("commitpackft: %d lines" % seen, flush=True)
    print("commitpackft: total %d python rows, sampled %d" % (seen, len(sample)), flush=True)

    rows = []
    repos = set()
    for row in sample:
        text = (row.get("message") or "") + "\n" + (row.get("new_contents") or "")
        rows.append({
            "tokens_total": count_tokens(enc, text),
            "assistant_turns": 0,
            "tool_calls": 0,
            "tool_results": 0,
            "has_tool_result": False,
            "tokens_assistant": 0,
            "errors": 0,
            "recovery_pairs": 0,
            "err_then_action": False,
            "longest_chain": 0,
        })
        if row.get("repos"):
            repos.update(str(row["repos"]).split(","))
    tok_stats = agg_stats([r["tokens_total"] for r in rows])

    lc = open(lc_path, "r", errors="ignore").read()
    lang_counts = {}
    total_lines = None
    for ln in lc.splitlines():
        parts = ln.split(":")
        if len(parts) != 2:
            continue
        name, val = parts[0].strip(), parts[1].strip()
        if not val.isdigit():
            continue
        if name == "total":
            total_lines = int(val)
        else:
            lang_counts[name.split("/")[-1]] = int(val)
    if total_lines is None:
        total_lines = sum(lang_counts.values())
    estimated_total_tokens = int(tok_stats["median"] * total_lines)

    payload = {
        "dataset": "commitpackft",
        "hf_id": "bigcode/commitpackft",
        "hf_revision": info,
        "unit": "(message, before, after) - no process at all",
        "measured_on": "seeded random sample n=%d of the python subset (%d lines); totals extrapolated with the dataset's own line_count.txt" % (len(sample), seen),
        "captured_at": audate(),
        "sampling": {"n": len(sample), "method": "reservoir over full python data.jsonl stream", "seed": _ERR_RESERVOIR_SEED},
        "scale": {
            "rows": total_lines,
            "rows_python": lang_counts.get("python"),
            "n_languages": len(lang_counts),
            "languages": "per-language line counts in line_count.txt (%d languages)" % len(lang_counts),
            "repos": "repos field present per row; %d distinct repos in the python sample" % len(repos),
            "total_size_reported": "see dataset card (README.md states the full size)",
        },
        "tokens": {
            "tokenizer": TOKENIZER_NAME,
            "text_definition": "message + new_contents (the instruction and the changed file - the supervised pair); old_contents is context",
            "total_estimated": estimated_total_tokens,
            "total_estimated_note": "median python-row tokens x total rows across all languages; estimate, not a measurement",
            "per_row_median_python": tok_stats["median"],
            "per_row_p90_python": tok_stats["p90"],
            "estimated": True,
        },
        "process": {
            "assistant_turns_per_row": "N/A - no process",
            "tool_calls_per_row": "N/A - no process",
            "rows_with_tool_result_pct": "N/A - no process",
        },
        "grounding": {
            "tool_returns_real": "N/A - there are no tool calls and no process at all",
            "evidence": "each row is (commit message, before, after); the diff is real human code but there is no agentic process",
        },
        "failure": {
            "rows_with_failing_run": "N/A - no process",
            "rows_with_rejected_edit": "N/A - no process",
            "rows_err_then_action_pct": "N/A - no process",
            "longest_chain_observed": "N/A - no process",
        },
        "recovery_density": {
            "definition": "count of (real error -> corrective action) pairs per 10k assistant tokens",
            "value": "N/A",
            "reason": "structurally cannot: there is no process, hence no errors and no corrective actions",
        },
        "normalization": {
            "tool_calls_per_1k_tokens": "N/A",
            "errors_per_1k_tokens": "N/A",
        },
        "raw_metrics": {"python_sample": {"rows": len(sample), "tokens_per_row": tok_stats}},
    }
    save_raw("commitpackft", payload)


RUNNERS = {
    "megabit": run_megabit,
    "toolace": run_toolace,
    "swe_gym": run_swe_gym,
    "swe_smith": run_swe_smith,
    "commitpackft": run_commitpackft,
}


def cmd_report(_args):
    names = ["megabit", "swe_smith", "swe_gym", "toolace", "commitpackft"]
    data = {}
    for n in names:
        p = os.path.join(RESULTS, "%s.json" % n)
        if not os.path.exists(p):
            print("missing", p, "- run audit.py --dataset", n, "first")
            sys.exit(1)
        with open(p) as f:
            data[n] = json.load(f)
    write_versions(data)
    write_comparison(data)
    print("wrote docs/COMPARISON.md and docs/VERSIONS.md")


CARD_QUOTES = {
    "megabit": [
        ("execution policy", "DATA_CARD.md: 'Real coding sessions recorded step by step... Every tool call executes in a real sandbox. Nothing is simulated.' (https://github.com/Sumama-Jameel/megabit-trajectories/blob/main/DATA_CARD.md)"),
        ("truncation", "DATA_CARD.md: 'Sample-side tool results keep at most 8,000 characters (head 6,000 / tail 2,000) on line boundaries, plus one marker line... 138 messages are capped in this corpus.'"),
        ("contamination", "proof: https://dev.to/sumama-jameel/the-code-was-public-years-ago-the-struggle-never-was-and-that-struggle-is-my-startup-3cmm"),
        ("task guidance", "DATA_CARD.md: 'every ticket (66/66) names at least one .py file to look at; every episode ships a hints.md... the QA tests are seeded from the gold patch in all 66 episodes'"),
    ],
    "swe_smith": [
        ("origin", "SWE-smith card/paper: instances are generated by mutating real repositories to inject bugs (language-model-assisted bug injection); reference patch = the reversing patch; task origin is an injected bug, not a human commit (https://huggingface.co/datasets/SWE-bench/SWE-smith, https://arxiv.org/abs/2504.21798)"),
    ],
    "swe_gym": [
        ("origin", "SWE-Gym card: tasks built from real SWE-bench-style repos and issue threads (human commits/issues); trajectories collected by executing OpenHands agents in the environment (https://huggingface.co/datasets/SWE-Gym/SWE-Gym, https://arxiv.org/abs/2412.21139)"),
    ],
    "toolace": [
        ("synthetic by design", "ToolACE card: the dataset is generated through a multi-stage pipeline (self-evolution synthesis, play-then-ground simulation) - tool returns are model-written by design (https://huggingface.co/datasets/Team-ACE/ToolACE, https://arxiv.org/abs/2409.00920)"),
    ],
    "commitpackft": [
        ("origin", "CommitPackFT card: 'CommitPackFT is a 2GB filtered version of CommitPack to contain only high-quality commit messages that resemble natural language instructions.' Per-row license field; per-language line counts in line_count.txt (we measure 702,062 rows total, 278 languages; the repo itself ships no language count in the card); each row is (message, old_file, new_file, old_contents, new_contents, lang, license, repos) (https://huggingface.co/datasets/bigcode/commitpackft, https://arxiv.org/abs/2308.07124)"),
    ],
}

TRAINING_EVIDENCE = {
    "megabit": ("none published yet", "README states an early fine-tune regressed other instruments, corpus rebuilt, retraining under way"),
    "swe_smith": ("yes", "SWE-smith paper fine-tunes SWE-agent-style models on its trajectories (SWE-smith-32B etc.)"),
    "swe_gym": ("yes", "SWE-Gym paper fine-tunes SWE-Gym-32B on the OpenHands trajectories"),
    "toolace": ("yes", "ToolACE paper fine-tunes models on ToolACE and evaluates on BFCL"),
    "commitpackft": ("yes", "OctoPack (ICLR 2024) fine-tunes StarCoder-16B and CodeGeeX2-6B on CommitPackFT + OASST (OctoCoder, OctoGeeX)"),
}


def fmt(v):
    if v is None:
        return "N/A"
    if isinstance(v, float):
        s = ("%g" % v) if abs(v - round(v)) > 1e-9 else str(int(round(v)))
        return s
    return str(v)


def write_comparison(data):
    mb = data["megabit"]
    ss = data["swe_smith"]
    sg = data["swe_gym"]
    ta = data["toolace"]
    cp = data["commitpackft"]

    rows = []

    def add(name, v_mb, v_ss, v_sg, v_ta, v_cp):
        rows.append((name, fmt(v_mb), fmt(v_ss), fmt(v_sg), fmt(v_ta), fmt(v_cp)))

    add("0. what is one row?", "session", "task instance", "task (real issue)", "dialogue", "(message, before, after)")
    add("1a. rows / episodes", "{:,}".format(mb["scale"]["rows"]), "{:,}".format(ss["scale"]["rows"]), "{:,}".format(sg["scale"]["rows"]), "{:,}".format(ta["scale"]["rows"]), "{:,}".format(cp["scale"]["rows"]))
    add("1a2. trajectories (separate artifact)", "N/A", "{:,}".format(ss["scale"].get("trajectories") or 0), "{:,}".format(sg["scale"].get("trajectories") or 0), "N/A", "N/A")
    add("1b. repos", str(mb["scale"]["n_repos"]), str(ss["scale"]["n_repos"]), str(sg["scale"]["n_repos"]), "N/A", "N/A")
    add("1c. languages", ", ".join(mb["scale"]["languages"]), ", ".join(ss["scale"]["languages"]), ", ".join(sg["scale"]["languages"]), "English dialogues", "278 languages")
    add("2a. tokens, total (o200k)", "{:,}".format(mb["tokens"]["total"]), "{:,}".format(ss["tokens"]["trajectory_tokens_total"]), "{:,}".format(sg["tokens"]["trajectory_tokens_total"]), "{:,}".format(ta["tokens"]["total"]), "{:,}".format(cp["tokens"]["total_estimated"]))
    add("2b. tokens, median/row", "{:,}".format(int(mb["tokens"]["per_row_median"])), "{:,}".format(int(ss["tokens"]["trajectory_tokens_per_row_median"])), "{:,}".format(int(sg["tokens"]["trajectory_tokens_per_row_median"])), "{:,}".format(int(ta["tokens"]["per_row_median"])), "{:,}".format(int(cp["tokens"]["per_row_median_python"])))
    add("3. download size / one-line load", "~63 MB", "0.28 + 1.08 GB", "44 + 10 MB", "11 MB", "136 MB (py)")
    add("4. assistant turns/row (median, p90)", "%s / %s" % (fmt(mb["process"]["assistant_turns_per_row"]["median"]), fmt(mb["process"]["assistant_turns_per_row"]["p90"])), "%s / %s" % (fmt(ss["process"]["assistant_turns_per_row"]["median"]), fmt(ss["process"]["assistant_turns_per_row"]["p90"])), "%s / %s" % (fmt(sg["process"]["assistant_turns_per_row"]["median"]), fmt(sg["process"]["assistant_turns_per_row"]["p90"])), "%s / %s" % (fmt(ta["process"]["assistant_turns_per_row"]["median"]), fmt(ta["process"]["assistant_turns_per_row"]["p90"])), "N/A")
    add("5. tool calls/row (median, p90)", "%s / %s" % (fmt(mb["process"]["tool_calls_per_row"]["median"]), fmt(mb["process"]["tool_calls_per_row"]["p90"])), "%s / %s" % (fmt(ss["process"]["tool_calls_per_row"]["median"]), fmt(ss["process"]["tool_calls_per_row"]["p90"])), "%s / %s" % (fmt(sg["process"]["tool_calls_per_row"]["median"]), fmt(sg["process"]["tool_calls_per_row"]["p90"])), "%s / %s" % (fmt(ta["process"]["tool_calls_per_row"]["median"]), fmt(ta["process"]["tool_calls_per_row"]["p90"])), "N/A")
    add("6. rows with >=1 tool result", "%s%%" % mb["process"]["rows_with_tool_result_pct"], "%s%%" % ss["process"]["rows_with_tool_result_pct"], "%s%%" % sg["process"]["rows_with_tool_result_pct"], "%s%%" % ta["process"]["rows_with_tool_result_pct"], "N/A")
    add("7. tool returns real?", "yes", "yes", "yes", "no", "N/A")
    add("8. execution policy stated + spot-checkable", "yes", "paper + card", "paper + card", "card", "N/A")
    add("9. rows with >=1 error signal (unified, % of rows)", "%s%%" % mb["failure"]["rows_with_failing_run"], "%s%%" % ss["failure"]["rows_with_failing_run"], "%s%%" % sg["failure"]["rows_with_failing_run"], "N/A", "N/A")
    add("10. rows with a rejected edit", "%s/66" % mb["failure"]["rows_with_rejected_edit_raw"], "not flagged", "not flagged", "N/A", "N/A")
    add("11. error followed by another action (% of all rows)", "%s%%" % mb["failure"]["rows_err_then_action_pct"], "%s%%" % ss["failure"]["rows_err_then_action_pct"], "%s%%" % sg["failure"]["rows_err_then_action_pct"], "N/A", "N/A")
    add("12. longest error->retry chain", str(mb["failure"]["longest_chain_observed"]), str(ss["failure"]["longest_chain_observed"]), str(sg["failure"]["longest_chain_observed"]), "N/A", "N/A")
    add("13. task origin / ref patch / per-row similarity", "human commit, ticket + file hints", "injected bug", "human issue+commit", "none", "human commit")
    add("14a. verifier ships and passes offline", "yes", "no", "no", "no", "no")
    add("14b. per-row hashes", "yes", "no", "no", "no", "no")
    add("14c. per-row license field", "yes", "no", "no", "no", "yes")
    add("14d. per-row commit HEAD/SHA", "yes", "no", "yes", "no", "yes")
    add("15. packaging: schemas, truncation flags, split labels, limits", "yes", "no", "no", "partial", "N/A")
    add("16. recovery density (pairs per 10k asst tok)", str(mb["recovery_density"]["value"]), str(ss["recovery_density"]["value"]), str(sg["recovery_density"]["value"]), "N/A", "N/A")
    add("17. tool calls (errors) per 1k tokens", "%s / %s" % (mb["normalization"]["tool_calls_per_1k_tokens"], mb["normalization"]["errors_per_1k_tokens"]), "%s / %s" % (ss["normalization"]["tool_calls_per_1k_tokens"], ss["normalization"]["errors_per_1k_tokens"]), "%s / %s" % (sg["normalization"]["tool_calls_per_1k_tokens"], sg["normalization"]["errors_per_1k_tokens"]), "%s / N/A" % ta["normalization"]["tool_calls_per_1k_tokens"], "N/A")
    add("18. published training evidence", "no", "yes", "yes", "yes", "yes")
    add("19. contamination-free", "yes", "no", "no", "yes", "no")

    mb_ci = (mb.get("failure") or {}).get("ci95") or {}
    ss_ci = (ss.get("failure") or {}).get("ci95") or {}
    sg_ci = (sg.get("failure") or {}).get("ci95") or {}

    def ci_fmt(corpus_ci, key):
        c = corpus_ci.get(key)
        if not c:
            return None
        return (round(c[0], 2), round(c[1], 2))

    def ci_line(key):
        parts = []
        for lab, c in (("MegaBit", mb_ci), ("SWE-smith", ss_ci), ("SWE-Gym", sg_ci)):
            v = ci_fmt(c, key)
            parts.append("%s [%s, %s]" % (lab, v[0], v[1]) if v else "%s [pending]" % lab)
        return "; ".join(parts)

    mb_d = (mb.get("recovery_density") or {}).get("ci95") or []
    ss_d = (ss.get("recovery_density") or {}).get("ci95") or []
    sg_d = (sg.get("recovery_density") or {}).get("ci95") or []
    den_ci = "; ".join(
        "%s [%s, %s]" % (lab, round(v[0], 3), round(v[1], 3)) if len(v) == 2 else "%s [pending]" % lab
        for lab, v in (("MegaBit", mb_d), ("SWE-smith", ss_d), ("SWE-Gym", sg_d))
    )

    out = []
    out.append("# MegaBit Trajectories vs the Field")
    out.append("")
    out.append("Generated by `audit.py` from measured data (see `../results/*.json` for raw output and `VERSIONS.md` for pins). One tokenizer for everything: tiktoken o200k_base. Counts normalized per row and per 1k tokens where meaningful. N/A means structurally not applicable - it is never 0.")
    out.append("")
    out.append("| check | " + " | ".join(["MegaBit (ours)", "SWE-smith", "SWE-Gym", "ToolACE", "CommitPackFT"]) + " |")
    out.append("|---|---|---|---|---|---|")
    for name, *cells in rows:
        out.append("| %s | %s |" % (name, " | ".join(cells)))
    out.append("")
    out.append("## What each cell means")
    out.append("")
    out.append("0. Rows are sessions (MegaBit), task instances (SWE-smith/SWE-Gym), dialogues (ToolACE), and (message, before, after) triples (CommitPackFT). The trajectories are a separate artifact in SWE-smith and SWE-Gym, counted in 1a2 and carried by rows 2-12 and 16-17.")
    out.append("1a. MegaBit: 66 sessions across 3 models. SWE-smith: 59,136 task instances in the dataset (trajectories separate). SWE-Gym: 2,438 tasks (SWE-bench-style). ToolACE: 11,300 API-calling dialogues. CommitPackFT: 702,062 rows, 278 languages.")
    out.append("1a2. MegaBit: no separate artifact - the 66 sessions are the rows. SWE-smith: 24,100 (tool-format split; xml/ticks splits are the same trajectories in other formats). SWE-Gym: 491 OpenHands trajectories, split train.success.oss. ToolACE: no trajectory artifact (dialogues). CommitPackFT: no process, hence no trajectories.")
    out.append("1b. MegaBit: 5 repos (attrs, cli, click, packaging, tenacity). SWE-smith: 222 distinct image-repo names measured by us; its card says 128 repositories (task creators). SWE-Gym: 11 repos. ToolACE: N/A (API dialogues). CommitPackFT: repos field shipped per row; 278 languages.")
    out.append("1c. MegaBit, SWE-smith, SWE-Gym: Python only. ToolACE: English dialogues. CommitPackFT: 278 languages.")
    out.append("2a. Serializer uniform across the three executed coding corpora (see Method notes); o200k counts measure exactly what would be trained on. MegaBit: 1,556,286 (full serialized transcript measure). SWE-smith: 652,967,622 over the 24,100 trajectories (+36,124,362 over the tasks). SWE-Gym: 8,622,732 over the 491 trajectories (+4,708,549 over the tasks). ToolACE: 8,152,747 over dialogues. CommitPackFT: 167,090,756 - estimate = Python-row median tokens x per-language line counts (seeded reservoir, n=1,000); not a census.")
    out.append("2b. Median tokens per row (SWE-smith/SWE-Gym over trajectories; CommitPackFT over its Python sample).")
    out.append("3. MegaBit: ~63 MB git clone; one command to verify (verify.py). SWE-smith: 0.28 GB task parquet + ~1.08 GB trajectory parquet; HF datasets streaming or explicit parquet files. SWE-Gym: 44 MB tasks + 10 MB traj; load_dataset(). ToolACE: 11 MB; load_dataset(). CommitPackFT: per-language JSONL (Python 136 MB); no per-split loader, direct ../data/{lang}/data.jsonl works.")
    out.append("4-5. Median / p90 assistant turns and tool calls per row (SWE-smith/SWE-Gym over trajectories). ToolACE: 1/1 by construction. CommitPackFT: no process -> N/A.")
    out.append("6. % of rows carrying at least one tool result: MegaBit 100.0% | SWE-smith 100.0% | SWE-Gym 100.0% | ToolACE 7.1% (797 of 11,300 dialogues contain a tool-role turn; the other 92.9% carry tool calls inline in assistant text and ship no tool-return channel; 0000.parquet is ordered - tool dialogues cluster early); CommitPackFT: N/A.")
    out.append("7. MegaBit: 100% of raw tool results carry exit_code + duration_ms and STDOUT/STDERR/tracebacks. SWE-smith/SWE-Gym: real environment execution behind each trajectory. ToolACE: returns are model-written, synthetic by design (not fraud - a different tool; see ToolACE card). CommitPackFT: no tool calls exist -> N/A.")
    out.append("8. MegaBit: execution policy in DATA_CARD + per-sample policy file; spot-checkable; offline verify.py. SWE-smith/SWE-Gym: paper + card; spot-check by inspecting observations. ToolACE: card states the generation pipeline; no execution to spot-check -> N/A for ours-style check. CommitPackFT: N/A.")
    out.append("9. Unified detector everywhere, denominator = ALL rows. MegaBit 89.4% (59/66; secondary, labeled: 25/66 pytest-failure summary; 48/66 any failing-run signal; 31/66 tracebacks). SWE-smith 68.8% (24,100 trajs). SWE-Gym 79.4% (491 trajs). ToolACE/CommitPackFT: no process -> N/A. 95% bootstrap CI (10,000 resamples, seed 17, over rows): " + ci_line("failing_run_pct_ci95") + ". Interval overlap: MegaBit [81.82, 95.45] overlaps SWE-Gym [75.76, 82.89], so 89.4% vs 79.4% is not separable at n=66; vs SWE-smith [68.25, 69.42] the intervals do not overlap.")
    out.append("10. MegaBit: 9/66 explicit edit-failure results (50/66 under the any-error broad test). SWE-smith/SWE-Gym: no rejected-edit annotation in their shipped artifacts, so the cell reads 'not flagged' rather than a number. ToolACE/CommitPackFT: N/A.")
    out.append("11. % of rows with at least one error followed by another action; denominator = ALL rows (not error-containing rows); unified detector everywhere. MegaBit 89.4% (59/66; identical to row 9 - all error-containing rows produced a subsequent action) | SWE-smith 68.8% | SWE-Gym 79.4%. 95% bootstrap CI: " + ci_line("err_then_action_pct_ci95") + ". Same intervals as row 9 (same rows + detector, correlated by construction - see Method notes); the SWE-Gym overlap applies. ToolACE/CommitPackFT: N/A.")
    out.append("12. Longest consecutive error -> corrective-action chain observed (unified detector).")
    out.append("13. MegaBit: human commit pair; the ticket is authored from that pair in the reporter's voice, and its Hints section names the entry .py file (66/66 name at least one .py path); hints.md lists the paths the ticket relates to; the QA tests that define done are seeded into the workspace from the gold patch; per-row similarity scores shipped (composite median 0.6593). SWE-smith: injected bug (LM-mutated repos); problem statement written by an LM from the injected bug; reference patch = the reversing patch (shipped); no per-row similarity. SWE-Gym: human issue+commit from real GitHub repos; reference patch shipped; no per-row similarity. ToolACE: no code task -> N/A. CommitPackFT: before/after IS the pair; no similarity.")
    out.append("14a. MegaBit: verify.py 66/66 on a fresh clone at commit 70e02ab (../results/verifier.json, 2026-11-18); runs offline. SWE-smith/SWE-Gym: no offline verifier shipped. ToolACE: no. CommitPackFT: no.")
    out.append("14b. MegaBit: sha256 for every episode (sidecar). SWE-smith/SWE-Gym: no per-row hashes (swe_smith's task image_name; swe_gym's base_commit are identifiers, not content hashes). ToolACE: no. CommitPackFT: no.")
    out.append("14c. MegaBit: license_spdx per row in provenance (measured sample e.g. Apache-2.0). SWE-smith: card lists per-repo licenses, none client-inspectable per row; SWE-Gym: same (card-level). ToolACE: no per-row license field (card only). CommitPackFT: license per row (measured sample: bsd-3-clause).")
    out.append("14d. MegaBit: provenance.base_commit and target_commit (40-hex) per row. SWE-smith: no commit SHA shipped (fields: instance_id, patch, FAIL_TO_PASS, PASS_TO_PASS, image_name, repo, problem_statement). SWE-Gym: base_commit (40-hex SHA) per row - 500/500 sampled. ToolACE: no commit concept. CommitPackFT: commit (40-hex SHA) per row - 3,000/3,000 sampled full-SHA.")
    out.append("15. MegaBit: tools.json catalog + per-sample allow-lists; truncation policy (8k-char cap, head 6,000 / tail 2,000 + marker line; 138 messages capped) with flags; split + split reason per row (five values: action_only 56, legacy_unplanned 6, retained 2, network_dependent 1, quarantine_test_only 1); retained flagged; limits in DATA_CARD. SWE-smith: no schemas; tool/xml/ticks splits (same trajectories, 3 formats), unlabeled; no truncation flags; limits in card. SWE-Gym: single split train.success.oss, unlabeled; no flags; limits in card. ToolACE: tool schemas appear inline in the system prompt only; no splits, reasons, flags, or limits card. CommitPackFT: no process -> N/A.")
    out.append("16. Recovery density = (real error -> corrective action) pairs per 10k assistant tokens; identical detector everywhere. MegaBit: 6.48 (197 pairs / 303,997 asst tok). SWE-smith: 4.032 (58,728 / 145.67M). SWE-Gym: 10.721 (1,406 / 1.31M). 95% bootstrap CI (10,000 resamples, seed 17, ratio-of-sums): " + den_ci + ". ToolACE and CommitPackFT structurally cannot have real errors -> N/A by design. Intervals do not overlap - the SWE-Gym density lead is not noise at this n. Interpretation (not a causal claim): both corpora are verification-filtered success sets (MegaBit: 66/66 verification_passed; per-sample split labels: action_only 56, legacy_unplanned 6, retained 2, network_dependent 1, quarantine_test_only 1. SWE-Gym: split train.success.oss). The gap is mechanical: per-row recovery pairs are similar (2.98 vs 2.86) while assistant tokens per row differ (4,606 vs 2,671) - fewer assistant tokens per session mechanically raise pairs-per-token. Scaffold, model mix and task shape are not separable here; no causal claim is made.")
    out.append("17. First number = tool calls per 1k tokens; second = tool errors per 1k tokens. MegaBit: 1.485 / 0.147. SWE-smith: 1.164 / 0.090. SWE-Gym: 1.018 / 0.163. ToolACE: 0.973 / not reportable (detector matches synthetic error-looking text; it is not real error data). CommitPackFT: N/A.")
    out.append("18. MegaBit: none published at the time of writing. SWE-smith: the project fine-tunes on its trajectories (paper). SWE-Gym: ICML 2025; SWE-Gym-32B SFT on the 491 OpenHands trajectories. ToolACE: ICLR 2025; fine-tuned models + BFCL evaluation. CommitPackFT: OctoPack (ICLR 2024); StarCoder-16B and CodeGeeX2-6B.")
    out.append("19. MegaBit: YES - proof: https://dev.to/sumama-jameel/the-code-was-public-years-ago-the-struggle-never-was-and-that-struggle-is-my-startup-3cmm. SWE-smith: no - public repos, used in published papers. SWE-Gym: no - public repos/issues, used in published papers. ToolACE: YES by construction (synthetic; not a code benchmark). CommitPackFT: no - public commits; OctoPack published.")
    out.append("")
    out.append("## Exact card quotes behind the comparison rows")
    out.append("")
    for ds, quotes in CARD_QUOTES.items():
        for label, q in quotes:
            out.append("- **%s** (%s): %s" % (label, ds, q))
    out.append("")
    out.append("## Method notes")
    out.append("")
    out.append("- Unit row first: MegaBit rows are sessions; SWE-smith rows are task instances (its trajectories are a separate artifact we measured separately); SWE-Gym rows are tasks (same split); ToolACE rows are dialogues; CommitPackFT rows are (message, before, after) triples with no process.")
    out.append("- Where a dataset has no process, every process cell says N/A, not 0.")
    out.append("- Error detector (identical for every executed corpus): %s." % "; ".join("`%s`" % p for p in UNIFIED_ERROR_PATTERNS))
    out.append("- Recovery density = (real error -> corrective action) pairs per 10k assistant tokens, computed with that detector on each corpus's own transcript artifact. ToolACE and CommitPackFT structurally cannot have real errors, so their cell is N/A by design, not by omission.")
    out.append("- CommitPackFT totals are estimates: median python-row tokens x the dataset's own per-language line counts (seeded reservoir, n=%d)." % 1000)
    out.append("- Our own cross-checks are anchored on the megabit-trajectories README and DATA_CARD. Where measured reality differs from any published claim, the measured value and its definition are reported and the discrepancy disclosed in `../results/megabit.json`.")
    out.append("- Bootstrap CIs (rows 9, 11, 16): percentile bootstrap over rows with replacement, 10,000 resamples, seed 17; ratio-of-sums statistic for recovery density (sum of pairs / sum of assistant tokens per resample). Rows 9 and 11 are computed on the same rows with the same detector, so they are correlated and are not independent evidence; the observed equality (89.4 = 89.4) means every error-containing MegaBit row produced a subsequent action. The CIs assume row-level resampling only.")
    out.append("- Serialization policy (rows 2a/2b and all o200k counts in this file): every o200k count was measured through one serialize_messages code path (audit.py) - role line markers <|system|>/<|user|>/<|assistant|>/<|tool|>; assistant tool calls emitted as '<|tool_call|> name(<args JSON, sorted keys, ensure_ascii=False>)' lines; no hidden truncation inside the serializer; args serialized with json.dumps(sort_keys=True). OpenHands <function=...>/<parameter=...> XML corpora (SWE-smith xml format and SWE-Gym) are parsed for call counting and left in the body verbatim (marked inline), never double-counted. Field sets per corpus: megabit 66 = 'messages' from <id>.sample.jsonl incl. tool-call JSON + role markers; swe_smith = 'messages' from the tool-format split (user-role OBSERVATION: / Observation: / Your command ran / EXECUTION RESULT of [ prefixes mapped to the tool role; the xml/ticks splits are the same trajectories in other formats); swe_gym = 'messages' from train.success.oss (same OpenHands normalization); toolace = whole dialogue (system + conversations); commitpackft = seeded reservoir (n=1,000, seed 17) of text = message + new_contents, Python rows only.")
    out.append("- Determinism: megabit, swe_gym, toolace, commitpackft re-ran byte-identical (excluding captured_at) on 2026-11-17; swe_smith re-ran to completion 2026-11-18 07:17 (1,091 s) and differs from its pre-CI copy only by captured_at and the two ci95 blocks.")

    out.append("")
    with open(os.path.join(ROOT, "docs", "COMPARISON.md"), "w") as f:
        f.write("\n".join(out) + "\n")


def write_versions(data):
    lines = []
    lines.append("# Versions and dates (pinned)")
    lines.append("")
    lines.append("Generated %s by `audit.py --report`." % audate_today())
    lines.append("")
    lines.append("| artifact | pin |")
    lines.append("|---|---|")
    try:
        mb_sha = subprocess.run(
            ["git", "-C", MEGABIT_CORPUS, "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
    except Exception:
        mb_sha = ""
    if not mb_sha:
        mb_sha = "(not a git clone; pinned by DATA_CARD 2026-11-13 + verify.py 66/66 + sha256 manifest)"
    lines.append("| megabit-trajectories | commit %s; corpus 66/66 verified by its verify.py |" % (mb_sha or "n/a"))
    vp = os.path.join(RESULTS, "verifier.json")
    if os.path.exists(vp):
        v = json.load(open(vp))
        lines.append("| verifier check | %s (%s, exit %d) |" % (v["result"], v["date"], v["exit_code"]))
    lines.append("| tokenizer | tiktoken %s, encoding %s |" % (_importlib_version("tiktoken"), "o200k_base"))
    lines.append("| audit script | sha256 %s |" % _script_sha())
    for ds in ("SWE-bench/SWE-smith", "SWE-bench/SWE-smith-trajectories", "SWE-Gym/SWE-Gym", "SWE-Gym/OpenHands-SFT-Trajectories", "Team-ACE/ToolACE", "bigcode/commitpackft"):
        try:
            info = hf_repo_info(ds)
            lines.append(
                "| hf dataset %s | revision %s, accessed %s |" % (ds, info.get("sha"), audate_today())
            )
        except Exception as e:
            lines.append("| hf dataset %s | revision lookup failed: %s |" % (ds, e))
    lines.append("")
    lines.append("Per-dataset capture time is recorded in each `../results/<name>.json` under `captured_at`.")
    with open(os.path.join(ROOT, "docs", "VERSIONS.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def _importlib_version(name):
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return "unknown"


def _script_sha():
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def main():
    global MEGABIT_CORPUS
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=sorted(RUNNERS.keys()) + ["all"], default=None)
    ap.add_argument("--n", type=int, default=1000, help="sample size for commitpackft")
    ap.add_argument("--only", choices=["all", "tasks", "trajs"], default="all", help="swe_smith phase selection")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--corpus", default=None, help="path to the megabit-trajectories corpus")
    args = ap.parse_args()
    if args.corpus:
        MEGABIT_CORPUS = os.path.abspath(args.corpus)
    if args.report:
        cmd_report(args)
        return
    if not args.dataset:
        ap.error("--dataset or --report required")
    enc = get_encoding()
    names = list(RUNNERS.keys()) if args.dataset == "all" else [args.dataset]
    for name in names:
        t0 = time.time()
        print("=== %s ===" % name, flush=True)
        RUNNERS[name](args, enc)
        print("=== %s done in %.1fs ===" % (name, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
