# compare-megabit

Audit MegaBit-trajectories against five public coding data sets with one tokenizer, one error detector, and saved results.

This repo turns six different dataset cards into one comparison of what is actually shipped. It checks row meaning, tokens, tool use, real execution, failure and retry behavior, provenance, and offline verification. Every number is tied to a script and a saved result.

## Why this exists

Coding data sets are often described in different units. One counts tasks. One counts dialogues. One counts edit pairs. That makes side by side reading hard.

Here each artifact is measured the same way:

- one tokenizer: tiktoken o200k_base
- one error detector across all coding trajectories
- raw counts plus per row and per 1k token views
- saved JSON for every measurement
- a script that regenerates the report

## The comparison

![MegaBit compared with five other coding data sets](figures/megabit-vs-field-5.png)

Read this as an audit of shipped artifacts. It shows what each data set contains and what a user can check. It does not rank models.

A smaller three data set view is in `figures/megabit-vs-field-3.png`.

## What the table shows

- MegaBit has 66 sessions across 5 repos, with 1,556,286 serialized tokens and a median of 29 tool calls per row.
- 89.4 percent of MegaBit rows have an error followed by another action. The same detector gives 68.8 percent on SWE-smith and 79.4 percent on SWE-Gym.
- Recovery density is 10.72 for SWE-Gym, 6.48 for MegaBit, and 4.03 for SWE-smith per 10k assistant tokens.
- MegaBit is the only artifact here with an offline verifier passing 66/66, per row hashes, a per row license field, and per row commit SHAs.
- ToolACE tool returns are model written by design. CommitPackFT has no process, so it reports N/A for tool and recovery checks.

## Read the method

- `docs/COMPARISON.md` explains every row and quotes the cards behind the checks.
- `docs/RECOVERY.md` defines the error and recovery detector and shows confidence intervals.
- `docs/VERSIONS.md` pins the scripts, tokenizer, corpus revisions, and data sources.

## Reproduce

Python 3.10 or newer is needed. Chrome or Chromium is needed to render the tables. Set `CHROME_PATH` if the browser is not on PATH.

Install the packages:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Build the two table images:

```bash
python3 scripts/render_tables.py
```

Get the data and rebuild the report:

```bash
git clone https://github.com/Sumama-Jameel/megabit-trajectories.git ../megabit-trajectories
python3 scripts/fetch_data.py
python3 scripts/fetch_parallel.py
python3 scripts/fetch_commitpackft.py
python3 scripts/audit.py --dataset all
python3 scripts/audit.py --report
```

The fetch scripts create `data/`, which is not committed. You can point the MegaBit audit at another path with `python3 scripts/audit.py --dataset megabit --corpus /path/to/megabit-trajectories`.

## Repo map

- `scripts/audit.py` measures each corpus and writes `docs/COMPARISON.md` and `docs/VERSIONS.md`.
- `scripts/render_tables.py` builds the PNGs from the measured numbers.
- `results/` holds the saved JSON output and source manifests.
- `docs/` holds the written method, recovery notes, and pins.
- `figures/` holds the two table images.
- `fonts/` holds the Inter files used by the renderer.

## License

MIT for code and docs. See `LICENSE`. Font files use the SIL Open Font License 1.1. See `fonts/OFL.txt`.

## Proof, launch post, and tutorial

Contamination proof: [The code was public years ago, the struggle never was](https://dev.to/sumama-jameel/the-code-was-public-years-ago-the-struggle-never-was-and-that-struggle-is-my-startup-3cmm)

Launch post: [I compared my dataset to 4 other datasets and I lost on my own metric](https://dev.to/sumama-jameel/i-compared-my-dataset-to-4-other-datasets-and-i-lost-on-my-own-metric--2n8j). The first writeup of these results, with the losses printed alongside the wins.

Tutorial: [How to compare six datasets that are totally different without going wrong](https://dev.to/sumama-jameel/how-to-compare-6-datasets-that-are-totally-different-without-going-wrong-52ng)
