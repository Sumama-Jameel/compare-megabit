# compare-megabit

Check MegaBit-trajectories against five public coding datasets. One tokenizer, one error detector, and a saved result for every number.

This repo takes six different dataset cards and turns them into one fair comparison of what actually ships. It checks what a row means, tokens, tool use, real execution, failure and retry behavior, provenance, and offline verification. Every number ties back to a script and a saved result.

## Why this exists

Coding datasets count different things. One counts tasks. One counts dialogues. One counts edit pairs. Reading them side by side is hard.

Here every dataset gets measured the same way:

- one tokenizer: tiktoken o200k_base
- one error detector across all coding trajectories
- raw counts plus per row and per 1k token views
- saved JSON for every measurement
- a script that rebuilds the report

## The comparison

![MegaBit compared with five other coding datasets](figures/megabit-vs-field-5.png)

Read this as an audit of what ships. It shows what each dataset holds and what you can check yourself. It does not rank models.

A smaller three dataset view is in `figures/megabit-vs-field-3.png`.

## What the table shows

- MegaBit has 66 sessions across 5 repos, with 1,556,286 serialized tokens and a median of 29 tool calls per row.
- 89.4 percent of MegaBit rows have an error followed by another action. The same detector gives 68.8 percent on SWE-smith and 79.4 percent on SWE-Gym.
- Recovery density per 10k assistant tokens: SWE-Gym 10.72, MegaBit 6.48, SWE-smith 4.03.
- MegaBit is the only artifact here with an offline verifier passing 66/66, per row hashes, a per row license field, and per row commit SHAs.
- ToolACE tool returns are model written by design. CommitPackFT has no process, so it reports N/A for tool and recovery checks.

## Read the method

- `docs/COMPARISON.md` explains every row and quotes the cards behind the checks.
- `docs/RECOVERY.md` defines the error and recovery detector and shows confidence intervals.
- `docs/VERSIONS.md` pins the scripts, tokenizer, corpus revisions, and data sources.

## Just want the numbers?

Skip the rebuild. Every measurement is already saved as JSON in `results/`. Open a file, read the number, check it against the table.

## How to run

Copy and paste this. It installs the packages and rebuilds both table images.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 scripts/render_tables.py
```

Done. Open `figures/megabit-vs-field-5.png` and `figures/megabit-vs-field-3.png`.

You need Python 3.10 or newer and Chrome or Chromium. If the browser is not on PATH, set `CHROME_PATH` to the browser binary.

## Rebuild the numbers (optional)

Get the data and run the checks:

```bash
git clone https://github.com/Sumama-Jameel/megabit-trajectories.git ../megabit-trajectories
python3 scripts/fetch_data.py
python3 scripts/fetch_parallel.py
python3 scripts/fetch_commitpackft.py
python3 scripts/audit.py --dataset all
python3 scripts/audit.py --report
```

The fetch scripts create `data/`, which is not committed. You can point the MegaBit audit at another path:

```bash
python3 scripts/audit.py --dataset megabit --corpus /path/to/megabit-trajectories
```

## Try to break it

The ruler is code, and code can be wrong. Three places to probe first:

- **Recovery density:** does "per 10k tokens" normalize fairly across datasets?
- **Retry detection:** does the ruler count a retry that left the test red?
- **Unit mapping:** is N/A the right call for datasets with no process?

Found a crack? Open an issue with the session ID, what you ran, and what the ruler got wrong. I will publish the break with your name on it, fix it in the open, and rerun the table.

## Use the data

**Train and report.** Download the [66 episodes](https://huggingface.co/datasets/Sumama-Jameel/megabit-trajectories), train your model, and report the numbers. Good or bad, I want to see them. Email sumamajamil2005@gmail.com or open an issue with your results.

**Request a pilot.** Want this on your own repos and tests? Email sumamajamil2005@gmail.com with the subject "MegaBit pilot" and tell me your stack and target capabilities. I will send a scope and a date for a private corpus.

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

- Contamination proof: [The code was public years ago, the struggle never was](https://dev.to/sumama-jameel/the-code-was-public-years-ago-the-struggle-never-was-and-that-struggle-is-my-startup-3cmm)
- Launch post: [I compared my dataset to 4 other datasets and I lost on my own metric](https://dev.to/sumama-jameel/i-compared-my-dataset-to-4-other-datasets-and-i-lost-on-my-own-metric--2n8j)
- Tutorial: [How to compare six datasets that are totally different without going wrong](https://dev.to/sumama-jameel/how-to-compare-6-datasets-that-are-totally-different-without-going-wrong-52ng)
