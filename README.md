# compare-megabit

Comparison MegaBit-trajectories with five others from frontier labs

This folder shows how MegaBit was checked against five other coding data sets. It has the main table picture, the long write up, and the code used to make them.

Proof for the contamination free claim: https://dev.to/sumama-jameel/the-code-was-public-years-ago-the-struggle-never-was-and-that-struggle-is-my-startup-3cmm

## The picture

![MegaBit compared with five other coding data sets](figures/megabit-vs-field-5.png)

The picture above shows MegaBit, SWE-smith, SWE-Gym, ToolACE, and CommitPackFT.

There is also a smaller picture with three data sets in `figures/megabit-vs-field-3.png`. It is not shown here.

## Why use this

- To see what MegaBit has.
- To compare MegaBit with other coding data sets.
- To check the numbers for yourself.
- To reuse the table style for your own work.

## Tutorial

To learn how to compare six very different data sets, read this guide:
https://dev.to/sumama-jameel/how-to-compare-6-datasets-that-are-totally-different-without-going-wrong-52ng

It shows how to use this method on your own data and compare it with other data sets.

## What is in this folder

- `README.md` is this page.
- `LICENSE` gives the rules for using this work.
- `requirements.txt` lists the Python packages you need.
- `.gitignore` tells Git which files to skip.
- `docs/` has the long write ups.
- `figures/` has the table pictures.
- `scripts/` has the code that runs the checks and makes the pictures.
- `results/` has the saved numbers.
- `fonts/` has the font files used by the picture maker.

The long write ups are in three files. `docs/COMPARISON.md` explains every row. `docs/RECOVERY.md` explains one special number. `docs/VERSIONS.md` lists the exact versions used.
The first and third are written by `scripts/audit.py`. `docs/RECOVERY.md` is written by hand.

## Set up

You need Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

You also need `curl`, `git`, and Chrome or Chromium. Set `CHROME_PATH` if your browser is not on PATH.

## Make the picture again

```bash
python3 scripts/render_tables.py
```

This writes both PNG files in `figures/`. It also prints the tables in the terminal so you can read the numbers.

## Check the numbers again

The MegaBit data is in a public repo. Clone it next to this folder:

```bash
git clone https://github.com/Sumama-Jameel/megabit-trajectories.git ../megabit-trajectories
```

You can also use another path:

```bash
python3 scripts/audit.py --dataset megabit --corpus /path/to/megabit-trajectories
```

Get the other data sets:

```bash
python3 scripts/fetch_data.py
python3 scripts/fetch_parallel.py
python3 scripts/fetch_commitpackft.py
```

Then run the checks:

```bash
python3 scripts/audit.py --dataset all
python3 scripts/audit.py --report
```

The large `data/` folder is not in this repo. The fetch scripts make it.

## Things to know

- A row means one unit. For MegaBit it is one session. For SWE-smith and SWE-Gym it is one task. For ToolACE it is one dialogue. For CommitPackFT it is one edit pair.
- `N/A` means the data set cannot have that check. It is not zero.
- A dash means the data set could have the check but does not ship it.
- More detail is in `docs/COMPARISON.md` and `docs/RECOVERY.md`.

## Credits

The other data sets keep their own credits and licenses. See `docs/VERSIONS.md` for exact versions. See `results/_manifests.json` for source links and file sizes.

## License

MIT for code and docs. See `LICENSE`.

The font files are under the SIL Open Font License 1.1. See `fonts/OFL.txt`.
