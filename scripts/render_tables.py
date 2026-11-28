#!/usr/bin/env python3
"""Render the MegaBit comparison tables as PNGs with a real browser."""

import base64
import html
import os
import shutil
import struct
import sys
import tempfile
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FONT_DIR = os.path.join(ROOT, "fonts")

COLUMNS = [
    ("megabit", "MegaBit"),
    ("swesmith", "SWE-smith"),
    ("swegym", "SWE-Gym"),
    ("toolace", "ToolACE"),
    ("commitpackft", "CommitPackFT"),
]
KEYS = [k for k, _ in COLUMNS]

ROWS = [
    ("Unit", "One row =", ("session", "task", "task", "dialogue", "edit pair")),
    ("Scale", "Rows / episodes", ("66", "59,136", "2,438", "11,300", "702,062")),
    ("Scale", "Tokens (o200k)", ("1.56M", "653M", "8.62M", "8.15M", "167M")),
    ("Scale", "Repos", ("5", "222", "11", "N/A", "N/A")),
    ("Scale", "Trajectory rows", ("N/A", "24,100", "491", "N/A", "N/A")),
    ("Shape", "Assistant turns / row", ("27", "26", "16", "1", "N/A")),
    ("Shape", "Tool calls / row", ("29", "26", "15", "1", "N/A")),
    ("Shape", "Longest error→retry chain", ("4", "64", "9", "N/A", "N/A")),
    ("Verify", "Audit checks (of 4)", ("4/4", "0/4", "1/4", "0/4", "2/4")),
    ("Verify", "Commit SHA per row", ("✓", "—", "✓", "—", "✓")),
    ("Verify", "License per row", ("✓", "—", "—", "—", "✓")),
    ("Verify", "Offline verifier", ("✓ 66/66", "—", "—", "—", "—")),
    ("Verify", "Hash per row", ("✓", "—", "—", "—", "—")),
    ("Packaging", "Schemas, flags, splits", ("✓", "—", "—", "partial", "N/A")),
    ("Process", "Calls / errors per 1k tok", ("1.485 / 0.147", "1.164 / 0.090", "1.018 / 0.163", "0.973 / —", "N/A")),
    ("Process", "Real tool output", ("✓", "✓", "✓", "—", "N/A")),
    ("Process", "Error + retry rows (%)", ("89.4%", "68.8%", "79.4%", "N/A", "N/A")),
    ("Process", "Recovery pairs / 10k tok", ("6.48", "4.03", "10.72", "N/A", "N/A")),
    ("Process", "Rejected edits flagged", ("✓ 9/66", "—", "—", "N/A", "N/A")),
    ("Evidence", "Task origin", ("human ticket", "injected bug", "human issue", "synthetic", "human commit")),
    ("Evidence", "Published training use", ("—", "✓", "✓", "✓", "✓")),
    ("Evidence", "Contamination-free", ("✓", "—", "—", "✓", "—")),
]

WINNERS = {
    ("Audit checks (of 4)", "megabit"),
    ("Longest error→retry chain", "swesmith"),
    ("Recovery pairs / 10k tok", "swegym"),
}

BOLD_ROWS = {
    "Rows / episodes",
    "Assistant turns / row",
    "Tool calls / row",
    "Audit checks (of 4)",
    "Real tool output",
    "Error + retry rows (%)",
    "Calls / errors per 1k tok",
}

IMAGE_2_DROP_ROWS = {"Real tool output"}

TITLE = "MegaBit vs the field"

LATIN_RANGE = (
    "U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,"
    "U+0304,U+0308,U+0329,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,"
    "U+2212,U+2215,U+FEFF,U+FFFD"
)
SYMBOL_RANGE = "U+2192,U+2713"

FONT_FILES = [
    ("inter-latin-400-normal.woff2", "https://cdn.jsdelivr.net/fontsource/fonts/inter@latest/latin-400-normal.woff2", 400, LATIN_RANGE),
    ("inter-latin-600-normal.woff2", "https://cdn.jsdelivr.net/fontsource/fonts/inter@latest/latin-600-normal.woff2", 600, LATIN_RANGE),
    ("inter-latin-700-normal.woff2", "https://cdn.jsdelivr.net/fontsource/fonts/inter@latest/latin-700-normal.woff2", 700, LATIN_RANGE),
    ("inter-full-400-normal.woff2", "https://raw.githubusercontent.com/rsms/inter/master/docs/font-files/Inter-Regular.woff2", 400, SYMBOL_RANGE),
    ("inter-full-600-normal.woff2", "https://raw.githubusercontent.com/rsms/inter/master/docs/font-files/Inter-SemiBold.woff2", 600, SYMBOL_RANGE),
    ("inter-full-700-normal.woff2", "https://raw.githubusercontent.com/rsms/inter/master/docs/font-files/Inter-Bold.woff2", 700, SYMBOL_RANGE),
]


def ensure_fonts():
    os.makedirs(FONT_DIR, exist_ok=True)
    for name, url, _, _ in FONT_FILES:
        path = os.path.join(FONT_DIR, name)
        if os.path.exists(path) and os.path.getsize(path) > 1000:
            with open(path, "rb") as fh:
                if fh.read(4) == b"wOF2":
                    continue
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        if data[:4] != b"wOF2":
            raise RuntimeError("Not a WOFF2 file: %s" % url)
        with open(path, "wb") as fh:
            fh.write(data)
    return {name: os.path.join(FONT_DIR, name) for name, _, _, _ in FONT_FILES}


def build_fonts_css(font_paths, mode):
    chunks = []
    for name, _, weight, urange in FONT_FILES:
        if mode == "file":
            src = "url('fonts/%s') format('woff2')" % name
        else:
            with open(font_paths[name], "rb") as fh:
                payload = base64.b64encode(fh.read()).decode("ascii")
            src = "url(data:font/woff2;base64,%s) format('woff2')" % payload
        chunks.append(
            "@font-face{font-family:'Inter';font-style:normal;font-weight:%d;"
            "font-display:block;src:%s;unicode-range:%s;}"
            % (weight, src, urange)
        )
    return "".join(chunks)


CSS = """
*{box-sizing:border-box;}
html,body{margin:0;padding:0;background:#FFFFFF;}
body{font-family:'Inter',sans-serif;color:#202124;-webkit-font-smoothing:antialiased;}
#shot{display:inline-block;background:#FFFFFF;padding:24px;border:0;border-radius:0;box-shadow:none;}
.title{font-size:20px;font-weight:700;line-height:1.2;color:#202124;}
.tablewrap{position:relative;width:fit-content;margin-top:16px;}
table{border-collapse:separate;border-spacing:0;table-layout:fixed;width:fit-content;border:0;}
col.rail{width:84px;}
col.label{width:230px;}
thead th{
  height:34px;padding:0 8px;border:0;border-bottom:1px solid #E8EAED;
  font-size:13px;font-weight:600;color:#202124;text-align:center;
  vertical-align:middle;white-space:nowrap;
}
tbody td{
  height:34px;padding:0 8px;border:0;border-bottom:1px solid #E8EAED;
  font-size:13px;font-weight:400;color:#202124;text-align:center;
  vertical-align:middle;white-space:nowrap;
}
tbody td.label{text-align:left;padding-left:12px;}
tbody td.rail{
  padding:0;border:0;color:#80868B;font-size:10.5px;font-weight:400;
  letter-spacing:0.6px;text-transform:uppercase;text-align:left;
  vertical-align:middle;line-height:1.35;white-space:normal;
}
th.ours,td.ours{background:#D2E3FC;}
th.ours{color:#1A73E8;}
td.win{background:#E8EAED;border-radius:0;}
td.bold{font-weight:600;}
.ck{font-weight:600;color:#202124;}
.dash{color:#C4C7CC;}
.na{font-style:italic;color:#9AA0A6;}
.blueout{
  position:absolute;top:0;left:314px;height:100%;
  border:2px solid #1A73E8;box-sizing:border-box;
  pointer-events:none;z-index:2;
}
"""


def render_value(text):
    if text == "—":
        return '<span class="dash">—</span>'
    if text in ("N/A", "partial"):
        return '<span class="na">%s</span>' % html.escape(text)
    if text.startswith("✓"):
        return '<span class="ck">✓</span>' + html.escape(text[1:])
    escaped = html.escape(text)
    return escaped.replace("—", '<span class="dash">—</span>')


def variant_rows(keys):
    out = []
    for group, label, values in ROWS:
        if keys != KEYS and label in IMAGE_2_DROP_ROWS:
            continue
        out.append((group, label, dict(zip(KEYS, values))))
    return out


def build_groups(rows):
    groups = []
    for group, label, values in rows:
        if groups and groups[-1]["name"] == group:
            groups[-1]["rows"].append((label, values))
        else:
            groups.append({"name": group, "rows": [(label, values)]})
    return groups


def build_card(keys, fonts_css, col_width):
    rows = variant_rows(keys)
    groups = build_groups(rows)
    cols = [(k, label) for k, label in COLUMNS if k in keys]

    parts = [
        '<!DOCTYPE html><html><head><meta charset="utf-8">',
        "<style>%s%s</style></head><body>" % (fonts_css, CSS),
        '<div id="shot">',
        '<div class="title">%s</div>' % TITLE,
        '<div class="tablewrap">',
        '<table>',
        '<colgroup><col class="rail"><col class="label">',
    ]
    parts.extend('<col style="width:%dpx">' % col_width for _ in cols)
    parts.append("</colgroup><thead><tr><th></th><th></th>")
    for key, label in cols:
        cls = "ours" if key == "megabit" else ""
        parts.append(
            '<th class="%s" data-key="%s">%s</th>' % (cls, key, html.escape(label))
        )
    parts.append("</tr></thead><tbody>")

    for group in groups:
        for idx, (label, values) in enumerate(group["rows"]):
            parts.append('<tr data-label="%s">' % html.escape(label))
            if idx == 0:
                parts.append(
                    '<td class="rail" rowspan="%d">%s</td>'
                    % (len(group["rows"]), html.escape(group["name"]))
                )
            parts.append('<td class="label">%s</td>' % html.escape(label))
            for key, _ in cols:
                classes = []
                if key == "megabit":
                    classes.append("ours")
                if (label, key) in WINNERS:
                    classes.append("win")
                if key == "megabit" and label in BOLD_ROWS:
                    classes.append("bold")
                parts.append(
                    '<td class="%s" data-key="%s">%s</td>'
                    % (" ".join(classes), key, render_value(values[key]))
                )
            parts.append("</tr>")
    parts.append("</tbody></table>")
    parts.append(
        '<div class="blueout" style="width:%dpx"></div>' % col_width
    )
    parts.append("</div>")
    parts.append("</div></body></html>")
    return "".join(parts)


def print_table(keys, title):
    cols = [(k, label) for k, label in COLUMNS if k in keys]
    rows = variant_rows(keys)
    w_group, w_label, w_data = 10, 27, 14
    print("\n" + "=" * 110)
    print(title)
    print("=" * 110)
    header = "RAIL".ljust(w_group) + " | " + "ROW LABEL".ljust(w_label)
    for _, label in cols:
        header += " | " + label.rjust(w_data)
    print(header)
    print("-" * len(header))
    for group, label, values in rows:
        line = group.ljust(w_group) + " | " + label.ljust(w_label)
        for key, _ in cols:
            line += " | " + values[key].rjust(w_data)
        print(line)
    print("-" * len(header))
    print("Rows: %d" % len(rows))


def png_size(path):
    with open(path, "rb") as fh:
        head = fh.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError("%s is not a PNG" % path)
    return struct.unpack(">II", head[16:24])


def find_chrome():
    configured = os.environ.get("CHROME_PATH")
    candidates = [
        configured,
        shutil.which("google-chrome"),
        shutil.which("google-chrome-stable"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


def expected_data(keys):
    out = {}
    for _, label, values in variant_rows(keys):
        out[label] = {k: values[k] for k in keys}
    return out


def render_variant(keys, viewport_width, col_width, out_path):
    font_paths = ensure_fonts()
    rows = variant_rows(keys)
    expected = expected_data(keys)
    table_w = 84 + 230 + col_width * len(keys)
    shot_w = table_w + 48

    checks = None
    used_mode = None
    for mode in ("file", "b64"):
        fonts_css = build_fonts_css(font_paths, mode)
        page_html = build_card(keys, fonts_css, col_width)
        fd, html_path = tempfile.mkstemp(dir=ROOT, prefix="_render_", suffix=".html")
        os.close(fd)
        with open(html_path, "w", encoding="utf-8") as fh:
            fh.write(page_html)
        try:
            with sync_playwright() as p:
                launch_kwargs = {
                    "headless": True,
                    "args": [
                        "--allow-file-access-from-files",
                        "--force-color-profile=srgb",
                    ],
                }
                chrome = find_chrome()
                if chrome:
                    launch_kwargs["executable_path"] = chrome
                browser = p.chromium.launch(**launch_kwargs)
                page = browser.new_page(
                    viewport={"width": viewport_width, "height": 1200},
                    device_scale_factor=2,
                )
                page.goto(Path(html_path).as_uri(), wait_until="load")
                page.evaluate(
                    """async () => {
                        await Promise.all([
                            document.fonts.load('400 13px Inter'),
                            document.fonts.load('600 13px Inter'),
                            document.fonts.load('700 13px Inter'),
                            document.fonts.load("600 13px Inter", '✓'),
                            document.fonts.load("400 13px Inter", '→')
                        ]);
                        await document.fonts.ready;
                    }"""
                )
                page.wait_for_timeout(100)

                checks = page.evaluate(
                    """() => {
                        const shot = document.querySelector('#shot');
                        const table = document.querySelector('table');
                        const overlay = document.querySelector('.blueout');
                        const thead = document.querySelector('thead');
                        const tbody = document.querySelector('tbody');
                        const cells = [...document.querySelectorAll('td, th')];
                        const data = {};
                        document.querySelectorAll('tbody tr').forEach(tr => {
                            const label = tr.dataset.label;
                            data[label] = {};
                            tr.querySelectorAll('td[data-key]').forEach(td => {
                                data[label][td.dataset.key] = td.innerText;
                            });
                        });
                        const wins = [...document.querySelectorAll('td.win')].map(td => {
                            const cs = getComputedStyle(td);
                            const tr = td.closest('tr');
                            return {
                                label: tr.dataset.label,
                                key: td.dataset.key,
                                bg: cs.backgroundColor,
                                radius: cs.borderRadius,
                                text: td.innerText
                            };
                        });
                        const megaWeights = [...document.querySelectorAll('td[data-key="megabit"]')].map(td => ({
                            label: td.closest('tr').dataset.label,
                            weight: getComputedStyle(td).fontWeight,
                            text: td.innerText
                        }));
                        const tRect = table.getBoundingClientRect();
                        const oRect = overlay.getBoundingClientRect();
                        const shotRect = shot.getBoundingClientRect();
                        const sCs = getComputedStyle(shot);
                        const overflow = cells
                            .filter(el => el.scrollWidth > el.clientWidth + 1)
                            .map(el => el.innerText.trim());
                        const rowHeights = [...tbody.querySelectorAll('tr')]
                            .map(tr => Math.round(tr.getBoundingClientRect().height * 100) / 100);
                        const fontFaces = [...document.fonts]
                            .filter(f => f.family.replace(/['"]/g, '') === 'Inter')
                            .map(f => ({weight: f.weight, status: f.status,
                                        range: f.unicodeRange || ''}));
                        return {
                            title: document.querySelector('.title').innerText,
                            hasSubtitle: !!document.querySelector('.subtitle'),
                            hasFooter: !!document.querySelector('.footer'),
                            headers: [...document.querySelectorAll('thead th[data-key]')]
                                .map(th => th.innerText),
                            rows: tbody.querySelectorAll('tr').length,
                            text: shot.innerText,
                            data: data,
                            wins: wins,
                            megaWeights: megaWeights,
                            rowHeights: rowHeights,
                            headerHeight: Math.round(thead.getBoundingClientRect().height * 100) / 100,
                            fonts: {
                                baseDefault: document.fonts.check('13px Inter'),
                                base400: document.fonts.check('400 13px Inter'),
                                base600: document.fonts.check('600 13px Inter'),
                                base700: document.fonts.check('700 13px Inter'),
                                glyphCheck: document.fonts.check("600 13px Inter", '✓'),
                                glyphArrow: document.fonts.check("400 13px Inter", '→'),
                                status: document.fonts.status,
                                faces: fontFaces
                            },
                            fontFamily: getComputedStyle(document.body).fontFamily,
                            tableWidth: Math.round(tRect.width * 100) / 100,
                            tableHeight: Math.round(tRect.height * 100) / 100,
                            overlay: {
                                top: Math.round((oRect.top - tRect.top) * 100) / 100,
                                bottom: Math.round((oRect.bottom - tRect.bottom) * 100) / 100,
                                left: Math.round((oRect.left - tRect.left) * 100) / 100,
                                width: Math.round(oRect.width * 100) / 100,
                                borderWidth: getComputedStyle(overlay).borderLeftWidth,
                                borderColor: getComputedStyle(overlay).borderLeftColor
                            },
                            noVerticalBorders: cells.every(el => {
                                const cs = getComputedStyle(el);
                                return cs.borderLeftWidth === '0px' && cs.borderRightWidth === '0px';
                            }),
                            rowLine: (() => {
                                const cs = getComputedStyle(document.querySelector('tbody td.label'));
                                return cs.borderBottomWidth + ' ' + cs.borderBottomColor;
                            })(),
                            shot: {
                                width: Math.round(shotRect.width * 100) / 100,
                                height: Math.round(shotRect.height * 100) / 100,
                                border: sCs.borderTopWidth + ' ' + sCs.borderRightWidth + ' ' +
                                        sCs.borderBottomWidth + ' ' + sCs.borderLeftWidth,
                                radius: sCs.borderRadius,
                                shadow: sCs.boxShadow,
                                bg: sCs.backgroundColor,
                                overflowX: shot.scrollWidth > shot.clientWidth + 1,
                                overflowY: shot.scrollHeight > shot.clientHeight + 1
                            },
                            cellOverflow: overflow
                        };
                    }"""
                )

                fonts_ok = all(
                    checks["fonts"][k]
                    for k in ("baseDefault", "base400", "base600", "base700", "glyphCheck", "glyphArrow")
                )
                checks["fontsOk"] = fonts_ok
                used_mode = mode

                if fonts_ok:
                    page.locator("#shot").screenshot(path=out_path)
                browser.close()
        finally:
            os.unlink(html_path)

        if fonts_ok:
            break

    if not fonts_ok:
        raise RuntimeError("Inter failed to load for both file and embedded modes")

    checks["mode"] = used_mode
    checks["expected"] = expected
    checks["expectedRows"] = len(rows)
    checks["tableWanted"] = table_w
    checks["shotWanted"] = shot_w
    checks["colWidth"] = col_width
    return checks


def validate(checks, filename, path):
    errors = []
    if checks["title"] != TITLE:
        errors.append("title mismatch: %r" % checks["title"])
    if checks["rows"] != checks["expectedRows"]:
        errors.append("row count %d != %d" % (checks["rows"], checks["expectedRows"]))
    if checks["hasSubtitle"]:
        errors.append("subtitle still present")
    if checks["hasFooter"]:
        errors.append("footer still present")
    if "N/A = not applicable" in checks["text"]:
        errors.append("footer text still present")
    if checks["headers"] != [label for key, label in COLUMNS if key in checks["expected"][next(iter(checks["expected"]))]]:
        errors.append("header mismatch: %r" % (checks["headers"],))
    for banned in ("(ours)", "†", "*"):
        if banned in checks["text"]:
            errors.append("banned text present: %r" % banned)
    if not checks["fontsOk"]:
        errors.append("Inter not fully loaded")
    if checks["rowLine"] != "1px rgb(232, 234, 237)":
        errors.append("row line wrong: %s" % checks["rowLine"])
    expected_bold = {label for label in checks["expected"] if label in BOLD_ROWS}
    got_bold = {m["label"] for m in checks["megaWeights"] if m["weight"] == "600"}
    if got_bold != expected_bold:
        errors.append("bold rows %r != %r" % (got_bold, expected_bold))
    for item in checks["megaWeights"]:
        wanted = "600" if item["label"] in expected_bold else "400"
        if item["weight"] != wanted:
            errors.append("weight %s on %r, wanted %s" % (item["weight"], item["label"], wanted))
    if checks["data"] != checks["expected"]:
        for label, values in checks["expected"].items():
            if checks["data"].get(label) != values:
                errors.append("data mismatch %r: %r != %r" % (label, checks["data"].get(label), values))
    if checks["tableWidth"] != checks["tableWanted"]:
        errors.append("table width %.2f != %d" % (checks["tableWidth"], checks["tableWanted"]))
    if checks["shot"]["width"] != checks["shotWanted"]:
        errors.append("shot width %.2f != %d" % (checks["shot"]["width"], checks["shotWanted"]))
    if any(abs(h - 34) > 0.01 for h in checks["rowHeights"]):
        errors.append("row heights not 34: %r" % sorted(set(checks["rowHeights"])))
    if abs(checks["headerHeight"] - 34) > 0.01:
        errors.append("header height %.2f != 34" % checks["headerHeight"])
    if not checks["noVerticalBorders"]:
        errors.append("vertical cell borders present")
    if checks["shot"]["border"] != "0px 0px 0px 0px":
        errors.append("shot has border: %s" % checks["shot"]["border"])
    if checks["shot"]["radius"] != "0px":
        errors.append("shot has radius: %s" % checks["shot"]["radius"])
    if checks["shot"]["shadow"] != "none":
        errors.append("shot has shadow: %s" % checks["shot"]["shadow"])
    if checks["shot"]["overflowX"] or checks["shot"]["overflowY"]:
        errors.append("shot overflow")
    if checks["cellOverflow"]:
        errors.append("cell overflow: %r" % checks["cellOverflow"])
    if abs(checks["overlay"]["top"]) > 0.5 or abs(checks["overlay"]["bottom"]) > 0.5:
        errors.append("blue outline does not span table: top %s bottom %s" % (checks["overlay"]["top"], checks["overlay"]["bottom"]))
    if abs(checks["overlay"]["left"] - 314) > 0.5:
        errors.append("blue outline left %.2f != 314" % checks["overlay"]["left"])
    if abs(checks["overlay"]["width"] - checks["colWidth"]) > 0.5:
        errors.append("blue outline width %.2f != %d" % (checks["overlay"]["width"], checks["colWidth"]))
    if checks["overlay"]["borderWidth"] != "2px":
        errors.append("blue outline width %s" % checks["overlay"]["borderWidth"])
    if checks["overlay"]["borderColor"] != "rgb(26, 115, 232)":
        errors.append("blue outline color %s" % checks["overlay"]["borderColor"])
    expected_wins = {
        (label, key)
        for label in checks["expected"]
        for key in checks["expected"][label]
        if (label, key) in WINNERS
    }
    got_wins = {(w["label"], w["key"]) for w in checks["wins"]}
    if got_wins != expected_wins:
        errors.append("winners %r != %r" % (got_wins, expected_wins))
    for win in checks["wins"]:
        if win["bg"] != "rgb(232, 234, 237)":
            errors.append("winner bg %s on %r" % (win["bg"], win["label"]))
        if win["radius"] != "0px":
            errors.append("winner radius %s on %r" % (win["radius"], win["label"]))
    if checks["fonts"]["status"] != "loaded":
        errors.append("font status %s" % checks["fonts"]["status"])

    print("\n" + "=" * 110)
    print("VALIDATION — %s" % filename)
    print("=" * 110)
    print("  render mode: %s" % checks["mode"])
    print("  title: %r" % checks["title"])
    print("  subtitle absent: %s" % (not checks["hasSubtitle"]))
    print("  footer absent: %s" % (not checks["hasFooter"]))
    print("  headers: %r" % checks["headers"])
    print("  data rows: %d (expected %d)" % (checks["rows"], checks["expectedRows"]))
    print("  bold MegaBit cells: %d %r" % (len(got_bold), sorted(got_bold)))
    print("  row heights: %r" % sorted(set(checks["rowHeights"])))
    print("  table size: %.2f x %.2f" % (checks["tableWidth"], checks["tableHeight"]))
    print("  shot size: %.2f x %.2f" % (checks["shot"]["width"], checks["shot"]["height"]))
    print("  Inter faces loaded: %d" % sum(1 for f in checks["fonts"]["faces"] if f["status"] == "loaded"))
    print("  font checks: default=%s base400=%s base600=%s base700=%s check=%s arrow=%s"
          % (checks["fonts"]["baseDefault"], checks["fonts"]["base400"], checks["fonts"]["base600"],
             checks["fonts"]["base700"], checks["fonts"]["glyphCheck"],
             checks["fonts"]["glyphArrow"]))
    print("  blue outline: left=%.1f width=%.1f top=%.1f bottom=%.1f border=%s %s"
          % (checks["overlay"]["left"], checks["overlay"]["width"],
             checks["overlay"]["top"], checks["overlay"]["bottom"],
             checks["overlay"]["borderWidth"], checks["overlay"]["borderColor"]))
    print("  winners: %r" % sorted(got_wins))
    print("  no vertical cell borders: %s" % checks["noVerticalBorders"])
    print("  no outer card border/radius/shadow: %s"
          % (checks["shot"]["border"] == "0px 0px 0px 0px"
             and checks["shot"]["radius"] == "0px"
             and checks["shot"]["shadow"] == "none"))
    print("  cell overflow: %s" % (checks["cellOverflow"] or "none"))

    if os.path.exists(path):
        size = os.path.getsize(path)
        dims = png_size(path)
        print("  file: %s" % path)
        print("  bytes: %d" % size)
        print("  pixels: %d x %d" % dims)
        if size == 0:
            errors.append("PNG empty")
        if dims[0] != checks["shotWanted"] * 2:
            errors.append("PNG width %d != %d" % (dims[0], checks["shotWanted"] * 2))
    else:
        errors.append("PNG missing")

    if errors:
        print("  RESULT: FAIL")
        for err in errors:
            print("    - %s" % err)
        return False
    print("  RESULT: OK")
    return True


def main():
    variants = [
        (
            KEYS,
            1100,
            128,
            "megabit-vs-field-5.png",
            "IMAGE 1 — 5 datasets",
        ),
        (
            ["megabit", "swesmith", "swegym"],
            900,
            150,
            "megabit-vs-field-3.png",
            "IMAGE 2 — 3 datasets",
        ),
    ]

    for keys, vw, cw, filename, label in variants:
        print_table(keys, label)

    ok = True
    for keys, vw, cw, filename, label in variants:
        checks = render_variant(keys, vw, cw, os.path.join(ROOT, "figures", filename))
        ok = validate(checks, filename, os.path.join(ROOT, "figures", filename)) and ok

    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
