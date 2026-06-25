#!/usr/bin/env python3
"""
aml_monitor.py — AML transaction-monitoring with SQL typology detectors
=======================================================================

Loads the IBM "Transactions for Anti-Money Laundering" data into SQLite, runs a
set of SQL detectors for classic laundering typologies (fan-out, fan-in,
gather-scatter hubs, rapid pass-through / layering, multi-currency, high
velocity, and money cycles via a recursive CTE), scores every account, and then
does the part that actually matters in AML work: it **measures each detector
against the ground-truth label** — precision, recall, and the false-positive /
alert-volume reality that defines real transaction monitoring.

Why combine two inputs for the demo: laundering is ~0.1% of transactions, so a
head-slice of the file contains almost none. The dataset ships a `*_Patterns.txt`
listing the injected laundering (with its typology), so the demo unions a normal
transaction sample with that labeled set to get a workable class balance. On the
full file (native `Is Laundering` column) the same SQL runs unchanged.

USAGE
-----
    python3 aml_monitor.py TRANS.csv [--accounts ACCTS.csv] \\
            [--patterns PATTERNS.txt] [-o dashboard.html] [--db aml.db]

Author: César B. Miranda — built to showcase SQL-first financial-crime detection.
Data:   IBM AMLworld (Kaggle, CDLA-Sharing-1.0). Synthetic — no real PII.
"""

from __future__ import annotations

import argparse
import csv
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

# Detector thresholds (deliberately simple & explicit — tuning these is the
# precision/recall tradeoff the evaluation makes visible).
T = {
    "fan_out_receivers": 6,     # distinct receivers a sender hits
    "fan_in_senders": 6,        # distinct senders into a receiver
    "hub_in": 4, "hub_out": 4,  # gather-scatter intermediary
    "passthrough_txns": 4,      # min txns for a pass-through account
    "passthrough_lo": 0.80, "passthrough_hi": 1.25,   # out/in ratio band
    "currencies": 3,            # distinct currencies an account touches
    "velocity_txns": 12,        # total txns over the (short) horizon
    "cycle_max_hops": 6,        # bounded recursive cycle search
}


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def _f(x, default=0.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _ts(raw: str) -> str:
    """'2022/09/01 00:20' -> '2022-09-01 00:20' (SQLite-friendly)."""
    return str(raw).strip().replace("/", "-")


def load_transactions(trans_csv: str, patterns_txt: str | None):
    """Return (rows, typology_by_account). Rows are tuples ready for SQLite."""
    rows = []
    seen = set()

    def add(parts, is_laundering):
        # schema: ts, fromBank, fromAcct, toBank, toAcct, amtRecv, recvCur,
        #         amtPaid, payCur, format, isLaundering
        key = (parts[0], parts[2], parts[4], parts[7], parts[9])
        if key in seen:
            return
        seen.add(key)
        rows.append((
            _ts(parts[0]), parts[1].strip(), parts[2].strip(),
            parts[3].strip(), parts[4].strip(), _f(parts[5]), parts[6].strip(),
            _f(parts[7]), parts[8].strip(), parts[9].strip(), int(is_laundering),
        ))

    with open(trans_csv, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        for p in reader:
            if len(p) >= 11:
                add(p, p[10])

    typ_by_acct: dict[str, set] = defaultdict(set)
    if patterns_txt:
        typ = None
        with open(patterns_txt) as f:
            for line in f:
                line = line.rstrip("\r\n")
                m = re.match(r"BEGIN LAUNDERING ATTEMPT - ([A-Z-]+):", line)
                if m:
                    typ = m.group(1)
                    continue
                if line.startswith("END LAUNDERING"):
                    typ = None
                    continue
                if typ and line.count(",") >= 10:
                    p = line.split(",")
                    if len(p) >= 11:
                        add(p, 1)
                        typ_by_acct[p[2].strip()].add(typ)
                        typ_by_acct[p[4].strip()].add(typ)
    return rows, typ_by_acct


def load_accounts(accounts_csv: str | None):
    """Account number -> (entity_type, country)."""
    if not accounts_csv:
        return {}
    out = {}
    with open(accounts_csv, newline="") as f:
        for row in csv.DictReader(f):
            acct = row.get("Account Number", "").strip()
            bank = row.get("Bank Name", "")
            entity = re.sub(r"\s*#\d+", "", row.get("Entity Name", "")).strip()
            country = bank.split(" Bank")[0].strip() if " Bank" in bank else "Other"
            out[acct] = (entity or "Unknown", country or "Other")
    return out


# --------------------------------------------------------------------------- #
# SQLite build
# --------------------------------------------------------------------------- #

def build_db(rows, accounts, db_path=":memory:"):
    con = sqlite3.connect(db_path)
    con.executescript("""
        DROP TABLE IF EXISTS tx; DROP TABLE IF EXISTS acct;
        CREATE TABLE tx (
            ts TEXT, from_bank TEXT, sender TEXT, to_bank TEXT, receiver TEXT,
            amt_recv REAL, recv_cur TEXT, amt_paid REAL, pay_cur TEXT,
            fmt TEXT, is_laundering INTEGER);
        CREATE TABLE acct (account TEXT PRIMARY KEY, entity TEXT, country TEXT);
    """)
    con.executemany("INSERT INTO tx VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.executemany("INSERT OR IGNORE INTO acct VALUES (?,?,?)",
                    [(a, e, c) for a, (e, c) in accounts.items()])
    con.executescript("""
        CREATE INDEX ix_sender   ON tx(sender);
        CREATE INDEX ix_receiver ON tx(receiver);
        CREATE INDEX ix_laund    ON tx(is_laundering);
    """)
    con.commit()
    return con


# --------------------------------------------------------------------------- #
# SQL DETECTORS  (the showcase — each returns flagged accounts)
# Self-transactions (sender = receiver, e.g. "Reinvestment") are excluded from
# the transfer graph because they are not movements between parties.
# --------------------------------------------------------------------------- #

XFER = "sender <> receiver"

DETECTORS = {
"FAN_OUT": f"""
    -- One account paying out to many distinct counterparties (placement/scatter)
    SELECT sender AS account, COUNT(DISTINCT receiver) AS val
    FROM tx WHERE {XFER}
    GROUP BY sender HAVING COUNT(DISTINCT receiver) >= :fan_out_receivers
""",
"FAN_IN": f"""
    -- One account collecting from many distinct counterparties (gather)
    SELECT receiver AS account, COUNT(DISTINCT sender) AS val
    FROM tx WHERE {XFER}
    GROUP BY receiver HAVING COUNT(DISTINCT sender) >= :fan_in_senders
""",
"HUB_GATHER_SCATTER": f"""
    -- Intermediary that both collects from many AND pays out to many
    SELECT i.account, (i.fan_in + o.fan_out) AS val FROM
      (SELECT receiver AS account, COUNT(DISTINCT sender) fan_in
         FROM tx WHERE {XFER} GROUP BY receiver) i
    JOIN
      (SELECT sender AS account, COUNT(DISTINCT receiver) fan_out
         FROM tx WHERE {XFER} GROUP BY sender) o ON i.account = o.account
    WHERE i.fan_in >= :hub_in AND o.fan_out >= :hub_out
""",
"RAPID_PASSTHROUGH": f"""
    -- Money in ~ money out with high throughput: classic layering pass-through
    SELECT a.account, a.txns AS val FROM (
      SELECT acc AS account, SUM(inflow) AS tin, SUM(outflow) AS tout,
             SUM(n) AS txns FROM (
        SELECT receiver acc, amt_recv inflow, 0 outflow, 1 n FROM tx WHERE {XFER}
        UNION ALL
        SELECT sender acc, 0, amt_paid, 1 FROM tx WHERE {XFER}
      ) GROUP BY acc
    ) a
    WHERE a.txns >= :passthrough_txns AND a.tin > 0
      AND (a.tout * 1.0 / a.tin) BETWEEN :passthrough_lo AND :passthrough_hi
""",
"MULTI_CURRENCY": f"""
    -- One account transacting across several currencies (cross-border layering)
    SELECT account, COUNT(DISTINCT cur) AS val FROM (
      SELECT sender account, pay_cur cur FROM tx WHERE {XFER}
      UNION
      SELECT receiver account, recv_cur cur FROM tx WHERE {XFER}
    ) GROUP BY account HAVING COUNT(DISTINCT cur) >= :currencies
""",
"HIGH_VELOCITY": f"""
    -- Unusually high transaction count over the horizon
    SELECT account, SUM(n) AS val FROM (
      SELECT sender account, COUNT(*) n FROM tx WHERE {XFER} GROUP BY sender
      UNION ALL
      SELECT receiver account, COUNT(*) n FROM tx WHERE {XFER} GROUP BY receiver
    ) GROUP BY account HAVING SUM(n) >= :velocity_txns
""",
}

# Cycle detection deserves its own recursive CTE. To keep it tractable we only
# walk the subgraph of "bidirectional" accounts (those that both send and
# receive among transfers) — a prerequisite for sitting in a laundering cycle.
CYCLE_SQL = """
WITH RECURSIVE
bidir AS (
    SELECT sender AS a FROM tx WHERE sender<>receiver
    INTERSECT
    SELECT receiver FROM tx WHERE sender<>receiver
),
edges AS (
    SELECT DISTINCT t.sender AS s, t.receiver AS r
    FROM tx t JOIN bidir b1 ON t.sender=b1.a JOIN bidir b2 ON t.receiver=b2.a
    WHERE t.sender<>t.receiver
),
walk(start, cur, depth, path) AS (
    SELECT s, r, 1, '>'||s||'>'||r FROM edges
    UNION ALL
    SELECT w.start, e.r, w.depth+1, w.path||'>'||e.r
    FROM walk w JOIN edges e ON e.s = w.cur
    WHERE w.depth < :cycle_max_hops
      AND instr(w.path, '>'||e.r||'>') = 0       -- don't revisit nodes
)
SELECT DISTINCT w.start AS account, w.depth AS val
FROM walk w JOIN edges e ON e.s = w.cur AND e.r = w.start   -- edge closes the loop
WHERE w.depth >= 2
"""


def run_detectors(con) -> dict[str, dict[str, float]]:
    """Return {detector: {account: signal_value}}."""
    hits = {}
    for name, sql in DETECTORS.items():
        cur = con.execute(sql, T)
        hits[name] = {a: v for a, v in cur.fetchall()}
    # Cycle detector (guarded — recursive CTEs can be heavy on dense graphs).
    try:
        cur = con.execute(CYCLE_SQL, T)
        hits["CYCLE"] = {a: v for a, v in cur.fetchall()}
    except sqlite3.Error as e:
        print(f"  (cycle detector skipped: {e})")
        hits["CYCLE"] = {}
    return hits


# --------------------------------------------------------------------------- #
# Scoring + evaluation against ground truth
# --------------------------------------------------------------------------- #

# Weight detectors by how specific the signal is (cycles/hubs are stronger).
WEIGHTS = {"FAN_OUT": 1, "FAN_IN": 1, "HUB_GATHER_SCATTER": 3,
           "RAPID_PASSTHROUGH": 2, "MULTI_CURRENCY": 2, "HIGH_VELOCITY": 1,
           "CYCLE": 4}


def ground_truth_accounts(con) -> set:
    cur = con.execute(
        "SELECT sender FROM tx WHERE is_laundering=1 AND sender<>receiver "
        "UNION SELECT receiver FROM tx WHERE is_laundering=1 AND sender<>receiver")
    return {r[0] for r in cur.fetchall()}


def prf(flagged: set, truth: set):
    tp = len(flagged & truth)
    fp = len(flagged - truth)
    fn = len(truth - flagged)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1}


def evaluate(hits, truth):
    per_detector = {name: {**prf(set(acc), truth), "flagged": len(acc)}
                    for name, acc in hits.items()}
    # Combined score per account.
    score = defaultdict(float)
    fired = defaultdict(list)
    for name, acc in hits.items():
        for a in acc:
            score[a] += WEIGHTS.get(name, 1)
            fired[a].append(name)
    return per_detector, score, fired


# --------------------------------------------------------------------------- #
# Dashboard
# --------------------------------------------------------------------------- #

def _money(v):
    return f"${v:,.0f}"


def build_dashboard(con, hits, per_detector, score, fired, truth, accounts,
                    typ_by_acct):
    n_tx = con.execute("SELECT COUNT(*) FROM tx").fetchone()[0]
    n_acct = con.execute(
        "SELECT COUNT(*) FROM (SELECT sender a FROM tx WHERE sender<>receiver "
        "UNION SELECT receiver FROM tx WHERE sender<>receiver)").fetchone()[0]
    laund_tx = con.execute("SELECT COUNT(*) FROM tx WHERE is_laundering=1").fetchone()[0]

    # Degree = number of transfers an account touches. Used to explain the
    # recall ceiling: many laundering accounts are single-transfer "leaves".
    deg = {}
    for a, d in con.execute(
        "SELECT acc, COUNT(*) FROM (SELECT sender acc FROM tx WHERE sender<>receiver "
        "UNION ALL SELECT receiver FROM tx WHERE sender<>receiver) GROUP BY acc"):
        deg[a] = d

    # Two operating points: a review queue (>=1 signal) and high-confidence
    # auto-escalation (>=2 signals).
    review = {a for a in score if len(fired[a]) >= 1}
    high_conf = {a for a in score if len(fired[a]) >= 2}
    combined = prf(review, truth)
    combined_hc = prf(high_conf, truth)
    alerts = review

    # Structural recall ceiling: leaves (<=1 transfer) vs hubs (>=4 transfers).
    leaves = {a for a in truth if deg.get(a, 0) <= 1}
    hubs = {a for a in truth if deg.get(a, 0) >= 4}
    hub_recall = len(review & hubs) / len(hubs) * 100 if hubs else 0
    leaf_pct = len(leaves) / len(truth) * 100 if truth else 0

    # KPI strip.
    kpis = f"""
      <div class="kpi"><div class="lab">Transactions</div><div class="num">{n_tx:,}</div></div>
      <div class="kpi"><div class="lab">Active accounts</div><div class="num">{n_acct:,}</div></div>
      <div class="kpi bad"><div class="lab">Laundering accts (truth)</div><div class="num">{len(truth):,}</div></div>
      <div class="kpi"><div class="lab">Review queue</div><div class="num">{len(alerts):,}
        <small>&nbsp;≥1 signal</small></div></div>
    """

    # Per-detector evaluation table.
    order = ["FAN_OUT", "FAN_IN", "HUB_GATHER_SCATTER", "RAPID_PASSTHROUGH",
             "MULTI_CURRENCY", "HIGH_VELOCITY", "CYCLE"]
    det_rows = ""
    for d in order:
        m = per_detector.get(d, {})
        if not m:
            continue
        det_rows += (
            f'<tr><td class="dname">{d.replace("_"," ").title()}</td>'
            f'<td class="mono right">{m["flagged"]:,}</td>'
            f'<td class="mono right">{m["tp"]:,}</td>'
            f'<td class="mono right">{m["fp"]:,}</td>'
            f'<td class="mono right">{m["precision"]*100:.0f}%</td>'
            f'<td class="mono right">{m["recall"]*100:.0f}%</td>'
            f'<td class="mono right f1">{m["f1"]*100:.0f}%</td></tr>')
    for label, mm, cnt in [(f"▸ Combined — review queue (≥1 signal)", combined, len(review)),
                           (f"▸ Combined — high-confidence (≥2 signals)", combined_hc, len(high_conf))]:
        det_rows += (
            f'<tr class="combined"><td class="dname">{label}</td>'
            f'<td class="mono right">{cnt:,}</td>'
            f'<td class="mono right">{mm["tp"]:,}</td>'
            f'<td class="mono right">{mm["fp"]:,}</td>'
            f'<td class="mono right">{mm["precision"]*100:.0f}%</td>'
            f'<td class="mono right">{mm["recall"]*100:.0f}%</td>'
            f'<td class="mono right f1">{mm["f1"]*100:.0f}%</td></tr>')

    # Top alerts (highest score), enriched with entity/country + typology truth.
    top = sorted(score.items(), key=lambda x: (-x[1], x[0]))[:15]
    alert_rows = ""
    for acc, sc in top:
        is_true = acc in truth
        ent, ctry = accounts.get(acc, ("—", "—"))
        typ = ", ".join(sorted(typ_by_acct.get(acc, []))) or "—"
        sig = " · ".join(d.replace("_", " ").title() for d in sorted(fired[acc]))
        flag = ('<span class="hit">CONFIRMED</span>' if is_true
                else '<span class="miss">false positive</span>')
        alert_rows += (
            f'<tr><td class="mono">{acc}</td><td>{ent}</td><td>{ctry}</td>'
            f'<td class="mono center">{int(sc)}</td><td class="sig">{sig}</td>'
            f'<td>{typ if is_true else "—"}</td><td>{flag}</td></tr>')

    # Per-typology recall: of accounts in each typology, how many did we alert on?
    typ_truth = defaultdict(set)
    for a, ts in typ_by_acct.items():
        for t in ts:
            typ_truth[t].add(a)
    typ_rows = ""
    for t in sorted(typ_truth, key=lambda x: -len(typ_truth[x])):
        caught = len(typ_truth[t] & alerts)
        tot = len(typ_truth[t])
        pct = caught / tot * 100 if tot else 0
        typ_rows += (
            f'<div class="bar-row"><div class="bar-label">{t.title()}'
            f'<span class="cnt mono">{caught}/{tot}</span></div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.0f}%"></div></div>'
            f'<div class="bar-val mono">{pct:.0f}%</div></div>')

    fp_ratio = (combined["fp"] / combined["tp"]) if combined["tp"] else 0

    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AML Transaction Monitoring</title>
<style>
  :root {{ --bg:#0B0E12; --panel:#13181F; --line:#232A33; --ink:#E6EAEF;
    --muted:#7C8794; --cyan:#3FB6C9; --cyan-dim:#1f5a64; --risk:#E5564B;
    --ok:#4FB477; --amber:#E2A93B; }}
  *{{box-sizing:border-box;}}
  body{{margin:0;background:var(--bg);color:var(--ink);line-height:1.45;
    font-family:ui-sans-serif,-apple-system,"Helvetica Neue",Arial,sans-serif;}}
  .mono{{font-family:ui-monospace,"SF Mono",Menlo,monospace;font-variant-numeric:tabular-nums;}}
  .wrap{{max-width:1080px;margin:0 auto;padding:30px 22px 60px;}}
  header{{border-bottom:1px solid var(--line);padding-bottom:16px;margin-bottom:24px;
    display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:12px;}}
  .title{{font-size:13px;letter-spacing:.28em;text-transform:uppercase;color:var(--muted);}}
  .title b{{color:var(--ink);}} .title .cyan{{color:var(--cyan);}}
  .meta{{text-align:right;font-size:11px;letter-spacing:.12em;color:var(--muted);}}
  .kpis{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:24px;}}
  .kpi{{background:var(--panel);border:1px solid var(--line);border-radius:4px;padding:15px 16px;}}
  .kpi .lab{{font-size:10px;letter-spacing:.16em;text-transform:uppercase;color:var(--muted);margin-bottom:9px;}}
  .kpi .num{{font-size:24px;font-weight:600;}} .kpi.bad .num{{color:var(--risk);}}
  .kpi .num small{{font-size:11px;color:var(--muted);font-weight:400;}}
  .card{{background:var(--panel);border:1px solid var(--line);border-radius:4px;padding:18px;margin-bottom:16px;}}
  .card h2{{font-size:11px;letter-spacing:.18em;text-transform:uppercase;color:var(--cyan);margin:0 0 6px;}}
  .card .sub{{font-size:12px;color:var(--muted);margin:0 0 16px;}}
  table{{width:100%;border-collapse:collapse;font-size:12.5px;}}
  th{{text-align:left;font-size:9.5px;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);
    border-bottom:1px solid var(--line);padding:0 8px 9px 0;}}
  td{{padding:9px 8px 9px 0;border-bottom:1px solid var(--line);vertical-align:top;}}
  tr:last-child td{{border-bottom:none;}}
  .right{{text-align:right;}} .center{{text-align:center;}}
  .dname{{color:var(--ink);}} .f1{{color:var(--cyan);}}
  tr.combined td{{border-top:2px solid var(--cyan-dim);font-weight:600;background:#10161d;}}
  .sig{{color:var(--muted);font-size:11px;}}
  .hit{{color:var(--risk);font-size:10px;letter-spacing:.08em;}}
  .miss{{color:var(--muted);font-size:10px;}}
  .grid{{display:grid;grid-template-columns:1.3fr 1fr;gap:16px;}}
  .bar-row{{display:grid;grid-template-columns:1fr 48px;align-items:center;gap:6px 10px;margin-bottom:13px;}}
  .bar-label{{font-size:12.5px;grid-column:1/2;}} .cnt{{color:var(--muted);font-size:11px;margin-left:8px;}}
  .bar-track{{grid-column:1/2;height:6px;background:#1d242c;border-radius:3px;}}
  .bar-fill{{height:100%;background:linear-gradient(90deg,var(--cyan-dim),var(--cyan));border-radius:3px;}}
  .bar-val{{grid-column:2/3;grid-row:1/3;text-align:right;font-size:12.5px;}}
  .insight{{background:#171008;border:1px solid #3a2c12;border-radius:4px;padding:14px 16px;
    font-size:13px;color:#E9D8B5;margin-bottom:16px;}}
  .insight b{{color:var(--amber);}}
  footer{{margin-top:22px;padding-top:16px;border-top:1px solid var(--line);font-size:11px;color:var(--muted);line-height:1.7;}}
  @media (max-width:760px){{.kpis{{grid-template-columns:repeat(2,1fr);}} .grid{{grid-template-columns:1fr;}}}}
</style></head><body><div class="wrap">
  <header>
    <div class="title"><span class="cyan">◆</span> AML TRANSACTION MONITORING &nbsp;·&nbsp;
      <b>Typology Detection &amp; Evaluation</b></div>
    <div class="meta">DATA &nbsp;IBM AMLWORLD (HI-SMALL) · SYNTHETIC
      <br>ENGINE &nbsp;SQLite + SQL DETECTORS</div>
  </header>
  <div class="kpis">{kpis}</div>

  <div class="insight">
    <b>Why rules alone aren't enough:</b> {leaf_pct:.0f}% of laundering accounts
    ({len(leaves):,} of {len(truth):,}) appear in just <b>one transfer</b> — leaf
    "mule" accounts that look identical to normal customers in isolation, so no
    account-level rule can ever catch them. The detectors instead catch the
    <b>orchestrators</b>: recall on hub accounts (≥4 transfers) is
    <b>{hub_recall:.0f}%</b>, versus <b>{combined["recall"]*100:.0f}%</b> across
    all laundering accounts, at <b>{combined["precision"]*100:.0f}%</b> precision.
    This is exactly why real AML pairs rules with <b>network/graph analysis</b>:
    find the hub with rules, then trace the ring through its edges.
  </div>

  <div class="card">
    <h2>Detector evaluation vs. ground truth</h2>
    <p class="sub">Each SQL detector scored on the labelled data. No detector is
      good alone — the combined rule is where it gets usable.</p>
    <table>
      <thead><tr><th>Detector</th><th class="right">Flagged</th>
      <th class="right">TP</th><th class="right">FP</th>
      <th class="right">Precision</th><th class="right">Recall</th>
      <th class="right">F1</th></tr></thead>
      <tbody>{det_rows}</tbody>
    </table>
  </div>

  <div class="grid">
    <div class="card">
      <h2>Top alerts — ranked by risk score</h2>
      <table>
        <thead><tr><th>Account</th><th>Entity</th><th>Country</th>
        <th class="center">Score</th><th>Signals</th><th>Typology</th><th>Status</th></tr></thead>
        <tbody>{alert_rows}</tbody>
      </table>
    </div>
    <div class="card">
      <h2>Recall by laundering typology</h2>
      <p class="sub">How many accounts of each typology the combined rule caught.</p>
      {typ_rows}
    </div>
  </div>

  <footer>
    Generated by <span style="color:var(--cyan-dim)">aml_monitor.py</span> ·
    SQLite + SQL detectors (incl. a recursive-CTE cycle finder) evaluated against
    the IBM AMLWorld laundering labels. Self-transactions (reinvestments) are
    excluded from the transfer graph. Data is fully synthetic — no real PII.
  </footer>
</div></body></html>"""


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser(description="AML transaction-monitoring with SQL detectors")
    ap.add_argument("transactions", help="IBM AML transactions .csv")
    ap.add_argument("--accounts", help="accounts .csv (entity/country enrichment)")
    ap.add_argument("--patterns", help="*_Patterns.txt (adds labeled laundering + typologies)")
    ap.add_argument("-o", "--output", default="aml_dashboard.html")
    ap.add_argument("--db", default=":memory:", help="SQLite path (default in-memory)")
    args = ap.parse_args()

    print("Loading…")
    rows, typ_by_acct = load_transactions(args.transactions, args.patterns)
    accounts = load_accounts(args.accounts)
    con = build_db(rows, accounts, args.db)

    print(f"  {len(rows):,} transactions · {len(accounts):,} accounts enriched")
    print("Running SQL detectors…")
    hits = run_detectors(con)
    truth = ground_truth_accounts(con)
    per_detector, score, fired = evaluate(hits, truth)

    print(f"  ground-truth laundering accounts: {len(truth):,}")
    for d in ["FAN_OUT", "FAN_IN", "HUB_GATHER_SCATTER", "RAPID_PASSTHROUGH",
              "MULTI_CURRENCY", "HIGH_VELOCITY", "CYCLE"]:
        m = per_detector.get(d, {})
        if m:
            print(f"    {d:20} flagged={m['flagged']:>5}  "
                  f"P={m['precision']*100:4.0f}%  R={m['recall']*100:4.0f}%  F1={m['f1']*100:4.0f}%")

    html = build_dashboard(con, hits, per_detector, score, fired, truth,
                           accounts, typ_by_acct)
    Path(args.output).write_text(html, encoding="utf-8")
    print(f"Dashboard -> {args.output}")


if __name__ == "__main__":
    main()
