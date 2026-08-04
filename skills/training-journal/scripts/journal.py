#!/usr/bin/env python3
"""Run journal for long ML training runs. Stdlib only.

One markdown file per run, with frontmatter for machine-readable fields and
prose sections for the parts that matter: the question, the expected result,
the decision rule, and the method.

    journal.py new "GCBC baseline on maze stitch split"
    journal.py launch <id> --command "..." --log path/to/train.log
    journal.py note <id> "step 50k: eval_far 0.02, flat since 30k"
    journal.py status
    journal.py brief
    journal.py close <id> --verdict "..." --outcome refuted
"""

import argparse
import datetime as dt
import os
import re
import subprocess
import sys
from pathlib import Path

STATUSES = ("planned", "running", "done", "killed", "failed")
OUTCOMES = ("confirmed", "refuted", "inconclusive", "bug")
OPEN_STATUSES = ("planned", "running")


# --------------------------------------------------------------------------
# journal location
# --------------------------------------------------------------------------

def journal_dir(explicit=None):
    if explicit:
        d = Path(explicit).expanduser()
    elif os.environ.get("TRAINING_JOURNAL_DIR"):
        d = Path(os.environ["TRAINING_JOURNAL_DIR"]).expanduser()
    else:
        d = project_root() / "journal"
    d.mkdir(parents=True, exist_ok=True)
    return d


def project_root():
    cwd = Path.cwd()
    for p in (cwd, *cwd.parents):
        if (p / "journal").is_dir() or (p / ".git").exists():
            return p
    return cwd


# --------------------------------------------------------------------------
# minimal frontmatter parsing (flat keys + one nested `artifacts:` block)
# --------------------------------------------------------------------------

def parse(path):
    text = path.read_text()
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---\n", 4)
    if end == -1:
        return {}, text
    head, body = text[4:end], text[end + 5:]
    meta, block = {}, None
    lines = head.splitlines()
    for i, line in enumerate(lines):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indented = line[:1].isspace()
        key, _, val = line.strip().partition(":")
        key, val = key.strip(), val.strip()
        if indented and block:
            meta[block][key] = val
            continue
        # `key:` with no value opens a nested block only if the next
        # meaningful line is indented; otherwise it is just an empty field.
        nxt = next((l for l in lines[i + 1:] if l.strip()), "")
        if not val and nxt[:1].isspace():
            block = key
            meta[key] = {}
        else:
            block = None
            meta[key] = val
    return meta, body


def dump(meta, body):
    lines = ["---"]
    for key, val in meta.items():
        if isinstance(val, dict):
            lines.append(f"{key}:")
            lines += [f"  {k}: {v}".rstrip() for k, v in val.items()]
        else:
            lines.append(f"{key}: {val}".rstrip())
    lines += ["---", ""]
    return "\n".join(lines) + body.lstrip("\n")


def load_all(jdir):
    runs = []
    for path in sorted(jdir.glob("*.md")):
        if path.name == "INDEX.md":
            continue
        meta, body = parse(path)
        if meta.get("id"):
            runs.append((path, meta, body))
    return runs


def find(jdir, run_id):
    runs = load_all(jdir)
    if not run_id:  # newest open run, else newest run
        opened = [r for r in runs if r[1].get("status") in OPEN_STATUSES]
        pool = opened or runs
        if not pool:
            die("no runs in the journal yet — start with `journal.py new`")
        return pool[-1]
    exact = [r for r in runs if r[1]["id"] == run_id]
    if exact:
        return exact[0]
    partial = [r for r in runs if run_id in r[1]["id"]]
    if len(partial) == 1:
        return partial[0]
    if not partial:
        die(f"no run matching {run_id!r}")
    die(f"{run_id!r} is ambiguous: " + ", ".join(r[1]["id"] for r in partial))


def by_time(run):
    """Chronological key. Filenames sort alphabetically, which scrambles
    runs created on the same day — order by the timestamps instead."""
    _, meta, _ = run
    return (meta.get("closed") or meta.get("launched") or meta.get("created")
            or meta.get("id", ""))


def matches(jdir, run_id):
    return any(run_id in m["id"] for _, m, _ in load_all(jdir))


def die(msg):
    sys.exit(f"journal: {msg}")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def now():
    # seconds, not minutes: two runs closed in the same minute must still
    # order correctly for `prune --keep N` and `brief --recent N`
    return dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def slugify(title):
    s = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return "-".join(s.split("-")[:8]) or "run"


def git_ref(root):
    try:
        sha = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        if sha.returncode != 0:
            return "not-a-git-repo"
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain"],
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return sha.stdout.strip() + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def age_str(seconds):
    if seconds < 90:
        return f"{int(seconds)}s"
    if seconds < 5400:
        return f"{seconds / 60:.0f}m"
    if seconds < 172800:
        return f"{seconds / 3600:.1f}h"
    return f"{seconds / 86400:.1f}d"


def section(body, name):
    """Return the text under `## name` with template comments stripped."""
    m = re.search(rf"^##\s+{re.escape(name)}\s*$(.*?)(?=^##\s|\Z)",
                  body, re.M | re.S)
    if not m:
        return ""
    return re.sub(r"<!--.*?-->", "", m.group(1), flags=re.S).strip()


def first_line(text, width=100):
    for line in text.splitlines():
        line = line.strip().lstrip("-*").strip()
        if line and not line.startswith("<!--"):
            return line[:width]
    return ""


def mtime_age(path):
    try:
        return dt.datetime.now().timestamp() - Path(path).expanduser().stat().st_mtime
    except (OSError, TypeError):
        return None


def tail(path, n=1):
    try:
        with open(Path(path).expanduser(), "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            chunk = min(size, 8192 * max(n, 1))
            fh.seek(size - chunk)
            lines = [ln for ln in fh.read().decode("utf-8", "replace").splitlines() if ln.strip()]
        return lines[-n:]
    except OSError:
        return []


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------

def cmd_new(args, jdir):
    date = dt.date.today().isoformat()
    run_id = args.id or f"{date}-{slugify(args.title)}"
    path = jdir / f"{run_id}.md"
    if path.exists():
        die(f"{path} already exists")

    tpl = Path(__file__).resolve().parent.parent / "templates" / "run-card.md"
    meta, body = parse(tpl) if tpl.exists() else ({}, "")
    if not body:
        die(f"template missing at {tpl}")

    meta.update({
        "id": run_id,
        "title": args.title,
        "status": "planned",
        "created": now(),
        "launched": "",
        "closed": "",
        "outcome": "",
        "code_ref": git_ref(project_root()),
        "command": args.command or "",
        "tags": args.tags or "[]",
    })
    meta.setdefault("artifacts", {})
    meta["artifacts"] = {"log": args.log or "", "ckpt": args.ckpt or "", "metrics": ""}
    path.write_text(dump(meta, body))
    write_index(jdir)
    print(path)
    print("\nFill in Question / Hypothesis / Decision rule / Method BEFORE launching.")


def cmd_launch(args, jdir):
    path, meta, body = find(jdir, args.id)
    missing = [s for s in ("Question", "Hypothesis", "Decision rule", "Method")
               if not section(body, s) or "TODO" in section(body, s)]
    if missing and not args.force:
        die(f"{meta['id']}: these sections are still empty/TODO: {', '.join(missing)}\n"
            "        Fill them in first (that is the point), or pass --force.")
    meta["status"] = "running"
    meta["launched"] = now()
    meta["code_ref"] = git_ref(project_root())
    if args.command:
        meta["command"] = args.command
    if args.log:
        meta.setdefault("artifacts", {})["log"] = args.log
    if args.ckpt:
        meta.setdefault("artifacts", {})["ckpt"] = args.ckpt
    path.write_text(dump(meta, body))
    write_index(jdir)
    print(f"{meta['id']}: running (launched {meta['launched']}, code {meta['code_ref']})")


def cmd_note(args, jdir):
    # the id is optional, so a bare `note "step 50k ..."` must not eat the text
    run_id, words = args.id, list(args.text)
    if run_id and not matches(jdir, run_id):
        words.insert(0, run_id)
        run_id = None
    path, meta, body = find(jdir, run_id)
    text = " ".join(words).strip()
    if not text:
        die("nothing to note")
    entry = f"- {now()} — {text}"
    if re.search(r"^##\s+Observations\s*$", body, re.M):
        body = re.sub(r"(^##\s+Observations\s*$)(.*?)(?=^##\s|\Z)",
                      lambda m: m.group(1) + m.group(2).rstrip() + "\n" + entry + "\n\n",
                      body, count=1, flags=re.M | re.S)
    else:
        body = body.rstrip() + f"\n\n## Observations\n{entry}\n"
    path.write_text(dump(meta, body))
    print(entry)


def cmd_close(args, jdir):
    path, meta, body = find(jdir, args.id)
    if args.outcome and args.outcome not in OUTCOMES:
        die(f"--outcome must be one of {', '.join(OUTCOMES)}")
    meta["status"] = args.status
    meta["closed"] = now()
    meta["outcome"] = args.outcome or meta.get("outcome", "")
    if args.verdict:
        body = re.sub(r"(^##\s+Verdict\s*$)(.*?)(?=^##\s|\Z)",
                      lambda m: m.group(1) + "\n" + args.verdict.strip() + "\n\n",
                      body, count=1, flags=re.M | re.S)
    path.write_text(dump(meta, body))
    print(f"{meta['id']}: {meta['status']}"
          + (f" / {meta['outcome']}" if meta["outcome"] else ""))
    if args.prune:
        apath = jdir / "ARCHIVE.md"
        if not apath.exists():
            apath.write_text(ARCHIVE_HEADER)
        with apath.open("a") as fh:
            fh.write(f"| `{meta['id']}` | {meta.get('outcome') or meta['status']} "
                     f"| {first_line(section(body, 'Question'), 200)} "
                     f"| {first_line(section(body, 'Verdict'), 200) or '—'} |\n")
        path.unlink()
        print(f"  card pruned -> one row in {apath}")
    write_index(jdir)


def cmd_set(args, jdir):
    pairs = list(args.pairs)
    run_id = args.id
    if run_id and "=" in run_id:  # `set key=val` with the id omitted
        pairs.insert(0, run_id)
        run_id = None
    path, meta, body = find(jdir, run_id)
    for pair in pairs:
        key, _, val = pair.partition("=")
        key = key.strip()
        if key.startswith("artifacts."):
            meta.setdefault("artifacts", {})[key.split(".", 1)[1]] = val.strip()
        elif key == "status" and val.strip() not in STATUSES:
            die(f"status must be one of {', '.join(STATUSES)}")
        else:
            meta[key] = val.strip()
    path.write_text(dump(meta, body))
    write_index(jdir)
    print(f"{meta['id']}: " + ", ".join(pairs))


def cmd_list(args, jdir):
    runs = load_all(jdir)
    if args.status:
        runs = [r for r in runs if r[1].get("status") == args.status]
    if not runs:
        print("(no runs)")
        return
    width = max(len(m["id"]) for _, m, _ in runs)
    for _, meta, _ in runs:
        mark = {"running": "▶", "planned": "·", "done": "✓",
                "killed": "✗", "failed": "!"}.get(meta.get("status"), "?")
        out = meta.get("outcome", "")
        print(f"{mark} {meta['id']:<{width}}  {meta.get('status',''):<8}"
              f"{out:<14}{meta.get('title','')}")


def cmd_show(args, jdir):
    path, _, _ = find(jdir, args.id)
    print(path.read_text())


ARCHIVE_HEADER = ("# Archived runs\n\n"
                  "_Append-only. Cards were pruned; these one-liners are all that remains._\n\n"
                  "| run | outcome | question | verdict |\n|---|---|---|---|\n")


def archive_rows(jdir):
    path = jdir / "ARCHIVE.md"
    if not path.exists():
        return []
    return [l for l in path.read_text().splitlines()
            if l.startswith("| ") and not l.startswith("| run ") and "---" not in l]


def cmd_prune(args, jdir):
    """Delete closed run cards. The point of the journal is the open runs;
    closed ones survive as a one-line question -> verdict row (unless --hard)."""
    closed = sorted((r for r in load_all(jdir)
                     if r[1].get("status") not in OPEN_STATUSES), key=by_time)
    victims = closed[:-args.keep] if args.keep else closed
    if not victims:
        print(f"nothing to prune ({len(closed)} closed, keeping {args.keep}).")
        return

    rows = []
    for path, meta, body in victims:
        rows.append(f"| `{meta['id']}` | {meta.get('outcome') or meta.get('status','')} "
                    f"| {first_line(section(body, 'Question'), 200)} "
                    f"| {first_line(section(body, 'Verdict'), 200) or '—'} |")

    if args.dry_run:
        print(f"would delete {len(victims)} card(s)"
              + ("" if args.hard else f", keeping {len(rows)} row(s) in ARCHIVE.md") + ":")
        for (path, _, _), row in zip(victims, rows):
            print(f"  {path.name}\n    {row}" if not args.hard else f"  {path.name}")
        return

    if not args.hard:
        apath = jdir / "ARCHIVE.md"
        if not apath.exists():
            apath.write_text(ARCHIVE_HEADER)
        with apath.open("a") as fh:
            fh.write("\n".join(rows) + "\n")

    for path, _, _ in victims:
        path.unlink()
    write_index(jdir)
    print(f"pruned {len(victims)} card(s)"
          + (" — gone for good." if args.hard else f" -> {jdir / 'ARCHIVE.md'}"))


def cmd_status(args, jdir):
    """Live check on open runs: is it still moving, and does it still match the plan?"""
    runs = [r for r in load_all(jdir) if r[1].get("status") in OPEN_STATUSES]
    if not runs:
        print("no open runs.")
        return
    stale_after = args.stale * 60
    for _, meta, body in runs:
        print(f"\n▶ {meta['id']}  [{meta.get('status')}]  {meta.get('title','')}")
        if meta.get("launched"):
            print(f"  launched  {meta['launched']}  code {meta.get('code_ref','?')}")
        print(f"  expects   {first_line(section(body, 'Hypothesis')) or '(unstated!)'}")
        rule = first_line(section(body, "Decision rule"))
        if rule:
            print(f"  rule      {rule}")
        for kind, p in (meta.get("artifacts") or {}).items():
            if not p:
                continue
            age = mtime_age(p)
            if age is None:
                print(f"  {kind:<9} MISSING: {p}")
                continue
            flag = "  <-- STALE" if age > stale_after else ""
            print(f"  {kind:<9} +{age_str(age)} since write  {p}{flag}")
            if kind == "log" and args.tail:
                for line in tail(p, args.tail):
                    print(f"      | {line[:160]}")
        obs = section(body, "Observations")
        if obs:
            print(f"  last note {first_line(obs.splitlines()[-1] if obs else '')}")
        else:
            print("  last note (none — add one with `journal.py note`)")


def cmd_brief(args, jdir):
    """Compact reload of intent after a long session. Read this before touching a run."""
    runs = load_all(jdir)
    open_runs = [r for r in runs if r[1].get("status") in OPEN_STATUSES]
    closed = sorted((r for r in runs if r[1].get("status") not in OPEN_STATUSES),
                    key=by_time)[-args.recent:]

    print("=" * 72)
    print("OPEN RUNS — what we are waiting on and why")
    print("=" * 72)
    if not open_runs:
        print("(none)")
    for _, meta, body in open_runs:
        print(f"\n## {meta['id']}  [{meta.get('status')}]  {meta.get('title','')}")
        for name in ("Question", "Hypothesis", "Decision rule", "Method"):
            text = section(body, name)
            if text:
                print(f"  {name}: {first_line(text, 300)}")
        if meta.get("command"):
            print(f"  Command: {meta['command'][:300]}")
        obs = [l for l in section(body, "Observations").splitlines() if l.strip()]
        for line in obs[-args.notes:]:
            print(f"  {line.strip()}")

    print("\n" + "=" * 72)
    print(f"LAST {len(closed)} CLOSED — what we already know")
    print("=" * 72)
    for _, meta, body in closed:
        print(f"\n## {meta['id']}  [{meta.get('status')}/{meta.get('outcome','?')}]"
              f"  {meta.get('title','')}")
        print(f"  Q: {first_line(section(body, 'Question'), 300)}")
        print(f"  A: {first_line(section(body, 'Verdict'), 300) or '(no verdict written)'}")
        follow = first_line(section(body, "Follow-ups"), 300)
        if follow:
            print(f"  -> {follow}")

    pruned = archive_rows(jdir)[-args.recent:]
    if pruned:
        print(f"\nPRUNED (card deleted, one line kept) — do not re-run these:")
        for row in pruned:
            cells = [c.strip() for c in row.strip("|").split("|")]
            print("  " + "  ".join(cells))


def write_index(jdir):
    runs = load_all(jdir)
    lines = ["# Run journal", "",
             f"_Regenerated by journal.py — {len(runs)} runs._", ""]
    for group, label in (("running", "Running"), ("planned", "Planned")):
        sel = [r for r in runs if r[1].get("status") == group]
        if sel:
            lines += [f"## {label}", ""]
            for _, m, b in sel:
                lines.append(f"- [`{m['id']}`]({m['id']}.md) — {m.get('title','')}  \n"
                             f"  expects: {first_line(section(b, 'Hypothesis'), 160) or '—'}")
            lines.append("")
    closed = sorted((r for r in runs if r[1].get("status") not in OPEN_STATUSES),
                    key=by_time)
    if closed:
        lines += ["## Closed", "", "| run | outcome | question | verdict |",
                  "|---|---|---|---|"]
        for _, m, b in reversed(closed):
            lines.append(
                f"| [`{m['id']}`]({m['id']}.md) | {m.get('outcome') or m.get('status','')} "
                f"| {first_line(section(b, 'Question'), 90)} "
                f"| {first_line(section(b, 'Verdict'), 90) or '—'} |")
    pruned = archive_rows(jdir)
    if pruned:
        lines += ["", f"## Pruned ({len(pruned)})", "",
                  "_Cards deleted; see ARCHIVE.md._", "",
                  "| run | outcome | question | verdict |", "|---|---|---|---|"]
        lines += list(reversed(pruned))
    (jdir / "INDEX.md").write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", help="journal directory (default: <project>/journal)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("new", help="create a run card (before launching)")
    p.add_argument("title")
    p.add_argument("--id")
    p.add_argument("--command")
    p.add_argument("--log")
    p.add_argument("--ckpt")
    p.add_argument("--tags")
    p.set_defaults(fn=cmd_new)

    p = sub.add_parser("launch", help="mark a run as running (refuses if the plan is blank)")
    p.add_argument("id", nargs="?")
    p.add_argument("--command")
    p.add_argument("--log")
    p.add_argument("--ckpt")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_launch)

    p = sub.add_parser("note", help="append a timestamped observation")
    p.add_argument("id", nargs="?")
    p.add_argument("text", nargs="+")
    p.set_defaults(fn=cmd_note)

    p = sub.add_parser("close", help="write the verdict and close the run")
    p.add_argument("id", nargs="?")
    p.add_argument("--verdict")
    p.add_argument("--outcome", help=", ".join(OUTCOMES))
    p.add_argument("--status", default="done", choices=STATUSES)
    p.add_argument("--prune", action="store_true",
                   help="delete the card immediately, keeping one ARCHIVE.md row")
    p.set_defaults(fn=cmd_close)

    p = sub.add_parser("prune", help="delete closed cards (open runs are never touched)")
    p.add_argument("--keep", type=int, default=0,
                   help="keep the N most recent closed cards intact")
    p.add_argument("--hard", action="store_true",
                   help="do not keep the question/verdict row either — delete outright")
    p.add_argument("--dry-run", action="store_true", help="list what would be deleted")
    p.set_defaults(fn=cmd_prune)

    p = sub.add_parser("set", help="set frontmatter fields, e.g. artifacts.log=path")
    p.add_argument("id", nargs="?")
    p.add_argument("pairs", nargs="+")
    p.set_defaults(fn=cmd_set)

    p = sub.add_parser("list", help="one line per run")
    p.add_argument("--status", choices=STATUSES)
    p.set_defaults(fn=cmd_list)

    p = sub.add_parser("show", help="print a run card")
    p.add_argument("id", nargs="?")
    p.set_defaults(fn=cmd_show)

    p = sub.add_parser("status", help="liveness + staleness of open runs")
    p.add_argument("--stale", type=int, default=30, help="minutes without a write = stale")
    p.add_argument("--tail", type=int, default=3, help="log lines to show")
    p.set_defaults(fn=cmd_status)

    p = sub.add_parser("brief", help="reload intent: open runs + recent verdicts")
    p.add_argument("--recent", type=int, default=5)
    p.add_argument("--notes", type=int, default=3)
    p.set_defaults(fn=cmd_brief)

    p = sub.add_parser("index", help="regenerate INDEX.md")
    p.set_defaults(fn=lambda a, j: (write_index(j), print(j / "INDEX.md"))[1])

    args = ap.parse_args()
    args.fn(args, journal_dir(args.dir))


if __name__ == "__main__":
    main()
