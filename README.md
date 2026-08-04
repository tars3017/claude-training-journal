# training-journal

A Claude Code skill for long ML training runs.

Long runs outlive the conversation that started them. By the time the results
land, the reason the run existed — what it was supposed to prove, what number
counted as success, what was changed since last time — has usually evaporated,
and the result gets rationalized instead of read.

This skill keeps that intent on disk. One markdown file per run:

| Section | Written | Purpose |
|---|---|---|
| **Question** | before launch | one sentence, answerable from this run alone |
| **Hypothesis** | before launch | the number expected — *and the number that refutes it* |
| **Decision rule** | before launch | `if <observation> -> <action>`, plus the early-kill condition |
| **Method** | before launch | the delta from the previous run |
| **Observations** | during | timestamped readings, appended as the run progresses |
| **Verdict** | at close | the answer to the Question, in the hypothesis's own terms |
| **Follow-ups** | at close | next run, and what this one does *not* tell us |

The decision rule is written before launch on purpose: a flat curve two days
later cannot be argued into a win against a rule that already exists.

## Install

As a plugin:

```
/plugin marketplace add tars3017/claude-training-journal
/plugin install training-journal@training-journal
```

Or as a plain skill — clone anywhere and symlink:

```bash
git clone https://github.com/tars3017/claude-training-journal.git
ln -s "$PWD/claude-training-journal/skills/training-journal" ~/.claude/skills/training-journal
```

## Use

Claude invokes it on its own when a run is about to be launched, is in flight,
or has just finished — and when you come back and ask "what's running?".
The CLI underneath is plain stdlib Python 3, usable by hand:

```bash
journal.py new "GCBC baseline on maze stitch split"   # then fill in the card
journal.py launch --command "train.py --steps 200000" --log runs/train.log
journal.py note   "step 50k: near 0.71, far 0.03 — on track"
journal.py status                 # still moving? stale log? matches the plan?
journal.py brief                  # reload intent after days away
journal.py close  --outcome refuted --verdict "far-goal 0.4, the gap is not real"
```

`launch` refuses to mark a run as running while its plan sections are still
blank. That refusal is the point of the skill.

Cards are for runs **in flight** — your logs and checkpoints are the real
artifacts, and closed cards should not pile up next to them:

```bash
journal.py prune --keep 3     # delete older closed cards, keep one line each
journal.py prune --hard       # delete outright, keeping nothing
```

Pruning collapses a card to a single `question -> verdict` row in `ARCHIVE.md`
and deletes the file. Open runs are never touched. That surviving line is the
part a log file cannot reproduce: a log holds the numbers, never the prediction
they were supposed to beat.

Journal lives in `<project>/journal/`, overridable with `--dir` or
`$TRAINING_JOURNAL_DIR`. `INDEX.md` is regenerated on every write.

`skills/training-journal/references/monitoring.md` covers the mechanics:
launching so a run *can* be monitored, telling hung from slow, pulling scalars
out of TensorBoard/W&B/CSV, and waiting without babysitting a terminal.

## License

MIT
