---
name: training-journal
description: Keep a durable record of why each long ML training run was launched — its question, expected result, decision rule, and method — and check on runs in flight. Use whenever a training/eval/sweep run is about to be launched, is running, has just finished, or when picking work back up after time away ("what is this run for?", "did it work?", "what should I do while it trains?"). Triggers on: launch training, start a run, kick off a sweep, check on training, is it still running, training finished, what did that run show, resume after a long run, compare runs, why did we change this.
---

# Training journal

Long runs outlive the conversation that started them. By the time results land,
the reason the run existed — what it was supposed to prove, what number counted
as success, what was changed since last time — has usually evaporated. Then the
result gets rationalized instead of read.

This skill keeps that intent on disk, in `journal/<date>-<slug>.md`, one file
per run. Written before launch, updated during, closed with a verdict.

## The script

`scripts/journal.py` (stdlib Python 3, no deps). Journal lives at
`<project>/journal/`, overridable via `--dir` or `$TRAINING_JOURNAL_DIR`.

```
journal.py new "<title>"                    # create the card
journal.py launch <id> --command "..." --log <path> --ckpt <dir>
journal.py note <id> "step 50k: eval_far 0.02, flat since 30k"
journal.py status [--stale 30] [--tail 3]   # are open runs still moving?
journal.py brief                            # reload intent after time away
journal.py close <id> --outcome refuted --verdict "..." [--prune]
journal.py prune [--keep N] [--hard] [--dry-run]   # delete closed cards
journal.py list | show <id> | set <id> k=v | index
```
`<id>` may be omitted (defaults to the newest open run) or given as a unique
substring. `outcome` is one of `confirmed | refuted | inconclusive | bug`.

## When a run is about to be launched

Do this **before** the training command, not after.

1. `journal.py new "<title>"` — creates the card and prints its path.
2. Fill in the four sections by editing the file. Draft them from the
   conversation and show the user the draft; they know the hypothesis better
   than you do. Do not leave `TODO` in place.
   - **Question** — one sentence, answerable from this run's output alone.
   - **Hypothesis** — the number expected, *and the number that refutes it*.
   - **Decision rule** — `if <observation> -> <action>`, plus the early-kill
     condition. Written now so a flat curve later cannot be argued into a win.
   - **Method** — the delta from the previous run. That delta is the experiment.
     If nothing changed, this run answers nothing new; say so.
3. Launch the training, redirecting output to a log file.
4. `journal.py launch <id> --command "<exact command>" --log <log> --ckpt <dir>`
   It records the git SHA and refuses if the plan sections are still blank.

If the user launched something without a card, write the card retroactively and
say that the hypothesis is being reconstructed after the fact.

## While it runs

The run is the slow part; the session should not idle on it.

- `journal.py status` — for each open run: what it expects, the decision rule,
  how long since the log and checkpoint were last written, and the last few log
  lines. A `<-- STALE` flag means the file has not been touched in 30 min:
  the job is likely dead, hung, or throttled. Check before assuming progress.
- `journal.py note <id> "..."` at each real checkpoint — the metric, the step,
  and whether it is on track *against the hypothesis already written down*.
  Readings and facts, not encouragement.
- If an observation triggers the decision rule, say so explicitly and do what
  the rule says — including killing the run. That is why it was written early.
- Between checks, do the work that does not depend on the outcome: the next
  run's card, eval scripts, the ablation, cleanups.

To watch a run without burning the session, prefer the harness's own waiting
tools (a background `Bash` command, `Monitor`, or `/loop`) over sleeping in the
foreground. `references/monitoring.md` has patterns for tailing logs,
detecting a dead job, and pulling scalars out of TensorBoard/W&B/CSV.

## When it finishes

1. Read the actual numbers — the eval the hypothesis named, not the loss curve
   that happens to look good.
2. `journal.py close <id> --outcome <...> --verdict "<answer to the Question>"`.
   The verdict answers the question asked, in the terms the hypothesis set.
   *Refuted is a result.* Record it plainly; do not soften it into
   "promising, needs more steps" unless the decision rule actually said so.
3. Fill in **Follow-ups**, including what this run does *not* tell us
   (confounds, one seed, changed two things at once).
4. Any surprise worth carrying forward — a wrong assumption, a broken metric —
   also belongs in project memory, not only in the card.

## Cleaning up

The journal exists for runs **in flight**. The user keeps their own logs and
checkpoints; a closed card should not accumulate into clutter next to them.

`journal.py prune` deletes closed cards and keeps one `question -> verdict` row
per run in `ARCHIVE.md`. Open runs are never touched.

```
journal.py prune --keep 3        # delete all but the 3 most recent closed cards
journal.py close <id> ... --prune # close and delete in one step
journal.py prune --hard          # delete outright, keeping no row at all
```

Prune when asked, or when closed cards pile up — offer it, do not do it silently.
Default to the archiving form. The one line is what stops a question that was
already answered from being re-run three weeks later; the log files cannot
supply it, because a log holds the numbers and never the prediction they were
supposed to beat. Use `--hard` only when the user explicitly wants no trace, and
`--dry-run` first if there is any doubt about what gets removed.

## Picking work back up

When context has been lost, or the user asks "what's running?", "where were
we?", "what did we learn?": run `journal.py brief` **first**, before reading
code or logs. It prints the open runs with their question, hypothesis, decision
rule, method, and recent notes, then the last few verdicts. Read the relevant
card in full before changing anything about that run.

Do not re-derive intent from a training script — the script says what runs,
never why.

## Rules

- No launch without a written expected result. If the user pushes to skip it,
  write a one-line hypothesis rather than none.
- Never edit **Hypothesis** or **Decision rule** after launch. If they were
  wrong, close the run `inconclusive`, say why, and open a new card.
- Never invent a number for the journal. Every figure in a note or verdict comes
  from a log, a metrics file, or an eval that was actually run.
- One card per run. A sweep is one card if it tests one hypothesis; give a
  member its own card only when it gets its own question.
- Keep cards short. Four sentences that are true beat a page of narration.
