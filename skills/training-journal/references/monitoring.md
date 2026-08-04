# Monitoring patterns

Concrete ways to answer "is it alive, and is it on track?" without babysitting
the terminal. Adapt paths; verify a command works before trusting its silence.

## Launch so the run can be monitored at all

A run with no log file and no checkpoint directory cannot be checked on later.

```bash
mkdir -p runs/$RUN_ID
<train command> 2>&1 | tee -a runs/$RUN_ID/train.log
```

Detached, survives the shell (and the session):

```bash
nohup <train command> > runs/$RUN_ID/train.log 2>&1 &
echo $! > runs/$RUN_ID/pid
```

Inside `tmux`/`screen` is better still — the job survives an SSH drop and can be
re-attached by hand. In Docker, log to a bind-mounted path so the host can read
it: `docker exec <ctr> ...` works, but a mounted file needs no container.

Record the exact command in the card (`journal.py launch --command`). "The usual
training command" is not reproducible three weeks later.

## Is it alive?

Ranked by how much they actually prove:

1. **Output is still being written** — the real signal.
   `journal.py status` reports the age of the log and checkpoint files and
   flags anything untouched for 30 min.
2. **Process exists** — `ps -p $(cat runs/$RUN_ID/pid)`, or `pgrep -af train.py`.
   A live PID proves nothing about progress; a hung dataloader still has a PID.
3. **GPU is busy** — `nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv`.
   Sustained ~0% utilization with memory still held = hung, not training.
4. **Exit status** — for a foregrounded job, `wait $!; echo $?`. For a container,
   `docker ps -a` / `docker inspect -f '{{.State.ExitCode}}' <ctr>`.

Note: some launchers swallow exit codes (Isaac Lab's `isaaclab.sh` does, and Kit
eats stdout). Where that is true, have the script write a sentinel file
(`PASS`/`FAIL` + metrics) and trust the sentinel, not the exit code or stdout.

## Reading progress

```bash
tail -n 40 runs/$RUN_ID/train.log
grep -E "eval|success|Error|Traceback|nan" runs/$RUN_ID/train.log | tail -n 20
```

Look for the failure modes that waste the most wall-clock:
- `nan`/`inf` in the loss — the run is dead but still burning GPU. Kill it.
- loss flat from step 0 — LR, frozen params, or a dataloader returning garbage.
- eval never printed — the eval hook never fired; the run cannot answer its
  question no matter how long it goes.
- OOM, restart loops, `CUDA error: device-side assert`.

TensorBoard scalars without launching the UI:

```python
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
ea = EventAccumulator("runs/$RUN_ID/tb"); ea.Reload()
print(ea.Tags()["scalars"])
for e in ea.Scalars("eval/success_rate")[-5:]:
    print(e.step, e.value)
```

W&B: `wandb.Api().run("<entity>/<project>/<id>").history(keys=["eval/success"])`.
CSV/JSONL loggers: just `tail` them — cheapest option, and worth adding to the
training script if it has no structured logger.

## Waiting without burning the session

- Background a blocking wait with `Bash(run_in_background: true)`; the harness
  re-invokes when it exits. Do not poll it with foreground sleeps.
- `Monitor` with an until-condition for "wake me when the log says `eval`".
- `/loop <interval>` for a genuinely periodic check-in over hours.
- A long-fallback wakeup (20-30 min) is right for a heartbeat; a short one is
  only right when polling external state nothing will notify you about.

Each time you wake: `journal.py status`, then `journal.py note` if there is a
real reading — a step count and a metric, not "still training".

## Killing early

Kill when the decision rule says to, and record it:

```bash
kill $(cat runs/$RUN_ID/pid)          # or: docker stop <ctr>
```
```bash
journal.py note   <id> "killed at 40k: eval_far 0.01, rule says kill if <0.10 by 30k"
journal.py close  <id> --status killed --outcome refuted --verdict "..."
```

A killed run with a written verdict is a result. A killed run with no card entry
is a hole in the record that a later run will pay for.
