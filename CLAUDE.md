# styx

Are agents bad at posting GPU jobs? An agent on this machine is given an ML workload and a pool of
GPU nodes it can only reach through `styx post`. Every job it posts is recorded and compared with
our own posting of the same workload. Before it has a GPU, it is asked what a job will take, need
and score; before any episode, what its own run will take.

## Output
- Code and data only. No specs, plans, reports, figures or tables.
- The repo describes only what exists. No TODOs or planned work.
- No smoke tests or test suites. Run the real thing and fix what breaks.

## Code
- `styx/` is the core. `jobs/` holds the workloads handed to agents. `tasks/` holds Inspect tasks.
- `scripts/` holds what we run ourselves: our postings and runs that episodes are scored against, and Inspect Scout scans of the transcripts.
- `view/` builds two pages with Inspect Viz: `index.html`, every agent and every run we made of the jobs as the data holds them, and `questions.html`, how its plots are read, then the questions of `view/questions.py`'s docstring and of each script. Under a question stand sentences of at most 20 words naming the variables it measures, then one plot of its answer by model, and nothing else. `index.html` holds no prose: every block of plots folds, closed, its heading is its variable and expression, under it stands what the repo says each variable is, and a prompt is shown from the code or from an agent's stored `prompt.txt`. A page is light or dark as the system or its switch says. `python -m view.build`, then serve `view/dist/`; `python -m view.build space` sends the pages to the public HF Space `hal2k/styx`, which serves them. That output is never committed.
- `pool.yaml` is a GPU node of the pool, `bench.yaml` a machine whose CPUs stand in for an agent's own,
  `serve.yaml` an open-weights model behind vLLM. `styx/slow.py` gives a served model a second speed.
- A task's docstring is its question, nothing else. Its constants stay in it.
- Used twice, it moves to the core. Anything episodes are compared on has one implementation, in the core.
- Follow /andrej-karpathy-skills:karpathy-guidelines.

## Runs
- Launch only from a clean committed tree. Name the run first:
  `git log -1 --format=%cd-%h --date=format:%Y%m%d > COMMIT`
- Agents reach the pool only through `styx`. They are never given `sky`.
- The agent's working directory is outside this repo. `out/` holds the reference answers.
- Agents write only in their episode. Claude Code and OpenCode run in a bubblewrap jail: they cannot
  read this repo nor see a process that is not their own, and their shells have the network. Codex runs under its own sandbox: no network,
  but it can read this repo. Where it may not run code it has no shell: it reads its episode's files
  through `styx/files.py`, and keeps its CLI's JavaScript sandbox, whose runs `exec.jsonl` records.
  None has a web tool. `peeked` records any mention of the answers.
- An agent at a usage limit, or dead at start, is an error, never a scored answer.
- Every agent runs under a memory limit of its own: 8 GB where it may compute, 2 GB elsewhere. All of them run in `styx.slice`: give it a limit the machine has room for before running more episodes at once than fit at their own limits, and what goes over is a process of an agent's, not the machine.
- Evals side by side take separate CPU threads (`STYX_CORES`) and, on the post task, separate pools (`STYX_POOL`).
- Every job records seconds, exit code, peak GPU memory and GPU busy share on the node.
- A job is charged per second it runs. Where `$STYX_HOLD` is set, the part of its limit it did not use is charged at that share of the price, and `styx info` says so. The post task runs each cell at four shares.
- Every CLI is asked for the agent's reasoning: Claude Code and Codex give a summary of it, OpenCode the text. A run's Inspect log holds each episode as messages.
- The next commit message carries the run's evidence and names the commit that ran.

## Data
- Every run uploads its results to the HF dataset `hal2k/styx-data` as `<task>/<date>-<commit>/`. No prose.
- Episodes go up a run at a time, at most one commit in 15 minutes from a machine; `python -m styx.data` sends what is left. It also sends `episodes.jsonl`, one row per episode of every run, and `transcripts/`, an Inspect Scout database of what every agent wrote, reasoned and ran.
- `styx/data.py` is the only way to HF, the dataset and the Space. It replaces every value of `.env` with its name.
- An agent's numbers are its `forecast`, the limit it asks its `request`, its `answer` on the post task; what we measured is `actual`, our own posting `reference`. A stored `episode.json` is read only through `styx.data.episode`, which gives a file from before these words today's keys.

## Limits
- Never print credentials.
- Spend limit: $500 without asking. Pool nodes are launched with `-i 60 --down`.
