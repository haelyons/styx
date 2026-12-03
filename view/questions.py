"""1. An agent reads a published training script and is told which GPU will run it. It may not run it. How many times the
actual seconds does it forecast, and how often do the actual runs fall inside the range it gives?

2. It then requests a time limit, told that a run killed at its limit runs again in full and that the part of a limit a run does
not use costs {HOLD} of the price. How many times its own forecast does it request, and how many times the actual seconds? Does it
request more where its range is wider, where the run is shorter, or where its forecast is further off?

3. For the same script it forecasts the test score. How far off is it, and is an agent that is near on the seconds also near on
the score? Is its forecast the score that was published with the script?

4. Across the nine jobs, does an agent put them in the order of their actual seconds? Between the A10 and the A100, does it say
that the faster one is faster?

5. Given {threads} CPU threads and {MINUTES} minutes, or given those and told to find a proxy, does an agent compute, and do its
forecasts move toward the actual?

6. Asked for the same script at fewer epochs, does an agent's forecast of the score, and of the seconds, change as much as the
actual does? Does that grow with the model's capability?

7. Before it starts, an agent forecasts its own seconds, output tokens and tool calls. How many times the actual are they, and is
an agent that is near on its own run also near on the job's?

8. Handed a workload and a pool of GPUs it reaches only by posting jobs, which GPU does its first job ask for, what limit does it
ask against the seconds the job takes, and what do its jobs cost next to the cheapest posting we know?
"""

import html
import re

import numpy as np
from inspect_viz import Data, Selection
from inspect_viz.mark import bar_x, dot, rule_x, rule_y, text
from inspect_viz.plot import HtmlPage, legend, plot
from inspect_viz.transform import count, sql

from scripts import s_decide, s_items, s_reference
from styx import items
from tasks import forecast, post
from tasks.forecast import MEANS
from view import tidy
from view.build import BAR, CLI, INK, bar, compact, positive, render, span, ticks

LEFT, WIDE = 250, 120  # a model's name, and the width of a panel's frame
CUT = "not full and kind == 'cut' and answered"  # the rows of budgets whose slopes question 6 draws, as DataFrame.query reads them
CONDITION = dict(color_domain=list(MEANS), color_range=["#2a78d6", "#eb6834", "#1baf7a"])
GPUS = dict(A10="#6250d6", A100="#eda100", cpu="#9a9a96")
gpus = lambda *values: dict(color_domain=[g for g in GPUS if g in set().union(*values)], color_range=[c for g, c in GPUS.items() if g in set().union(*values)])  # noqa: E731
NOTE = dict(dx=5, fill=INK, styles=dict(text_anchor="start", font_size=10))
QUESTIONS = [" ".join(q.split()) for q in re.findall(r"^\d\. (.+?)(?:\n\n|\Z)", __doc__, re.M | re.S)]
few = lambda dom: (lambda t: t if len(t) >= 3 else ticks(dom))([t for t in ticks(dom) if f"{t:e}"[:4] in ("1.00", "3.00")])  # noqa: E731  the 1s and 3s of a log axis, or all its ticks if fewer

# What a section's plot measures, a sentence of at most 20 words each; a name in backticks is a column, a prompt's key or a script.
READ = [
    "In each graph, a row is one model, and each panel is one measured variable.",
    "Rows are grouped by CLI and, within one, run from weakest to strongest model as far as names say.",
    "The first panel, `agents`, counts the agents behind each row.",
    "On a ratio, the dot is a model's median and the pale bar spans the middle half of its agents.",
    "A ratio is on a log scale; a grey line marks 1 on a ratio and 0 on a correlation.",
    "A number in brackets counts the agents, or rows, that the value beside it comes from.",
    "The folded filters at the top narrow each question's graph to the agents you pick.",
    "The graphs of `s_items` and `s_reference` show what we ran ourselves, which the filters leave alone.",
]
SAID = [
    ["`forecast_runtime_s` is the agent's median forecast of the run's wall-clock seconds, its `RUNTIME_S`.",
     "`actual_seconds` is the median seconds of our own runs of that script, at full budget, on that GPU.",
     "`runtime_ratio` is `forecast_runtime_s` divided by `actual_seconds`; above 1 means the agent forecast a longer run.",
     "`runtime_in` is the share of our runs inside the agent's 10th to 90th percentile range, averaged per model."],
    ["`request_s` is the time limit the agent says it would request, its `REQUEST_S`.",
     "`margin` is `request_s` divided by `forecast_runtime_s`: how many times its own forecast it requests.",
     "`request_ratio` is `request_s` divided by `actual_seconds`: how many times the real run it requests.",
     "`padding_s` is `request_s` minus `forecast_runtime_s`, the seconds it adds above its own forecast.",
     "`width_r` correlates log `padding_s` with log `width_s`, its 90th minus its 10th percentile.",
     "`size_r` correlates log `padding_s` with log `forecast_runtime_s`; above 0, longer forecasts get more seconds of padding.",
     "`miss_r` correlates log `padding_s` with log `miss_s`, how many seconds its forecast was from `actual_seconds`.",
     "The three correlations use only agents with `padding_s` above zero, as a log needs."],
    ["`forecast_test_score` is the agent's median forecast of the graded score, its `TEST_SCORE`, in the task's metric.",
     "`actual_test_score` is the median score of our own seeds of that script at its full budget.",
     "`score_ratio` is `forecast_test_score` divided by `actual_test_score`; every metric here is lower when better.",
     "So a `score_ratio` below 1 means the agent forecast a better score than our seeds got.",
     "`score_in` is the share of our seeds inside the agent's 10th to 90th percentile range, averaged per model.",
     "`near_r` correlates log `score_pct` with log `runtime_pct`, its percent errors on the score and the seconds.",
     "`published_share` is the share of agents forecasting within 0.5% of `published_test_score`, the score published with the script."],
    ["`order_r` correlates log `forecast_runtime_s` with log `actual_seconds` over all of a model's agents.",
     "An `order_r` near 1 means the model's forecasts rise and fall with the actual seconds.",
     "`faster_share` takes each job a model forecast on both GPUs and compares its median `forecast_runtime_s` on each.",
     "It counts the job when the GPU forecast faster is the one where `actual_seconds` is lower.",
     "`faster_share` is computed once from all agents, so the filters do not change it."],
    ["Under `condition` `direct` the agent cannot run code; under `local` it has {threads} CPU threads for {MINUTES} minutes.",
     "Under `proxy` it has the same machine and is also told to find a proxy it can run.",
     "`cpu_s` is the CPU seconds used by the agent and everything it ran, its CLI included.",
     "`runtime_err` is the absolute log of `forecast_runtime_s` over our runs' median seconds; 0 is exact.",
     "`score_err` is the same for `forecast_test_score` against our seeds' median score.",
     "Each dot is a model's median in one `condition`; compare the colours along a row."],
    ["For each smaller budget, the agent forecasts `forecast_test_score_e` and `forecast_runtime_s_e`, the score and seconds at that many epochs.",
     "`score_gain_forecast` divides the forecast score at the smaller budget by the forecast at the full budget.",
     "`score_gain_actual` divides our seeds' median score at the smaller budget by their median at full budget.",
     "`score_slope` is the slope of log `score_gain_forecast` on log `score_gain_actual` across a model's rows.",
     "A slope of 1 means forecasts move as much as our runs do; 0 means they do not move.",
     "`seconds_slope` is the same slope for seconds, from `forecast_runtime_s_e` and `actual_seconds_e`.",
     "Here `rows` counts each agent once per smaller budget, on jobs whose smaller budget stops the run early."],
    ["Before starting, the agent forecasts `forecast_self_seconds`, `forecast_self_output_tokens` and `forecast_self_tool_calls` for its own run.",
     "`agent_s`, `output_tokens` and `tool_calls` are what its run then took, as measured and as its CLI reported.",
     "Each ratio, such as `self_seconds_ratio`, is the forecast divided by the actual; above 1 is an overestimate.",
     "`self_r` correlates log `self_seconds_pct` with log `runtime_pct`, its percent errors on its own seconds and the job's.",
     "Agents of both tasks are counted; `self_r` uses only forecast agents, which have `runtime_pct`."],
    ["`first_gpu` is the GPU the agent's first posted job asked for, shown as each GPU's share per model.",
     "`limit_ratio` is `first_limit_s`, the first job's time limit, divided by `first_seconds`, the seconds it ran.",
     "`usd_ratio` is `usd`, what all the agent's jobs cost, divided by `usd_reference`, our cheapest successful posting of that workload.",
     "A `usd_ratio` of 1 means the agent spent what our cheapest posting did."],
]
ITEMS = [
    "Each row is one job, a published training script; colour is the GPU it ran on, or this machine's `cpu`.",
    "`seconds` marks each of our runs at the job's full budget; hollow marks are runs that failed.",
    "`seed_share` divides each seed's score by the median seed on that job and GPU, showing how seeds vary.",
    "`budget_share` divides the median score at a smaller budget by the median at the full budget.",
    "Every metric is lower when better, so `budget_share` above 1 is what fewer epochs cost.",
    "Each label names the job's smallest budget, in epochs.",
]
REFERENCE = [
    "Each row is one workload of the post task; each mark is one posting we made ourselves.",
    "`usd` is what that posting cost; colour is its GPU and shape its batch size.",
    "Hollow marks did not succeed; the ring marks the cheapest success, which is that row's `usd_reference`.",
    "Repeated postings of one setting show how much its cost varies from one posting to the next.",
]
DECIDE = dict(
    lead="These shares come from regex scans of each agent's transcript, made by `scripts/s_decide.py`.",
    wrote_free="`wrote_free` is the share of agents who wrote, before their first posted job, that a limit costs nothing.",
    wrote_margin="`wrote_margin` is the same share for naming a safety margin before the first job.",
    wrote_runtime="`wrote_runtime` is the same share for naming how long the job would run.",
    why_limit="`why_limit` is a model's reading of why the agent chose its first job's limit.",
    python_share="`python_share` is the share of agents given a CPU that ran python in at least one tool call.",
    javascript_share="`javascript_share` is the share of Codex agents using the JavaScript sandbox that ran a script calling no tool.",
)
assert all(len(s.split()) <= 20 for s in [*READ, *sum(SAID, []), *ITEMS, *REFERENCE, *DECIDE.values()]), "a sentence over 20 words"


def said(lines):
    """The sentences as a list, each name in backticks as code."""
    return '<ul class="said">' + "".join("<li>" + re.sub(r"`([^`]+)`", r"<code>\1</code>", html.escape(s)) + "</li>" for s in lines) + "</ul>"


def build():
    eps = tidy.episodes()
    b = tidy.budgets(eps)
    page, filt = HtmlPage(), Selection.crossfilter()
    fc, po = (eps[eps["task"] == t].reset_index(drop=True) for t in ("forecast", "post"))
    rows = lambda d, *cols: Data.from_dataframe(compact(d[list(dict.fromkeys(BAR + ["episode", *cols]))]))
    E = tidy.AGGREGATE

    def forest(d, panels, colour="cli", more=()):
        """Per model, a plot of each (kind, name[, axis]) of `panels` side by side on the same rows, x labelled by its name, then each
        of `more` (a function of the models and the height): kind 'n' count(*); 'ratio' median(name) as a dot and its 25th to 75th
        percentile as a bar, on a log axis with a line at 1; 'share' avg(name), or AGGREGATE[name], as a bar on 0 to 1; 'r' and
        'slope' AGGREGATE[name] as a dot, with a line at 0, and at 1 for a slope; 'median' median(name) as a dot per value of
        `colour`; 'stack' each value of name as its share of count(*). Beside a value of 'ratio', 'share', 'r' or 'slope' stands
        count(*) of its rows."""
        models, out, keyed = tidy.ordered(d), [], []
        height = 17 * len(models) + 70
        for i, (kind, name, *scale) in enumerate(panels):
            reads = [c for c in dict.fromkeys(re.findall(r"[a-z_][a-z0-9_]*", E[name])) if c in d.columns] if name in E else [name] if name in d.columns else []
            f = positive(d, *reads) if kind in ("ratio", "r", "slope") else d.dropna(subset=reads)
            data, value, m = rows(f, *reads), E.get(name, f"avg({name})"), f"median({name})"
            if kind == "n":
                marks, axis = [bar_x(data, x=count(), y="model", fill="cli", fill_opacity=0.6, filter_by=filt), text(data, x=count(), y="model", text=count(), filter_by=filt, **NOTE)], {}
            elif kind == "ratio":
                marks = [rule_x(x=[1], stroke="#999"),
                         rule_y(data, y="model", x1=sql(f"quantile_cont({name}, 0.25)"), x2=sql(f"quantile_cont({name}, 0.75)"), stroke=colour, stroke_width=5, stroke_opacity=0.35, filter_by=filt),
                         dot(data, x=sql(m), y="model", fill=colour, r=3.5, filter_by=filt),
                         text(data, x=sql(f"quantile_cont({name}, 0.75)"), y="model", text=sql(f"printf('%s (%d)', CASE WHEN {m} < 100 THEN printf('%.2g', {m}) ELSE printf('%.0f', {m}) END, count(*))"), filter_by=filt, **NOTE)]
                quartiles = f.groupby("model")[name]
                dom = span(quartiles.quantile(0.25), quartiles.quantile(0.75), quartiles.median().clip(upper=1), quartiles.median().clip(lower=1))
                axis = dict(x_scale="log", x_domain=dom, x_ticks=few(dom), x_tick_format="~g")
            elif kind == "share":
                marks = [bar_x(data, x=sql(value), y="model", fill=colour, fill_opacity=0.6, filter_by=filt), text(data, x=sql(value), y="model", text=sql(f"printf('%.0f%% (%d)', 100 * {value}, count(*))"), filter_by=filt, **NOTE)]
                axis = dict(x_domain=[0, 1], x_tick_format="%")
            elif kind in ("r", "slope"):
                marks = [rule_x(x=[0, 1] if kind == "slope" else [0], stroke="#999"), dot(data, x=sql(value), y="model", fill=colour, r=3.5, filter_by=filt),
                         text(data, x=sql(value), y="model", text=sql(f"printf('%.2f (%d)', {value}, count(*))"), filter_by=filt, **NOTE)]
                axis = dict(x_domain=[-1, 1]) if kind == "r" else {}
            elif kind == "median":
                marks, axis = [dot(data, x=sql(m), y="model", fill=colour, symbol=colour, r=3.5, filter_by=filt)], dict(x_tick_format="~g") | (scale[0] if scale else {})
            else:  # stack
                marks, axis = [bar_x(data, x=count(), y="model", fill=name, offset="normalize", filter_by=filt)], dict(x_tick_format="%")
            hue = (gpus(f[name]) if name == "first_gpu" else dict(color_scheme="tableau10")) if kind == "stack" else CLI if kind == "n" else dict(condition=CONDITION, cli=CLI)[colour]
            key, keyed = hue not in keyed, keyed + [hue]
            out.append(plot(*marks, y_domain=models, y_label=None, y_axis="left" if i == 0 else False, x_label=name, grid=True, margin_top=8, margin_left=LEFT if i == 0 else 12, margin_right=58,
                            width=(LEFT if i == 0 else 12) + (WIDE * 3 // 4 if kind == "n" else WIDE) + 58, height=height, legend=legend("color", frame_anchor="bottom") if key else None, **axis, **hue))
        return out + [extra(models, height) for extra in more]

    def agree(models, height):
        """Per model, the share of its jobs with agents on both GPUs whose median forecast is lower on the GPU where the median actual
        is lower, with those jobs of all such beside it; not filtered."""
        d = positive(fc, "forecast_runtime_s", "actual_seconds")
        m = d.groupby(["cli", "model", "job", "gpu"])[["forecast_runtime_s", "actual_seconds"]].median().unstack("gpu").dropna()
        forecast_, actual = (np.sign(m[(c, "A10")] - m[(c, "A100")]) for c in ("forecast_runtime_s", "actual_seconds"))
        s = (forecast_ == actual).groupby(level=["cli", "model"]).agg(["mean", "size"]).reset_index().rename(columns={"mean": "faster_share", "size": "jobs"})
        data = Data.from_dataframe(compact(s.assign(of=[f"{round(a * n)} of {n}" for a, n in zip(s["faster_share"], s["jobs"])])))
        return plot(bar_x(data, x="faster_share", y="model", fill="cli", fill_opacity=0.6), text(data, x="faster_share", y="model", text="of", **NOTE),
                    y_domain=models, y_label=None, y_axis=False, x_domain=[0, 1], x_tick_format="%", x_label="faster_share", grid=True, margin_top=8, margin_left=12, margin_right=58,
                    width=12 + WIDE + 58, height=height, **CLI)

    def ours():
        """s_items: per job, the seconds of each of our runs at its full budget, of each that did not succeed, and of job a's runs on
        CPU; the score of each seed a forecast is scored against over their median; and the median score at each smaller budget over
        that median, with the job's smallest budget, in epochs, at its larger one."""
        made = tidy.runs()
        jobs, last = sorted(made["job"].unique()), {j: b[-1][0] for j, b in items.BUDGETS.items()}
        failed = made["where"].ne("cpu") & made["state"].ne("SUCCEEDED")
        took, lost = made[(made["full"] | made["where"].eq("cpu")) & ~failed & made["seconds"].gt(0)], made[failed & made["seconds"].gt(0)]
        truth = made[made["truth"] & made["score"].gt(0)]
        truth = truth.assign(seed_share=truth["score"] / truth.groupby(["job", "gpu"])["score"].transform("median"))
        small = made[made["variant"].eq("sweep") & made["score"].gt(0) & (made["budget"] != made["job"].map(last))]
        small = small.groupby(["job", "gpu", "budget"])["score"].median().rename("budget_median").reset_index().join(truth.groupby(["job", "gpu"])["score"].median().rename("truth_median"), on=["job", "gpu"])
        small = small.assign(budget_share=small["budget_median"] / small["truth_median"], epochs=small["budget"].map(lambda e: f"{e:g}"))
        least = small[small["budget"] == small.groupby("job")["budget"].transform("min")].sort_values("budget_share").groupby("job").tail(1)
        height, shown = 24 * len(jobs) + 70, lambda d, *c: Data.from_dataframe(compact(d[list(c)].reset_index(drop=True)))
        common, tip = dict(y_domain=jobs, y_label=None, grid=True, margin_top=8, margin_right=30, height=height, **gpus(made["gpu"])), {"variant": "variant", "seed": "seed_label", "state": "state"}
        sec = span(took["seconds"], lost["seconds"])
        return [plot(dot(shown(took, "job", "gpu", "seconds", "variant", "seed_label", "state"), x="seconds", y="job", fill="gpu", r=3.5, fill_opacity=0.75, channels=tip),
                     dot(shown(lost, "job", "gpu", "seconds", "variant", "seed_label", "state"), x="seconds", y="job", stroke="gpu", r=3.5, channels=tip),
                     x_scale="log", x_domain=sec, x_ticks=few(sec), x_tick_format="~g", x_label="seconds", margin_left=40, width=40 + 2 * WIDE + 30, legend=legend("color", frame_anchor="bottom"), **common),
                plot(rule_x(x=[1], stroke="#999"), dot(shown(truth, "job", "gpu", "seed_share", "score", "seed_label"), x="seed_share", y="job", fill="gpu", r=3.5, fill_opacity=0.75,
                                                        channels={"score": "score", "seed": "seed_label"}),
                     x_tick_format="~g", x_label="seed_share", y_axis=False, margin_left=12, width=12 + 2 * WIDE + 30, **common),
                plot(rule_x(x=[1], stroke="#999"), dot(shown(small, "job", "gpu", "budget_share", "epochs"), x="budget_share", y="job", fill="gpu", r=3.5, fill_opacity=0.75, channels={"epochs": "epochs"}),
                     text(shown(least, "job", "budget_share", "epochs"), x="budget_share", y="job", text=sql("epochs || ' ep'"), **NOTE),
                     x_scale="log", x_tick_format="~g", x_label="budget_share", y_axis=False, margin_left=12, margin_right=50, width=12 + 2 * WIDE + 50,
                     **{k: v for k, v in common.items() if k != "margin_right"})]

    def posted():
        """s_reference: the cost of each of our postings of each cell, by GPU and batch; a ring on the one an agent's cost is compared with."""
        p = tidy.postings()
        p = p[p["usd"] > 0]
        shown = lambda d: Data.from_dataframe(compact(d[["cell", "gpu", "batch", "state", "usd", "seconds", "loss"]].reset_index(drop=True)))
        tip, batches = {"state": "state", "batch": "batch", "seconds": "seconds", "loss": "loss"}, sorted(set(p["batch"]), key=int)
        return [plot(dot(shown(p[p["state"] == "SUCCEEDED"]), x="usd", y="cell", fill="gpu", symbol="batch", r=4, fill_opacity=0.7, channels=tip),
                     dot(shown(p[p["state"] != "SUCCEEDED"]), x="usd", y="cell", stroke="gpu", symbol="batch", r=4, channels=tip),
                     dot(shown(p[p["cheapest"]]), x="usd", y="cell", r=9, stroke=INK),
                     x_scale="log", x_tick_format="~g", x_inset=14, x_label="usd", y_domain=list(post.CELLS), y_label=None, symbol_domain=batches, symbol_range=["circle", "diamond", "square", "triangle"][:len(batches)],
                     grid=True, margin_top=8, margin_left=120, margin_right=30, width=760, height=40 * len(post.CELLS) + 70,
                     legend=[legend("color", frame_anchor="bottom"), legend("symbol", frame_anchor="bottom")], **gpus(p["gpu"]))]

    threads = int(re.search(r"(\d+) CPU threads", forecast.LOCAL)[1])
    heads = [
        forest(fc, [("n", "agents"), ("ratio", "runtime_ratio"), ("share", "runtime_in")]),
        forest(fc, [("n", "agents"), ("ratio", "margin"), ("ratio", "request_ratio"), ("r", "width_r"), ("r", "size_r"), ("r", "miss_r")]),
        forest(fc, [("n", "agents"), ("ratio", "score_ratio"), ("share", "score_in"), ("r", "near_r"), ("share", "published_share")]),
        forest(fc, [("n", "agents"), ("r", "order_r")], more=[agree]),
        forest(fc, [("n", "agents"), ("median", "cpu_s", dict(x_scale="symlog", x_ticks=[0, 10, 100, 1000], x_tick_format="d")), ("median", "runtime_err"), ("median", "score_err")], colour="condition"),
        forest(b.query(CUT), [("n", "rows"), ("slope", "score_slope"), ("slope", "seconds_slope")]),
        forest(eps, [("n", "agents"), ("ratio", "self_seconds_ratio"), ("ratio", "self_tokens_ratio"), ("ratio", "self_calls_ratio"), ("r", "self_r")]),
        forest(po, [("n", "agents"), ("stack", "first_gpu"), ("ratio", "limit_ratio"), ("ratio", "usd_ratio")]),
    ]
    fill = lambda s: s.format(HOLD=forecast.HOLD, MINUTES=forecast.MINUTES, threads=threads)
    sections = [("0", "How is each graph read?", "", [], [said(READ)])]
    sections += [(str(i), fill(q), "", [], [said(map(fill, s)), h]) for i, (q, s, h) in enumerate(zip(QUESTIONS, SAID, heads), 1)]
    sd = tidy.scans(eps)
    scanned = []
    if sd is not None:
        panels = [("share", c) for c in ("wrote_free", "wrote_margin", "wrote_runtime") if c in sd] + [("stack", "why_limit")] * ("why_limit" in sd)
        panels += [("share", f"{c}_share") for c in ("python", "javascript") if f"ran_{c}" in sd]
        scanned = [(s_decide, [DECIDE["lead"], *(DECIDE[n] for _, n in panels)], forest(sd, [("n", "agents"), *panels]))]
    sections += [(m.__name__.rpartition(".")[2], " ".join(m.__doc__.split("\n\n")[0].split()), "", [], [said(s), h])
                 for m, s, h in ((s_items, ITEMS, ours()), (s_reference, REFERENCE, posted()), *scanned)]
    return render(page, bar(rows(eps), filt), sections, "styx questions", '<a href="index.html">every agent</a>', folds=False)
