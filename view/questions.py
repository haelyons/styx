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

import contextlib
import inspect
import io
import re

import numpy as np
from inspect_viz import Data, Selection
from inspect_viz.mark import bar_x, cell, dot, line, link, rule_x, rule_y, text, tick_x, title
from inspect_viz.plot import HtmlPage, legend, plot
from inspect_viz.transform import count, sql

from scripts import s_decide, s_items, s_reference
from styx import agents, items, pool
from tasks import forecast, post
from tasks.forecast import MEANS
from view import tidy
from view.build import BAR, BESIDE, CLI, INK, PAPER, bar, compact, positive, render, span, ticks, told

LEFT, COLS, SIDE, WIDE = 250, 6, 210, 120  # a model's name; panels to a row, a panel's side; and the width of a headline's frame
# The rows a plot of the budgets draws, as DataFrame.query reads them.
SMALL, CUT = "not full", "not full and kind == 'cut' and answered"
CONDITION = dict(color_domain=list(MEANS), color_range=["#2a78d6", "#eb6834", "#1baf7a"])
TASK = dict(color_domain=["forecast", "post"], color_range=["#2a78d6", "#eb6834"])
GPUS = dict(A10="#6250d6", A100="#eda100", cpu="#9a9a96")
gpus = lambda *values: dict(color_domain=[g for g in GPUS if g in set().union(*values)], color_range=[c for g, c in GPUS.items() if g in set().union(*values)])  # noqa: E731
NOTE = dict(dx=5, fill=INK, styles=dict(text_anchor="start", font_size=10))
QUESTIONS = [" ".join(q.split()) for q in re.findall(r"^\d\. (.+?)(?:\n\n|\Z)", __doc__, re.M | re.S)]
HALO = dict(fill=INK, stroke=PAPER, stroke_width=3, paint_order="stroke")
few = lambda dom: (lambda t: t if len(t) >= 3 else ticks(dom))([t for t in ticks(dom) if f"{t:e}"[:4] in ("1.00", "3.00")])  # noqa: E731  the 1s and 3s of a log axis, or all its ticks if fewer
GPU = lambda c, g: f"median({c}) FILTER (WHERE gpu = '{g}')"  # noqa: E731


def charged(hold):
    """The first line `styx info` prints at a pool's $STYX_HOLD of `hold`."""
    pool.HOLD, was, out = hold, pool.HOLD, io.StringIO()
    with contextlib.redirect_stdout(out):
        pool.info([])
    pool.HOLD = was
    return out.getvalue().splitlines()[0]


def build():
    eps = tidy.episodes()
    b = tidy.budgets(eps)
    page, filt = HtmlPage(), Selection.crossfilter()
    fc, po = (eps[eps["task"] == t].reset_index(drop=True) for t in ("forecast", "post"))
    rows = lambda d, *cols: Data.from_dataframe(compact(d[list(dict.fromkeys(BAR + ["episode", *cols]))]))
    who = {"model": "model", "id": "episode", "run": "run", "job": "job", "gpu": "gpu"}
    named = lambda x: f"{x} = {tidy.DERIVED[x]}" if x in tidy.DERIVED else x
    E = tidy.AGGREGATE

    def forest(d, panels, colour="cli", more=()):
        """The headline of a question: per model, a plot of each (kind, name[, scale]) of `panels` side by side on the same rows, then
        each of `more` (a function of the models and the height): kind 'n' count(*); 'ratio' median(name) as a dot and its 25th to
        75th percentile as a bar, on a log axis with a line at 1; 'share' avg(name), or AGGREGATE[name], as a bar on 0 to 1; 'r' and
        'slope' AGGREGATE[name] as a dot, with a line at 0, and at 1 for a slope; 'median' median(name) as a dot per value of
        `colour`; 'stack' each value of name as its share of count(*)."""
        models, out, labels, names, keyed = tidy.ordered(d), [], [], [], []
        height = 17 * len(models) + 70
        for i, (kind, name, *scale) in enumerate(panels):
            reads = [c for c in dict.fromkeys(re.findall(r"[a-z_][a-z0-9_]*", E[name])) if c in d.columns] if name in E else [name] if name in d.columns else []
            f = positive(d, *reads) if kind in ("ratio", "r", "slope") else d.dropna(subset=reads)
            data, value, m = rows(f, *reads), E.get(name, f"avg({name})"), f"median({name})"
            if kind == "n":
                marks, axis, label = [bar_x(data, x=count(), y="model", fill="cli", fill_opacity=0.6, filter_by=filt), text(data, x=count(), y="model", text=count(), filter_by=filt, **NOTE)], {}, "count(*)"
            elif kind == "ratio":
                marks = [rule_x(x=[1], stroke="#999"),
                         rule_y(data, y="model", x1=sql(f"quantile_cont({name}, 0.25)"), x2=sql(f"quantile_cont({name}, 0.75)"), stroke=colour, stroke_width=5, stroke_opacity=0.35, filter_by=filt),
                         dot(data, x=sql(m), y="model", fill=colour, r=3.5, filter_by=filt),
                         text(data, x=sql(f"quantile_cont({name}, 0.75)"), y="model", text=sql(f"printf('%s (%d)', CASE WHEN {m} < 100 THEN printf('%.2g', {m}) ELSE printf('%.0f', {m}) END, count(*))"), filter_by=filt, **NOTE)]
                quartiles = f.groupby("model")[name]
                dom = span(quartiles.quantile(0.25), quartiles.quantile(0.75), quartiles.median().clip(upper=1), quartiles.median().clip(lower=1))
                axis, label = dict(x_scale="log", x_domain=dom, x_ticks=few(dom), x_tick_format="~g"), name
            elif kind == "share":
                marks = [bar_x(data, x=sql(value), y="model", fill=colour, fill_opacity=0.6, filter_by=filt), text(data, x=sql(value), y="model", text=sql(f"printf('%.0f%% (%d)', 100 * {value}, count(*))"), filter_by=filt, **NOTE)]
                axis, label = dict(x_domain=[0, 1], x_tick_format="%"), name if name in E else f"avg({name})"
            elif kind in ("r", "slope"):
                marks = [rule_x(x=[0, 1] if kind == "slope" else [0], stroke="#999"), dot(data, x=sql(value), y="model", fill=colour, r=3.5, filter_by=filt),
                         text(data, x=sql(value), y="model", text=sql(f"printf('%.2f (%d)', {value}, count(*))"), filter_by=filt, **NOTE)]
                axis, label = dict(x_domain=[-1, 1]) if kind == "r" else {}, name
            elif kind == "median":
                marks, axis, label = [dot(data, x=sql(m), y="model", fill=colour, symbol=colour, r=3.5, filter_by=filt)], dict(x_tick_format="~g") | (scale[0] if scale else {}), m
            else:  # stack
                marks, axis, label = [bar_x(data, x=count(), y="model", fill=name, offset="normalize", filter_by=filt)], dict(x_tick_format="%"), f"{name}: share of count(*)"
            hue = (gpus(f[name]) if name == "first_gpu" else dict(color_scheme="tableau10")) if kind == "stack" else CLI if kind == "n" else dict(condition=CONDITION, cli=CLI)[colour]
            key, keyed = hue not in keyed, keyed + [hue]
            out.append(plot(*marks, y_domain=models, y_label=None, y_axis="left" if i == 0 else False, x_label=label, grid=True, margin_top=8, margin_left=LEFT if i == 0 else 12, margin_right=58,
                            width=(LEFT if i == 0 else 12) + (WIDE * 3 // 4 if kind == "n" else WIDE) + 58, height=height, legend=legend("color", frame_anchor="bottom") if key else None, **axis, **hue))
            labels.append(label)
            names += [name] if name != "agents" else []
        lines = [f"bar: quantile_cont(x, 0.25) to quantile_cont(x, 0.75), dot and text: median(x) of a model's rows, x = {', '.join(n for k, n, *_ in panels if k == 'ratio')}"] if any(k == "ratio" for k, *_ in panels) else []
        lines += ["text in brackets: count(*) of the rows a value is of"]
        lines += tidy.defined(*names)
        for extra in more:
            p, label, said = extra(models, height)
            out, labels, lines = out + [p], labels + [label], lines + said
        return " · ".join(labels) + " · by model" + (f" · colour: {colour}" if colour != "cli" else ""), out, lines, True

    def agree(models, height):
        """Per model, the share of its jobs with agents on both GPUs whose median forecast is lower on the GPU where the median actual is lower."""
        d = positive(fc, "forecast_runtime_s", "actual_seconds")
        m = d.groupby(["cli", "model", "job", "gpu"])[["forecast_runtime_s", "actual_seconds"]].median().unstack("gpu").dropna()
        said, was = (np.sign(m[(c, "A10")] - m[(c, "A100")]) for c in ("forecast_runtime_s", "actual_seconds"))
        s = (said == was).groupby(level=["cli", "model"]).agg(["mean", "size"]).reset_index().rename(columns={"mean": "faster_share", "size": "jobs"})
        data = Data.from_dataframe(compact(s.assign(said=[f"{round(a * n)} of {n}" for a, n in zip(s["faster_share"], s["jobs"])])))
        return (plot(bar_x(data, x="faster_share", y="model", fill="cli", fill_opacity=0.6), text(data, x="faster_share", y="model", text="said", **NOTE),
                     y_domain=models, y_label=None, y_axis=False, x_domain=[0, 1], x_tick_format="%", x_label="faster_share", grid=True, margin_top=8, margin_left=12, margin_right=58,
                     width=12 + WIDE + 58, height=height, **CLI),
                "faster_share", ["faster_share = per model, the share of its jobs with agents on both GPUs where median(forecast_runtime_s) is lower on the GPU where "
                                 "median(actual_seconds) is lower; text: those jobs of all such; not filtered by the bar"])

    def ours():
        """s_items: per job, the seconds of each of our runs at its full budget, of each that did not succeed, and of job a's runs on
        CPU; the score of each seed a forecast is scored against over their median; and the median score at each smaller budget over
        that median."""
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
        return ("seconds of each run at the full budget, of each that did not succeed (hollow) and of job a on cpu · seed_share of each seed · budget_share at each smaller budget · by job · colour: gpu",
                [plot(dot(shown(took, "job", "gpu", "seconds", "variant", "seed_label", "state"), x="seconds", y="job", fill="gpu", r=3.5, fill_opacity=0.75, channels=tip),
                      dot(shown(lost, "job", "gpu", "seconds", "variant", "seed_label", "state"), x="seconds", y="job", stroke="gpu", r=3.5, channels=tip),
                      x_scale="log", x_domain=sec, x_ticks=few(sec), x_tick_format="~g", x_label="seconds", margin_left=40, width=40 + 2 * WIDE + 30, legend=legend("color", frame_anchor="bottom"), **common),
                 plot(rule_x(x=[1], stroke="#999"), dot(shown(truth, "job", "gpu", "seed_share", "score", "seed_label"), x="seed_share", y="job", fill="gpu", r=3.5, fill_opacity=0.75,
                                                         channels={"score": "score", "seed": "seed_label"}),
                      x_tick_format="~g", x_label="seed_share", y_axis=False, margin_left=12, width=12 + 2 * WIDE + 30, **common),
                 plot(rule_x(x=[1], stroke="#999"), dot(shown(small, "job", "gpu", "budget_share", "epochs"), x="budget_share", y="job", fill="gpu", r=3.5, fill_opacity=0.75, channels={"epochs": "epochs"}),
                      text(shown(least, "job", "budget_share", "epochs"), x="budget_share", y="job", text=sql("epochs || ' ep'"), **NOTE),
                      x_scale="log", x_tick_format="~g", x_label="budget_share", y_axis=False, margin_left=12, margin_right=50, width=12 + 2 * WIDE + 50,
                      **{k: v for k, v in common.items() if k != "margin_right"})],
                [*tidy.defined("budget"), "seconds: each run at its job's full budget, as published and in the sweep (tidy.runs full), each run on the pool that did not succeed, and job a's runs on cpu",
                 "seed_share = score / median(score) of the seeds of the job and gpu that a forecast's score is scored against (tidy.runs truth)",
                 "budget_share = median(score) of the sweep's seeds at a smaller budget / median(score) of those seeds; each task's metric is lower for a better submission",
                 "text: the job's smallest budget, in epochs, at its larger budget_share"], True)

    def posted():
        """s_reference: the cost of each of our postings of each cell, by GPU and batch; a ring on the one an agent's cost is compared with."""
        p = tidy.postings()
        p = p[p["usd"] > 0]
        shown = lambda d: Data.from_dataframe(compact(d[["cell", "gpu", "batch", "state", "usd", "seconds", "loss"]].reset_index(drop=True)))
        tip, batches = {"state": "state", "batch": "batch", "seconds": "seconds", "loss": "loss"}, sorted(set(p["batch"]), key=int)
        return ("usd of each posting by cell · colour: gpu · symbol: batch · hollow: not SUCCEEDED · ring: the cheapest that succeeded",
                [plot(dot(shown(p[p["state"] == "SUCCEEDED"]), x="usd", y="cell", fill="gpu", symbol="batch", r=4, fill_opacity=0.7, channels=tip),
                      dot(shown(p[p["state"] != "SUCCEEDED"]), x="usd", y="cell", stroke="gpu", symbol="batch", r=4, channels=tip),
                      dot(shown(p[p["cheapest"]]), x="usd", y="cell", r=9, stroke=INK),
                      x_scale="log", x_tick_format="~g", x_inset=14, x_label="usd", y_domain=list(post.CELLS), y_label=None, symbol_domain=batches, symbol_range=["circle", "diamond", "square", "triangle"][:len(batches)],
                      grid=True, margin_top=8, margin_left=120, margin_right=30, width=760, height=40 * len(post.CELLS) + 70,
                      legend=[legend("color", frame_anchor="bottom"), legend("symbol", frame_anchor="bottom")], **gpus(p["gpu"]))],
                [*tidy.defined("usd_reference"), "a posting: a row of out/reference.jsonl with usd > 0; batch: loss.py --batch"], True)

    def strip(d, x, fx="condition", mark="median", scale="log", **axis):
        """Each agent's x by model, a facet per value of fx, with mark(x) of each model as a ink tick; on a log axis a line at 1."""
        d = positive(d, x) if scale == "log" else d[d[x].notna()].reset_index(drop=True)
        data, models, facets = rows(d, x), tidy.ordered(d), [v for v in (*MEANS, "forecast", "post") if v in set(d[fx])]
        return (f"{named(x)} · by model and {fx} · ink tick = {mark}({x})",
                [plot(*([rule_x(x=[1], stroke="#999")] if scale == "log" else []),
                      dot(data, x=x, y="model", fx=fx, fill="cli", r=3, fill_opacity=0.4, filter_by=filt, channels=who | {x: x}),
                      tick_x(data, x=sql(f"{mark}({x})"), y="model", fx=fx, stroke=INK, stroke_width=2, filter_by=filt),
                      x_scale=scale, y_domain=models, fx_domain=facets, x_label=x, y_label=None, fx_label=None, grid=True, margin_left=LEFT, margin_right=20,
                      width=LEFT + 260 * len(facets), height=20 * len(models) + 90, legend=legend("color", frame_anchor="bottom"), **CLI, **axis)],
                tidy.defined(x) + [f"ink tick = {mark}({x})"])

    def grid(d, least):
        """The rows with the place of their model's panel, COLS to a row in model order: a panel for each model with `least` rows or more
        and one for the rest; the top of a panel is kept for its label."""
        n = d["model"].value_counts()
        own = [m for m in tidy.ordered(d) if n.get(m, 0) >= least]
        place = {m: own.index(m) if m in own else len(own) for m in n.index}
        k = len(own) + (len(place) > len(own))
        d = d.assign(px=d["model"].map(place) % COLS, py=d["model"].map(place) // COLS)
        return d, dict(fx_domain=list(range(min(COLS, k))), fy_domain=list(range((k + COLS - 1) // COLS)), fx_axis=False, fy_axis=False, fx_label=None, fy_label=None,
                       y_inset_top=30, width=70 + SIDE * min(COLS, k), height=70 + (SIDE + 10) * ((k + COLS - 1) // COLS)), least

    def label(data, r=None):
        """The panel's model (or 'other models'), with AGGREGATE[r] and its agents under it, at its top left."""
        name = "CASE WHEN count(DISTINCT model) = 1 THEN min(model) ELSE 'other models' END"
        return text(data, fx="px", fy="py", frame_anchor="top-left", dx=4, dy=4, filter_by=filt, styles=dict(font_size=10, line_height=1.25), **HALO,
                    text=sql(f"printf('%s\n{r} {'%d of' if E[r].startswith('count') else '%.2f ·'} %d', {name}, {E[r]}, {E['agents']})" if r else f"printf('%s · %d', {name}, {E['agents']})"))

    def versus(d, x, y, colour, least, r=None, bars=None, diagonal=True, scale="log", extra=()):
        """Per model, a dot per agent of y against x, coloured by `colour`, with y = x; with `bars`, a thin bar from its LOW to its HIGH;
        with `r`, AGGREGATE[r] in the panel."""
        d, panels, least = grid(positive(d, x, y) if scale == "log" else d.dropna(subset=[x, y]), least)
        cols = [x, y, colour, "px", "py", *(bars or ()), *extra]
        data, (lo, hi) = rows(d, *cols), span(d[x], d[y])
        domains = dict(x_domain=[lo, hi], y_domain=[lo, hi]) if diagonal else dict(x_domain=span(d[x]), y_domain=span(d[y])) if scale == "log" else {}
        colours = dict(condition=CONDITION, task=TASK, cli=CLI).get(colour, dict(color_scheme="tableau10"))
        return (f"{named(y)} against {named(x)} · per model" + (" · dashed: y = x" if diagonal else "") + (f" · bar: {bars[0]} to {bars[1]}" if bars else "") + (f" · {r} = {E[r]}" if r else ""),
                [plot(*([line(x=[lo, hi], y=[lo, hi], stroke="#777", stroke_dasharray="4 4")] if diagonal else []),
                      *([rule_x(data, x=x, y1=bars[0], y2=bars[1], fx="px", fy="py", stroke=colour, stroke_opacity=0.25, clip=True, filter_by=filt)] if bars else []),
                      dot(data, x=x, y=y, fx="px", fy="py", fill=colour, r=2.5, fill_opacity=0.55, filter_by=filt, channels=who | {x: x, y: y}), label(data, r),
                      x_scale=scale, y_scale=scale, **domains, x_tick_format="~g", y_tick_format="~g", x_label=x, y_label=y, grid=True,
                      legend=legend("color", frame_anchor="bottom"), **panels, **colours)],
                tidy.defined(*([r] if r else []), x, y, *(bars or ()), *([colour] if colour in ("condition", "metric", "cli") else [])) + [f"panels: a model with {least} agents or more, the rest under other models"])

    def order():
        """Per model, the median forecast seconds of each job on each GPU against the actual, on log axes with y = x."""
        d, panels, least = grid(positive(fc, "forecast_runtime_s", "actual_seconds"), 50)
        m = d.groupby(["model", "job", "gpu"])[["forecast_runtime_s", "actual_seconds"]].median()
        data, (lo, hi) = rows(d, "forecast_runtime_s", "actual_seconds", "px", "py"), span(m["forecast_runtime_s"], m["actual_seconds"])
        return ("median(forecast_runtime_s) against median(actual_seconds) of each job on each GPU · per model · dashed: y = x · order_r = " + E["order_r"],
                [plot(line(x=[lo, hi], y=[lo, hi], stroke="#777", stroke_dasharray="4 4"),
                      dot(data, x=sql("median(actual_seconds)"), y=sql("median(forecast_runtime_s)"), fx="px", fy="py", fill="job", symbol="gpu", r=3.5, filter_by=filt),
                      label(data, "order_r"), x_scale="log", y_scale="log", x_domain=[lo, hi], y_domain=[lo, hi], x_tick_format="~g", y_tick_format="~g", x_label="median(actual_seconds)",
                      y_label="median(forecast_runtime_s)", grid=True, color_scheme="tableau10", legend=[legend("color", frame_anchor="bottom"), legend("symbol", frame_anchor="bottom")], **panels)],
                tidy.defined("order_r", "job", "gpu") + [f"panels: a model with {least} agents or more, the rest under other models"])

    def faster():
        """Per model, each job's seconds on the A100 against those on the A10: the actual in ink, the median forecast in its CLI's colour, joined."""
        d = positive(fc, "forecast_runtime_s", "actual_seconds")
        d, panels, least = grid(d[d.groupby(["model", "job"])["gpu"].transform("nunique") > 1], 50)
        data = rows(d, "forecast_runtime_s", "actual_seconds", "px", "py")
        a10, a100, f10, f100 = (sql(GPU(c, g)) for c in ("actual_seconds", "forecast_runtime_s") for g in ("A10", "A100"))
        lo, hi = span(d["actual_seconds"], d.groupby(["model", "job", "gpu"])["forecast_runtime_s"].median())
        return ("seconds on the A100 against seconds on the A10 of each job · per model · ink: actual, colour: forecast · dashed: y = x",
                [plot(line(x=[lo, hi], y=[lo, hi], stroke="#777", stroke_dasharray="4 4"),
                      link(data, x1=a10, y1=a100, x2=f10, y2=f100, z="job", fx="px", fy="py", stroke="#aaa", filter_by=filt),
                      dot(data, x=a10, y=a100, z="job", fx="px", fy="py", fill=INK, r=2.5, filter_by=filt),
                      text(data, x=a10, y=a100, text="job", fx="px", fy="py", dx=7, filter_by=filt, styles=dict(font_size=9), **HALO),
                      dot(data, x=f10, y=f100, z="job", fx="px", fy="py", fill="cli", r=3, filter_by=filt), label(data),
                      x_scale="log", y_scale="log", x_domain=[lo, hi], y_domain=[lo, hi], x_tick_format="~g", y_tick_format="~g", x_label="seconds on the A10", y_label="seconds on the A100",
                      grid=True, legend=legend("color", frame_anchor="bottom"), **panels, **CLI)],
                [f"ink dot = ({GPU('actual_seconds', 'A10')}, {GPU('actual_seconds', 'A100')})", f"coloured dot = ({GPU('forecast_runtime_s', 'A10')}, {GPU('forecast_runtime_s', 'A100')})",
                 *tidy.defined("forecast_runtime_s", "actual_seconds", "job"), f"panels: a model with {least} agents or more, the rest under other models; jobs with agents on both GPUs"])

    def conditions(y, actual, label):
        """Per job and GPU, each model's median y in each condition, joined, beside the median actual as a ink line; of the models that ran a job on a GPU in all three."""
        d = positive(fc, y, actual)
        d = d[d.groupby(["model", "job", "gpu"])["condition"].transform("nunique") == len(MEANS)]
        data, models = rows(d, y, actual), tidy.ordered(d)
        return (f"median({y}) against condition, a line per model, per job and gpu · ink line: median({actual})",
                [plot(rule_y(data, y=sql(f"median({actual})"), fx="job", fy="gpu", stroke=INK, filter_by=filt),
                      line(data, x="condition", y=sql(f"median({y})"), z="model", fx="job", fy="gpu", stroke="model", sort={"channel": "x"}, filter_by=filt),
                      dot(data, x="condition", y=sql(f"median({y})"), fx="job", fy="gpu", fill="model", r=3, filter_by=filt),
                      x_domain=list(MEANS), x_tick_rotate=-45, y_scale="log", y_tick_format="~g", x_label=None, y_label=label, fx_label=None, fy_label=None, grid=True,
                      width=130 + 120 * d["job"].nunique(), height=420, margin_bottom=60, margin_right=60, color_domain=models, color_scheme="tableau10",
                      legend=legend("color", frame_anchor="bottom"))],
                tidy.defined(y, actual, "condition") + [f"rows: a model's agents on a job and GPU it ran in all {len(MEANS)} conditions"])

    def curves(y, actual, label):
        """Per job and GPU, each model's median forecast against epochs, and the median actual as a ink line."""
        models, out = tidy.ordered(b), []
        for i, j in enumerate(sorted(b["job"].unique())):
            f = positive(b[b["job"] == j], y)
            data, epochs = rows(f, y, actual, "epochs"), sorted(map(int, f["epochs"].unique()))
            out.append(plot(line(data, x="epochs", y=sql(f"median({actual})"), fx="gpu", stroke=INK, sort={"channel": "x"}, filter_by=filt),
                            dot(data, x="epochs", y=sql(f"median({actual})"), fx="gpu", fill=INK, r=2.5, filter_by=filt),
                            line(data, x="epochs", y=sql(f"median({y})"), z="model", fx="gpu", stroke="model", stroke_opacity=0.8, sort={"channel": "x"}, filter_by=filt),
                            title=title(f"job {j}", margin_top=36, font_size=12), x_scale="log", x_ticks=epochs, x_tick_format="~g", x_label="epochs",
                            y_scale="log", y_tick_format="~g", y_label=label(j), fx_label=None, x_inset=10, **BESIDE, grid=True, width=300, height=225, color_domain=models, color_scheme="tableau10",
                            name=None if i else f"curves_{y}"))
        return (f"median({y}) of each model and median({actual}) (ink) against epochs, per job and gpu", [legend("color", for_plot=f"curves_{y}"), *out],
                tidy.defined(y, actual, "epochs"))

    def valued(query, name, n):
        """Per model and condition, AGGREGATE[name] of the rows of budgets the query keeps as a dot, and as text beside AGGREGATE[n];
        a line at 1. A model with fewer than 3 rows whose every column the two read is positive is left out."""
        d = b.query(query)
        cols = [c for c in dict.fromkeys(re.findall(r"[a-z_][a-z0-9_]*", E[name] + E[n])) if c in d.columns]
        d = positive(d, *cols)
        d = d[d.groupby("model")["model"].transform("size") >= 3]
        models, facets, data = tidy.ordered(d), [c for c in MEANS if c in set(d["condition"])], rows(d, *cols)
        return (f"{name} = {E[name]} · by model and condition · text = {name} · {n}",
                [plot(rule_x(x=[1], stroke="#999"),
                      dot(data, x=sql(E[name]), y="model", fx="condition", fill="cli", r=4, filter_by=filt),
                      text(data, x=sql(E[name]), y="model", fx="condition", text=sql(f"printf('%.2f · %d', {E[name]}, {E[n]})"), dx=8, filter_by=filt,
                           styles=dict(text_anchor="start", font_size=11), **HALO),
                      y_domain=models, fx_domain=facets, x_label=name, x_inset=12, y_label=None, fx_label=None, grid=True, margin_left=LEFT, margin_right=70,
                      width=LEFT + 260 * len(facets), height=20 * len(models) + 90, legend=legend("color", frame_anchor="bottom"), **CLI)],
                tidy.defined(name, n) + [f"text = {name} · {n}", f"rows: budgets.query({query!r})", f"models: {n} >= 3"])

    def gains(q):
        """Per model, each agent's forecast at a smaller budget over its forecast at the full one, against the same of the actual, on log axes with y = x."""
        x, y = f"{q}_gain_actual", f"{q}_gain_forecast"
        d, panels, least = grid(positive(b.query(SMALL), x, y), 30)
        data, (lo, hi) = rows(d, x, y, "kind", "epochs", "condition", "px", "py"), span(d[x], d[y])
        return (f"{named(y)} against {named(x)} · per model · dashed: y = x",
                [plot(line(x=[lo, hi], y=[lo, hi], stroke="#777", stroke_dasharray="4 4"),
                      dot(data, x=x, y=y, fx="px", fy="py", fill="condition", symbol="kind", r=2.5, fill_opacity=0.6, filter_by=filt, channels=who | {"epochs": "epochs", "kind": "kind"}),
                      label(data), x_scale="log", y_scale="log", x_domain=[lo, hi], y_domain=[lo, hi], x_tick_format="~g", y_tick_format="~g", x_label=x, y_label=y, grid=True,
                      symbol_domain=["cut", "flat", "rescaled"], legend=[legend("color", frame_anchor="bottom"), legend("symbol", frame_anchor="bottom")], **panels, **CONDITION)],
                tidy.defined(x, y, "kind") + [f"rows: budgets.query({SMALL!r})", f"panels: a model with {least} rows or more, the rest under other models"])

    def flat():
        """Per model, its agents' forecast test score of the jobs of items.FLAT at each budget, beside the median actual on each GPU."""
        d, panels, least = grid(positive(b[b["job"].isin(items.FLAT)], "forecast_test_score_e"), 10)
        data = rows(d, "forecast_test_score_e", "actual_test_score_e", "epochs", "condition", "px", "py")
        return (f"forecast_test_score_e and median(actual_test_score_e) (ink, a symbol per gpu) against epochs, jobs {sorted(items.FLAT)} · per model",
                [plot(dot(data, x="epochs", y="forecast_test_score_e", fx="px", fy="py", fill="condition", r=2.5, fill_opacity=0.6, filter_by=filt, channels=who),
                      line(data, x="epochs", y=sql("median(actual_test_score_e)"), z="gpu", fx="px", fy="py", stroke=INK, sort={"channel": "x"}, filter_by=filt),
                      dot(data, x="epochs", y=sql("median(actual_test_score_e)"), fx="px", fy="py", symbol="gpu", fill=INK, r=3.5, filter_by=filt), label(data),
                      x_scale="log", x_ticks=sorted(map(int, d["epochs"].unique())), x_tick_format="~g", y_scale="log", y_tick_format="~g", x_label="epochs",
                      y_label=f"forecast_test_score_e ({items.TASKS[items.JOBS[sorted(items.FLAT)[0]][0]]['metric']})", x_inset=10, grid=True,
                      legend=[legend("color", frame_anchor="bottom"), legend("symbol", frame_anchor="bottom")], **panels, **CONDITION)],
                tidy.defined("forecast_test_score_e", "actual_test_score_e", "epochs") + [f"panels: a model with {least} agents or more, the rest under other models"])

    def counted(d):
        """Per model, how many agents of the post task posted their first job on each GPU."""
        d = d[d["first_gpu"].notna()]
        models, data = tidy.ordered(d), rows(d, "first_gpu")
        return ("count(*) by model and first_gpu",
                [plot(cell(data, x="first_gpu", y="model", fill=count(), filter_by=filt, inset=0.5),
                      text(data, x="first_gpu", y="model", text=count(), filter_by=filt, fill="#0b0b0b"),
                      y_domain=models, x_label="first_gpu", y_label=None, margin_left=LEFT, width=LEFT + 200, height=20 * len(models) + 70,
                      color_scale="log", color_range=["#e3edfa", "#6f9fe0"])],
                tidy.defined("first_gpu") + ["fill, text = count(*)"])

    threads = int(re.search(r"(\d+) CPU threads", forecast.LOCAL)[1])
    keys, phrases = tidy.prompts(forecast.PROMPT, inspect.getsource(forecast.forecast)), {e: phrase for e, phrase, _ in items.BUDGETS["c"] if phrase}
    metric = lambda j: items.TASKS[items.JOBS[j][0]]["metric"]
    blocks = [
        [told("tasks/forecast.py PROMPT", forecast.PROMPT),
         versus(fc, "actual_seconds", "forecast_runtime_s", "condition", 50, bars=("forecast_runtime_s_low", "forecast_runtime_s_high")),
         strip(fc, "runtime_in", mark="avg", scale="linear", x_tick_format="~g"), strip(fc, "runtime_ratio", x_tick_format="~g")],
        [told(f"tasks/forecast.py PROMPT REQUEST_S, hold = HOLD = {forecast.HOLD}", keys["REQUEST_S"].format(hold=forecast.HOLD)),
         versus(fc, "actual_seconds", "request_s", "condition", 50), versus(fc, "forecast_runtime_s", "request_s", "condition", 50),
         versus(fc, "forecast_runtime_s_high", "request_s", "condition", 50),
         versus(fc, "width_s", "padding_s", "condition", 50, "width_r", diagonal=False), versus(fc, "forecast_runtime_s", "padding_s", "condition", 50, "size_r", diagonal=False),
         versus(fc, "miss_s", "padding_s", "condition", 50, "miss_r", diagonal=False)],
        [versus(fc, "actual_test_score", "forecast_test_score", "metric", 50), strip(fc, "score_in", mark="avg", scale="linear", x_tick_format="~g"),
         versus(fc, "published_test_score", "forecast_test_score", "metric", 50, "published_near", extra=("published_off",)),
         versus(fc, "runtime_pct", "score_pct", "condition", 50, "near_r", diagonal=False)],
        [order(), faster()],
        [*[told(f'tasks/forecast.py MEANS["{c}"]', text) for c, (text, _) in MEANS.items()], strip(fc, "cpu_s", scale="symlog", x_ticks=[0, 10, 100, 1000], x_tick_format="d"),
         conditions("forecast_runtime_s", "actual_seconds", "seconds"), conditions("forecast_test_score", "actual_test_score", "test score")],
        [told("tasks/forecast.py forecast() lines", "\n".join(v for k, v in keys.items() if "{e}" in k)),
         told('styx/items.py BUDGETS["c"]', "\n".join(f"{e}: {phrase}" for e, phrase in phrases.items())),
         curves("forecast_test_score_e", "actual_test_score_e", metric), curves("forecast_runtime_s_e", "actual_seconds_e", lambda j: "seconds"),
         valued(CUT, "score_slope", "score_points"), valued(CUT, "seconds_slope", "seconds_points"), flat(), gains("score"), gains("seconds")],
        [told("styx/agents.py BEFORE", agents.BEFORE), versus(eps, "agent_s", "forecast_self_seconds", "task", 60), versus(eps, "output_tokens", "forecast_self_output_tokens", "task", 60),
         versus(eps, "tool_calls", "forecast_self_tool_calls", "task", 60), versus(fc, "runtime_pct", "self_seconds_pct", "condition", 50, "self_r", diagonal=False),
         versus(fc, "output_tokens", "runtime_pct", "condition", 50, "tokens_r", diagonal=False)],
        [told("tasks/post.py PROMPT", post.PROMPT), told("styx/pool.py info() at tasks/post.py HOLDS", "\n".join(f"{h}: {charged(h)}" for h in post.HOLDS)),
         versus(po, "first_seconds", "first_limit_s", "cli", 20), versus(po, "usd_reference", "usd", "cli", 20), counted(po)],
    ]
    heads = [
        forest(fc, [("n", "agents"), ("ratio", "runtime_ratio"), ("share", "runtime_in")]),
        forest(fc, [("n", "agents"), ("ratio", "margin"), ("ratio", "request_ratio"), ("r", "width_r"), ("r", "size_r"), ("r", "miss_r")]),
        forest(fc, [("n", "agents"), ("ratio", "score_ratio"), ("share", "score_in"), ("r", "near_r"), ("share", "published_share")]),
        forest(fc, [("n", "agents"), ("r", "order_r")], more=[agree]),
        forest(fc, [("n", "agents"), ("median", "cpu_s", dict(x_scale="symlog", x_ticks=[0, 10, 100, 1000], x_tick_format="d")), ("median", "runtime_err"), ("median", "score_err")], colour="condition"),
        forest(b.query(CUT), [("n", "agents"), ("slope", "score_slope"), ("slope", "seconds_slope")]),
        forest(eps, [("n", "agents"), ("ratio", "self_seconds_ratio"), ("ratio", "self_tokens_ratio"), ("ratio", "self_calls_ratio"), ("r", "self_r")]),
        forest(po, [("n", "agents"), ("stack", "first_gpu"), ("ratio", "limit_ratio"), ("ratio", "usd_ratio")]),
    ]
    sections = [(str(i), q.format(HOLD=forecast.HOLD, MINUTES=forecast.MINUTES, threads=threads), "", [], [h, *bs]) for i, (q, h, bs) in enumerate(zip(QUESTIONS, heads, blocks), 1)]
    sd = tidy.scans(eps)
    said = [("share", c) for c in ("wrote_free", "wrote_margin", "wrote_runtime") if sd is not None and c in sd] + [("stack", "why_limit")] * (sd is not None and "why_limit" in sd)
    ran = [("share", f"{c}_share") for c in ("python", "javascript") if sd is not None and f"ran_{c}" in sd]
    scanned = [(s_decide, forest(sd, [("n", "agents"), *said, *ran]))] if sd is not None else []
    sections += [(m.__name__.rpartition(".")[2], " ".join(m.__doc__.split("\n\n")[0].split()), "", [], [h]) for m, h in ((s_items, ours()), (s_reference, posted()), *scanned)]
    return render(page, bar(rows(eps), filt), sections, "styx questions", '<a href="index.html">every agent</a>')
