"""Command line: python -m co2rr_ml <command> [options]   (one JSON or one CSV on stdout)

  info                                                    database and task overview (JSON)
  params       --task --features                          hyper-parameters selected in the study (JSON)
  train        --task --features --algs --profile --out   CV grid search per algorithm (JSON)
  importance   --model                                    score-weighted feature importance (CSV)
  interactions --model --features --grid --sample         score-weighted pairwise Friedman H (CSV)
  tree-pairs   --model --alg                              parent -> child split-pair counts (CSV)
  rules        --target --threshold                       association rules for qualified records (CSV)
  correlations --method                                   feature correlation matrix (CSV)
  screen       --n --profile --elements [--ovp --tof]     virtual M-N-C screening (CSV)

--data PATH (info, train, rules, correlations, screen): CSV with the database columns (default: the packaged
table).
"""
from __future__ import annotations

import argparse
import json
import sys


def main(argv=None):
    from . import config
    p = argparse.ArgumentParser(prog="co2rr_ml", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def with_data(sp):
        sp.add_argument("--data", default=None, metavar="PATH", help="CSV with the database columns")
        return sp

    with_data(sub.add_parser("info"))

    pp = sub.add_parser("params")
    pp.add_argument("--task", default=None, choices=list(config.TASKS), help="default: all tasks")
    pp.add_argument("--features", default=None, choices=config.FEATURE_SETS, help="default: all feature sets")

    t = with_data(sub.add_parser("train"))
    t.add_argument("--task", default="ovp", choices=list(config.TASKS))
    t.add_argument("--features", default="full", choices=config.FEATURE_SETS)
    t.add_argument("--algs", nargs="*", help="default: all of " + " ".join(config.ALGORITHMS))
    t.add_argument("--profile", default="quick", choices=list(config.PROFILES),
                   help="quick: small grids; full: search grids of the study; paper: hyper-parameters of the study")
    t.add_argument("--imputer", default=None, choices=list(config.IMPUTER), help="default: set by the profile")
    t.add_argument("--jobs", type=int, default=None, help="GridSearchCV workers (default config.N_JOBS)")
    t.add_argument("--out", default=None, help="save the Result (pickle)")
    t.add_argument("--groups", default=None, metavar="COLUMN",
                   help="database column; rows sharing a value stay together")
    t.add_argument("--test-from", default=None, metavar="RESULT", help="use the evaluation rows of a saved Result")

    i = sub.add_parser("importance")
    i.add_argument("--model", required=True)

    h = sub.add_parser("interactions")
    h.add_argument("--model", required=True)
    h.add_argument("--features", nargs="*", help="default: all model inputs")
    h.add_argument("--grid", type=int, default=None)
    h.add_argument("--sample", type=int, default=None)

    tp = sub.add_parser("tree-pairs")
    tp.add_argument("--model", required=True)
    tp.add_argument("--alg", default="RF")

    r = with_data(sub.add_parser("rules"))
    r.add_argument("--target", default="MFE", choices=list(config.APRIORI["thresholds"]))
    r.add_argument("--threshold", type=float, default=90)

    c = with_data(sub.add_parser("correlations"))
    c.add_argument("--method", default="pearson", choices=["pearson", "spearman", "kendall"])

    s = with_data(sub.add_parser("screen"))
    s.add_argument("--ovp", default=None, help="Result of task 'ovp' (default: fit the study's OVP model)")
    s.add_argument("--tof", default=None, help="Result of task 'tof' (default: fit the study's TOF model)")
    s.add_argument("--n", type=int, default=20)
    s.add_argument("--profile", default="quick", choices=["quick", "full"], help="candidate library")
    s.add_argument("--elements", nargs="*")
    s.add_argument("--imputer", default=None, choices=list(config.IMPUTER),
                   help="imputer of the fitted screening models (default: set by the library)")
    a = p.parse_args(argv)

    if a.cmd == "info":
        from .data import summary
        print(json.dumps(summary(path=a.data), indent=1, default=str))
    elif a.cmd == "params":
        out = {f"{tk}/{fs}": v for (tk, fs), v in config.PAPER_PARAMS.items()
               if a.task in (None, tk) and a.features in (None, fs)}
        print(json.dumps({"params": out, "screening_models": {k: "/".join(v) for k, v in
                                                              config.SCREEN["models"].items()}}, indent=1))
    elif a.cmd == "train":
        from .train import Result, fit_task
        test_ids = Result.load(a.test_from).test_ids if a.test_from else None
        res = fit_task(a.task, a.features, a.algs, a.profile, n_jobs=a.jobs, test_ids=test_ids, groups=a.groups,
                       data=a.data, imputer=a.imputer)
        if a.out:
            res.save(a.out)
        print(json.dumps({"saved": a.out, **res.report()}, indent=1, default=str))
    elif a.cmd in ("importance", "interactions", "tree-pairs"):
        from . import interpret
        from .train import Result
        res = Result.load(a.model)
        if a.cmd == "importance":
            interpret.importance(res).round(4).to_csv(sys.stdout)
        elif a.cmd == "interactions":
            interpret.h_statistic(res, a.features, a.grid, a.sample).round(4).to_csv(sys.stdout)
        else:
            pairs, _ = interpret.tree_interactions(res, a.alg)
            pairs.to_csv(sys.stdout, index=False)
    elif a.cmd == "rules":
        from .mining import association_rules
        association_rules(a.target, a.threshold, data=a.data).round(4).to_csv(sys.stdout, index=False)
    elif a.cmd == "correlations":
        from .mining import correlations
        correlations(a.method, data=a.data).round(3).to_csv(sys.stdout)
    elif a.cmd == "screen":
        from .screen import screen
        from .train import Result
        ovp = Result.load(a.ovp) if a.ovp else None
        tof = Result.load(a.tof) if a.tof else None
        out = screen(ovp, tof, a.n, a.profile, a.elements, imputer=a.imputer, data=a.data)
        out.to_csv(sys.stdout, index=False, float_format="%.4g")


if __name__ == "__main__":
    main()
