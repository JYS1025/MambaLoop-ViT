"""Recompute feedback measurements with NumPy and the exported numerical traces only."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .breakdown import compute
from .entry_stats import entry_summary
from .exit_stats import REFERENCES, exit_summary
from .readout_stats import readout_summary
from .statistics_gqa import (
    CANDIDATES,
    SCALES,
    STRENGTHS,
    VIEWS,
    select_checkpoint,
    select_strength,
    select_view,
    summarize,
    summarize_diagnostics,
    summarize_views,
)
from .transport_stats import transport_summary


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def json_hash(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def tables(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def close(recomputed, saved):
    """Check every recomputed field. Additional metadata is allowed."""
    if isinstance(recomputed, dict):
        for k, v in recomputed.items():
            if k not in saved:
                raise ValueError(f"Missing field {k}")
            close(v, saved[k])
    elif isinstance(recomputed, list):
        for x, y in zip(recomputed, saved, strict=True):
            close(x, y)
    elif isinstance(recomputed, float):
        if not (math.isfinite(recomputed) and math.isclose(recomputed, saved, abs_tol=1e-10, rel_tol=1e-10)):
            raise ValueError((recomputed, saved))
    elif recomputed != saved:
        raise ValueError((recomputed, saved))


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def evaluation(folder, cfg, role, sizes):
    meta = json.loads((folder / "summary.json").read_text())
    answers = tables(folder / "answers.csv")
    scores = tables(folder / "losses.csv")
    require(meta["role"] == role and not meta["limited"], "Invalid split or truncated evaluation")
    require(meta["audit"]["unchanged"] and meta["config_hash"] == json_hash(cfg), "Model or config changed")
    close(summarize(answers), meta)
    require((meta["questions"], meta["images"]) == sizes, "Unexpected split size")
    require(len(answers) == len(scores), "Loss and generation rows differ")
    schedule = cfg["milestones"] if role == "dev" else [meta["selected"]]
    require(set(meta["losses"]) == set(map(str, schedule)), "Missing paired milestones")
    for n in schedule:
        result = {}
        for arm in ("base", "direct", "loop"):
            name = "base" if arm == "base" else f"{arm}_{n}"
            values = []
            for a, b in zip(answers, scores, strict=True):
                require(
                    (a["question_id"], a["image_id"]) == (b["question_id"], b["image_id"]),
                    "Identifier mismatch",
                )
                v = float(b[name])
                if n == meta["selected"]:
                    close(v, float(a[arm + "_nll"]))
                values.append(v)
            result[arm] = float(np.mean(values))
        close(result, meta["losses"][str(n)])
    for a in answers:
        for arm, baseline in [("loop", "base"), ("direct", "base"), ("loop", "direct")]:
            same = int(a[arm + "_same_" + baseline])
            require(
                same in (0, 1) and (not same or a[arm + "_correct"] == a[baseline + "_correct"]),
                "Bad pair flags",
            )
    print(role, meta["questions"], "questions,", meta["images"], "images, paired accuracy and NLL verified")
    return meta, answers


def training(folder, cfg, *, until=None, arms=("direct", "loop")):
    if until is None:
        until = cfg["examples"]
    ident = json.loads((folder / "identity.json").read_text())
    require(ident["config"] == cfg and ident["base"]["base_sha256"] == cfg["base_sha256"], "Wrong base")
    for k, v in ident["code"].items():
        require(digest(Path(__file__).with_name(k)) == v, f"Training source changed: {k}")
    rows = list(map(json.loads, (folder / "updates.jsonl").read_text().splitlines()))
    require(len(rows) * cfg["batch"] == until, "Incomplete optimizer trace")
    for i, r in enumerate(rows, 1):
        require((r["step"], r["seen"]) == (i, i * cfg["batch"]), "Unexpected cursor")
        require(r["seconds"] > 0 and r["peak_gib"] > 0, "Missing cost")
        if i <= cfg["warmup"]:
            factor = i / cfg["warmup"]
        else:
            # Early stopping in the repeat must preserve the primary run's LR.
            frac = (i - cfg["warmup"]) / (cfg["examples"] // cfg["batch"] - cfg["warmup"])
            factor = cfg["min_lr_ratio"] + (1 - cfg["min_lr_ratio"]) * 0.5 * (1 + math.cos(math.pi * frac))
        close(float(r["lr"]), cfg["lr"] * factor)
        for arm in arms:
            metrics = r[arm]
            require(np.isfinite(list(metrics.values())).all(), "Nonfinite training value")
            require(
                0 <= metrics["gate"] <= 1
                and 0 <= metrics["delta_rms"] <= metrics["mean_peak_delta"] <= cfg["max_relative"] + 1e-6,
                "Invalid correction",
            )
    require(len({rows[0][arm]["nll"] for arm in arms}) == 1, "First losses disagree")
    first = 0
    replayed = 0
    interrupted = folder / "interruption.json"
    if interrupted.exists():
        saved = json.loads(interrupted.read_text())
        step = saved["steps"]
        require(cfg["seed"] == 43 and saved["identity_verified_at_restart"], "Unexpected restart")
        prefix = b"".join((folder / "updates.jsonl").read_bytes().splitlines(keepends=True)[:step])
        require(
            hashlib.sha256(prefix).hexdigest() == saved["prefix_sha256"], "Restart changed original prefix"
        )
        first = saved["seen"]
        require(step * cfg["batch"] == first == 12000, "Unexpected recovery cursor")
        shadow = list(map(json.loads, (folder / "overlap_original.jsonl").read_text().splitlines()))
        require(
            len(shadow) * cfg["batch"] == saved["rolled_back_questions"] == 384, "Unexpected replay length"
        )
        for old, now in zip(shadow, rows[step : step + len(shadow)], strict=True):
            ignore = {"peak_gib", "seconds"}
            require(
                {k: v for k, v in old.items() if k not in ignore}
                == {k: v for k, v in now.items() if k not in ignore},
                "Numerical trajectory changed after server restart",
            )
        print(
            "Server restart prefix and 48 re-executed optimizer updates verified. Pre-restart decoder counters unavailable."
        )
    for p in sorted(folder.glob("session_*.json")):
        info = json.loads(p.read_text())
        require(info["unchanged"] and info["start"] == first, "Bad training session")
        stats = info["replay"]
        require(
            stats["hits"] + stats["misses"] == len(arms) * (info["seen"] - first), "Decode count mismatch"
        )
        first = info["seen"]
        replayed += stats["hits"]
    require(first == until, "Missing training session")
    print("Optimizer updates per arm", len(rows), "verified, recorded decoder replays", replayed)
    return ident


def check_cost(folder, dev, answers):
    meta = json.loads((folder / "summary.json").read_text())
    data = tables(folder / "timings.csv")
    require(meta["selected"] == dev["selected"] and meta["audit"]["unchanged"], "Mismatched cost run")
    require(len(data) == 3 * meta["questions"], "Incomplete timing rows")
    for arm in ("base", "direct", "loop"):
        subset = [r for r in data if r["model"] == arm]
        require(len(subset) == meta["questions"], "Missing method")
        for r, expected in zip(subset, answers[: len(subset)], strict=True):
            require(
                r["question_id"] == expected["question_id"]
                and r["answer_tokens"] == expected[arm + "_tokens"],
                "Changed generation length",
            )
            require(int(r["blocks"]) == dev["compute_blocks"][arm], "Incorrect block count")
        for field in ("vision_ms", "generation_ms", "vision_gflop", "answer_tokens"):
            values = np.array([float(r[field]) for r in subset])
            close(
                {
                    "mean": float(values.mean()),
                    "median": float(np.median(values)),
                    "p90": float(np.percentile(values, 90)),
                },
                meta["models"][arm][field],
            )
    print("Timing summaries verified")


def check_views(folder, dev, answers, test, study):
    if study == "views":
        plan, names, selection = "spatial_plan.md", VIEWS, select_view
        keys = ("direct", *CANDIDATES)
    elif study == "scales":
        plan, names, selection = "scale_plan.md", SCALES, select_strength
        keys = [f"{k}_{s}" for k in ("fixed", "guided") for s in STRENGTHS]
    else:
        raise ValueError("Unknown study")
    path = folder / (study + "_dev")
    holdout = folder / (study + "_heldout")
    meta = json.loads((path / "summary.json").read_text())
    require(meta["selected"] == dev["selected"] and meta["role"] == "dev", "Incorrect spatial selection")
    require(meta["plan_sha256"] == digest(Path(__file__).with_name(plan)), "Spatial plan changed")
    grid = tables(path / "screen.csv")
    require(len(grid) == 1000, "Shortened screen")
    means = {k: float(np.mean([float(row[k]) for row in grid])) for k in keys}
    close(means, meta["screen"])
    picked = selection(means)
    require(meta["chosen"] == picked, "Selected an incorrect variant")
    dirs = [(path, answers)]
    if meta["improves_both"]:
        dirs.append((holdout, test))
    else:
        require(not holdout.exists(), "Ineligible held-out run")
    for root, ref in dirs:
        measurement = json.loads((root / "summary.json").read_text())
        samples = tables(root / "answers.csv")
        require(
            measurement["chosen"] == picked and measurement["audit"]["unchanged"], "Changed spatial policy"
        )
        close(summarize_views(samples, names), measurement)
        if root == path:
            k = picked if study == "views" else "guided_" + picked
            for row, s in zip(samples, grid, strict=True):
                require(
                    row["question_id"] == s["question_id"]
                    and abs(float(row["guided_nll"]) - float(s[k])) <= 2e-6,
                    "Screen does not reproduce",
                )
        else:
            require(measurement["role"] == "final", "Wrong reserved outcome")
            field = "spatial_dev_sha256" if study == "views" else "scale_dev_sha256"
            require(measurement[field] == digest(path / "summary.json"), "Mismatched choice")
        for r, t in zip(samples, ref, strict=True):
            for k in ("question_id", "image_id", "direct_correct", "direct_tokens"):
                require(r[k] == t[k], "Changed one-pass control")
            require(abs(float(r["direct_nll"]) - float(t["direct_nll"])) <= 2e-6, "Changed control loss")
    print(study, "screening and controls verified")


def check_replication(folder, dev, *prior):
    meta, extra = evaluation(
        folder / "independent",
        json.loads((Path(__file__).parent / "default.json").read_text()),
        "independent",
        (8000, 8000),
    )
    selection = json.loads((folder / "independent" / "selection.json").read_text())
    key = str(dev["selected"])
    require(
        meta["dev_summary_sha256"] == digest(folder / "dev/summary.json"),
        "Bad selection for additional images",
    )
    require(
        meta["selected"] == dev["selected"] and meta["head_sha256"][key] == dev["head_sha256"][key],
        "Different head checkpoint",
    )
    require(selection["manifest_sha256"] == meta["manifest_sha256"], "Unexpected additional manifest")
    require(
        selection["plan_sha256"] == digest(Path(__file__).with_name("replication.md")),
        "Additional plan changed",
    )
    for n, name in (("question_id", "order_sha256"), ("image_id", "image_order_sha256")):
        require(json_hash([r[n] for r in extra]) == selection[name], "Extra evaluation order changed")
        require(
            not ({r[n] for r in extra} & {r[n] for rows in prior for r in rows}), "Extra evaluation overlap"
        )
    return extra


def check_repeat(folder, cfg, ident, selected, answers, test, extra):
    """The sensitivity check must use a different init with unchanged data and schedule."""
    repeat = folder / "seed43"
    cfg43 = json.loads(Path(__file__).with_name("seed43.json").read_text())
    require(cfg43 == {**cfg, "seed": 43, "milestones": [selected]}, "Repeated run differs in other ways")
    ident43 = training(repeat / "run", cfg43, until=selected)
    for k in ("base", "train_ids", "code", "parameters_per_arm"):
        require(ident43[k] == ident[k], f"Repeated run changed {k}")
    require(ident43["initial"] != ident["initial"], "Same head initialization")
    for sub, role, sizes, ref in (
        ("dev", "dev", (1000, 930), answers),
        ("heldout", "final", (8000, 386), test),
        ("independent", "independent", (8000, 8000), extra),
    ):
        meta, rows = evaluation(repeat / sub, cfg43, role, sizes)
        require(meta["selected"] == selected, "Checkpoint changed in sensitivity check")
        if sub == "dev":
            head = meta["head_sha256"][str(selected)]
            require(meta["audit"]["archived_base_matches"] == len(ref), "Baseline did not replicate")
        else:
            require(meta["head_sha256"][str(selected)] == head, "Different heads for reserved data")
            require(meta["dev_summary_sha256"] == digest(repeat / "dev/summary.json"), "Bad selection")
        if sub == "independent":
            expected = json.loads((folder / "independent/selection.json").read_text())
            require(meta["manifest_sha256"] == expected["manifest_sha256"], "Changed extra images")
        for a, b in zip(rows, ref, strict=True):
            for k in ("question_id", "image_id", "base_correct", "base_tokens", "base_cap"):
                require(a[k] == b[k], f"Changed primary reference {k}")
            require(abs(float(a["base_nll"]) - float(b["base_nll"])) <= 2e-6, "Base NLL changed")
    print("Head initialization check and fixed stopping rule verified")


def check_inputs(path, count):
    log = json.loads(path.read_text())
    require(log["identical"] and log["verified_prompts_and_pixels"] == count, "Prompt audit is incomplete")
    require(0 < log["grids"] <= count, "No grids checked")
    require(
        set(log["passed_tensors"])
        == {"input_ids", "attention_mask", "mm_token_type_ids", "pixel_values", "image_grid_thw"},
        "Different input fields",
    )


def check_audits(folder, dev, answers):
    checks = folder / "checks"
    for key, n in (("inference", 1000), ("final", 8000), ("independent", 8000)):
        check_inputs(checks / f"{key}_inputs.json", n)
    shapes = tables(checks / "input_sizes.csv")
    source = json.loads((folder / "selection.json").read_text())["train"]
    require(len(shapes) == source["questions"] == 32000, "Truncated input shape checks")
    require(json_hash([r["question_id"] for r in shapes]) == source["order_sha256"], "Shape order changed")
    require(sum(int(r["usable_mask"]) for r in shapes) == 28880, "Localization targets changed")
    for r in shapes:
        h, w = int(r["patch_h"]), int(r["patch_w"])
        require(min(h, w) > 0 and h % 2 == w % 2 == 0, "Invalid grid")
        require(r["usable_mask"] in ("0", "1") and int(r["supervised"]) > 0, "Invalid supervision")
        require(h * w // 4 + int(r["question_length"]) < int(r["sequence"]), "Invalid sequence length")
    plans = json.loads((checks / "plans.json").read_text())
    for name in [
        "protocol",
        "diagnostics",
        "replication",
        "robustness",
        "spatial_plan",
        "scale_plan",
        "readout_plan",
        "exit_plan",
        "entry_plan",
        "transport_plan",
    ]:
        source = Path(__file__).with_name(name + ".md")
        require(digest(source) == plans[source.name], f"Plan changed: {name}")
    recorded = json.loads((checks / "portable_checks.json").read_text())
    require(recorded["verified"] and recorded["selected"] == dev["selected"], "Wrong adapter export")
    require(set(recorded["records"]) == {a["question_id"] for a in answers[:16]}, "Wrong export IDs")
    for record in recorded["records"].values():
        require(set(record) == {"base", "direct", "loop"}, "Missing adapter check")
        for values in record.values():
            require(all(len(bytes.fromhex(values[k])) == 32 for k in ("features", "tokens")), "Bad hash")
    trajectory = json.loads((checks / "trajectory_400.json").read_text())
    require(trajectory["identical"] and trajectory["steps"] == 50, "Pilot model mismatch")
    require(
        trajectory["candidate_replay_sha256"] == digest(Path(__file__).with_name("replay.py")),
        "Changed decoder replay implementation",
    )
    pilot = (checks / "pilot_400.jsonl").read_text().splitlines()
    rows = (folder / "run/updates.jsonl").read_text().splitlines()
    require(len(pilot) == 50, "Unexpected replay comparison length")
    for a, b in zip(pilot, rows[:50], strict=True):
        log1, log2 = json.loads(a), json.loads(b)
        for key in ("seconds", "peak_gib"):
            del log1[key], log2[key]
        require(log1 == log2, "Optimizer logs changed with acceleration")
    records = list(map(json.loads, rows))
    trace = [row for f in sorted((folder / "telemetry").glob("*.csv")) for row in tables(f)]
    require(trace and all(0 < int(r["used_mib"]) <= int(r["total_mib"]) for r in trace), "Bad telemetry")
    measured = json.loads((folder / "run/training_summary.json").read_text())
    close(
        {
            "examples": records[-1]["seen"],
            "updates": len(records),
            "update_seconds": sum(r["seconds"] for r in records),
            "peak_reserved_gib": max(r["peak_gib"] for r in records),
            "pilot_seconds": float(np.mean([json.loads(line)["seconds"] for line in pilot[25:50]])),
            "current_seconds": float(np.mean([r["seconds"] for r in records[25:50]])),
            "telemetry_records": len(trace),
            "device_peak_mib": max(int(r["used_mib"]) for r in trace),
        },
        measured,
    )
    print("Protocol digests, exported adapter check records and pilot trace verified")


def check_exit(folder, answers, test, masks):
    plan = Path(__file__).with_name("exit_plan.md")
    for sub, role, reference in (("dev", "dev", answers), ("heldout", "final", test)):
        path = folder / ("exit_" + sub)
        scores = tables(path / "answers.csv")
        meta = json.loads((path / "summary.json").read_text())
        require(meta["reference_sha256"] == digest(folder / sub / "summary.json"), "Wrong exit control")
        require(meta["role"] == role and meta["plan_sha256"] == digest(plan), "Wrong exit role or plan")
        require(meta["audit"]["unchanged"] and meta["audit"]["window_checks"] > 0, "Window checks failed")
        for a, b in zip(scores, reference, strict=True):
            for k in ("question_id", "image_id"):
                require(a[k] == b[k], "Changed exit IDs")
            for name in REFERENCES:
                for key in ("nll", "tokens", "correct"):
                    k = name + "_" + key
                    require(a[k] == b[k], "Exit baseline changed")
        contrasts = None
        if sub == "dev":
            contrasts = tables(path / "spatial.csv")
            for x, y in zip(contrasts, masks, strict=True):
                require(x["question_id"] == y["question_id"], "Wrong masks")
                for k in ("direct", "loop"):
                    close(float(x[k]), float(y[k + "_merged_change"]))
        else:
            require(meta["dev_sha256"] == digest(folder / "exit_dev/summary.json"), "Exit rule changed")
        close(exit_summary(scores, contrasts), meta)
        if sub == "dev" and not meta["qualifies"]:
            require(not (folder / "exit_heldout").exists(), "Ineligible exit run")
            break
    print("Exit-gate comparisons and decision verified")


def check_transport(folder, old_maps):
    path = folder / "transport"
    answers = tables(path / "answers.csv")
    maps = tables(path / "spatial.csv")
    meta = json.loads((path / "summary.json").read_text())
    require(
        meta["plan_sha256"] == digest(Path(__file__).with_name("transport_plan.md")), "Changed intervention"
    )
    audit = meta["audit"]
    require(audit["normal_exact"] == audit["isolated"] == 2 * len(answers) == 2000, "Incomplete checks")
    require(audit["unchanged"] and min(audit["greedy_checks"], audit["loss_checks"]) > 0, "Unaudited scores")
    for seed, parent in ((42, folder), (43, folder / "seed43")):
        ref = json.loads((parent / "dev/summary.json").read_text())
        require(meta["heads"][str(seed)] == ref["head_sha256"]["24000"], "Different transport weights")
        prefix = f"s{seed}_normal"
        for x, y in zip(answers, tables(parent / "dev/answers.csv"), strict=True):
            require(all(x[k] == y[k] for k in ("question_id", "image_id")), "Different questions")
            require(
                all(x[prefix + k] == y["loop" + k] for k in ("_tokens", "_correct")), "Different decoding"
            )
            require(abs(float(x[prefix + "_nll"]) - float(y["loop_nll"])) <= 2e-6, "Different loss")
    for x, y in zip(maps, old_maps, strict=True):
        require(x["question_id"] == y["question_id"] and x["image_id"] == y["image_id"], "Different masks")
        require(abs(float(x["s42_normal_merger_gap"]) - float(y["loop_merged_change"])) < 1e-6, "Changed map")
    close(transport_summary(answers, maps), meta)
    print("Controlled attention and MLP interventions verified on development")


def check_readout(folder, extra):
    path = folder / "readout"
    fit = tables(path / "fit.csv")
    ranking = tables(path / "ranking.csv")
    report = json.loads((path / "summary.json").read_text())
    close(readout_summary(ranking), report)
    require(
        report["plan_sha256"] == digest(Path(__file__).with_name("readout_plan.md")), "Changed probe plan"
    )
    require(
        report["audit"]["unchanged"] and report["train_selected"] == 2000 and report["ridge"] == 0.1,
        "Changed probe design",
    )
    ids = {r["image_id"] for r in fit}
    require(len(fit) == report["train_used"] == len(ids) <= 2000, "Wrong training subset")
    require(not ids & {r["image_id"] for r in extra}, "Readout training overlap")
    require(len(extra) == report["evaluated_source"], "Wrong evaluation size")
    expected = {r["question_id"]: r["image_id"] for r in extra}
    require(all(expected[r["question_id"]] == r["image_id"] for r in ranking), "Wrong readout IDs")
    for trial, root in [("42", folder), ("43", folder / "seed43")]:
        reference = json.loads((root / "independent/summary.json").read_text())
        require(report["manifest_sha256"] == reference["manifest_sha256"], "New images in readout")
        require(report["head_sha256"][trial] == reference["head_sha256"]["24000"], "New heads in readout")
    print("Fixed-probe AUC summaries and shared subset verified")


def check_entry(folder, cfg, ident, answers, test, extra):
    path = folder / "entry"
    record = training(path / "run", cfg, until=24000, arms=("entry",))
    plan = digest(Path(__file__).with_name("entry_plan.md"))
    require(
        record
        == {
            **ident,
            "until": 24000,
            "plan_sha256": plan,
            "entry_sha256": digest(Path(__file__).with_name("entry.py")),
        },
        "Mismatched placement control",
    )
    main = (folder / "run/updates.jsonl").read_text().splitlines()
    rows = (path / "run/updates.jsonl").read_text().splitlines()
    require(
        json.loads(main[0])["loop"]["nll"] == json.loads(rows[0])["entry"]["nll"],
        "Entry zero update did not reproduce",
    )
    require(json.loads((path / "evaluation.json").read_text())["unchanged"], "Entry changed base")
    heads = set()
    for sub, role, ref in (
        ("dev", "dev", answers),
        ("heldout", "final", test),
        ("independent", "independent", extra),
    ):
        meta = json.loads((path / sub / "summary.json").read_text())
        scores = tables(path / sub / "answers.csv")
        heads.add(meta["entry_sha256"])
        require(meta["role"] == role and meta["plan_sha256"] == plan, "Wrong entry role or plan")
        require(meta["reference_sha256"] == digest(folder / sub / "summary.json"), "Different reference")
        require(meta["checks"]["vision_grid_checks"] > 0, "Missing prefix comparison")
        close(entry_summary(scores, ref), meta)
    require(len(heads) == 1, "Entry heads differ")
    print("One-pass input control verified")


def check_suite(folder, dev):
    checks = folder / "checks"
    recorded = json.loads((checks / "portable_checks.json").read_text())
    suite = json.loads((checks / "suite_checks.json").read_text())
    require(suite["selected"] == dev["selected"] and suite["verified"], "Unverified extra adapters")
    require(suite["weights_sha256"] == recorded["weights_sha256"], "The shared adapter changed")
    require(suite["records"].keys() == recorded["records"].keys(), "Different extra verification questions")
    for key, row in suite["records"].items():
        require(
            set(row) == {"base", "direct", "loop", "entry", "direct43", "loop43"}, "Incomplete control export"
        )
        close(recorded["records"][key], row)
        for item in row.values():
            require(
                all(len(bytes.fromhex(item[k])) == 32 for k in ("features", "tokens")), "Bad control hash"
            )
    control = json.loads((checks / "control_adapter.json").read_text())
    repeated = json.loads((folder / "seed43/dev/summary.json").read_text())
    onepass = json.loads((folder / "entry/dev/summary.json").read_text())
    require(control["source"]["entry"] == onepass["entry_sha256"], "Wrong input control adapters")
    require(control["source"]["seed43"] == repeated["head_sha256"][str(dev["selected"])], "Wrong seed")


def verify(folder, *, primary_only=False):
    base = Path(__file__).parent
    cfg = json.loads((base / "default.json").read_text())
    ident = training(folder / "run", cfg)
    require(digest(folder / "selection.json") == cfg["selection_sha256"], "Different manifest summary")
    sources = json.loads((folder / "selection.json").read_text())
    require(ident["train_ids"] == sources["train"]["order_sha256"], "Bad train order")
    dev, answers = evaluation(folder / "dev", cfg, "dev", (1000, 930))
    require(int(select_checkpoint(dev["losses"])) == dev["selected"], "Incorrect common selection")
    require(dev["audit"]["archived_base_matches"] == len(answers), "Missing baseline reproduction")
    final, test = evaluation(folder / "heldout", cfg, "final", (8000, 386))
    require(final["dev_summary_sha256"] == digest(folder / "dev" / "summary.json"), "Wrong dev reference")
    key = str(dev["selected"])
    require(
        final["selected"] == dev["selected"] and final["head_sha256"][key] == dev["head_sha256"][key],
        "Selected pair changed",
    )
    for k in ("image_id", "question_id"):
        require(not ({r[k] for r in answers} & {r[k] for r in test}), "Evaluation splits overlap")
    require(
        json_hash([r["question_id"] for r in test]) == sources["final"]["order_sha256"],
        "Held-out order changed",
    )
    path = folder / "diagnostics"
    meta = json.loads((path / "summary.json").read_text())
    require(meta["selected"] == dev["selected"] and meta["audit"]["unchanged"], "Diagnostics mismatch")
    changes = tables(path / "changes.csv")
    spatial = tables(path / "spatial.csv")
    close(summarize_diagnostics(changes, spatial), meta)
    for x, y in zip(changes, answers, strict=True):
        require(x["question_id"] == y["question_id"], "Bad intervention IDs")
        for arm in ("loop", "direct"):
            require(
                abs(float(x[arm + "_intact"]) - float(y[arm + "_nll"])) <= 2e-6,
                "Intervention reference changed",
            )
    print("Question and gate interventions verified")
    check_cost(folder / "cost", dev, answers)
    for study in ("views", "scales"):
        check_views(folder, dev, answers, test, study)
    extra = check_replication(folder, dev, answers, test)
    check_repeat(folder, cfg, ident, dev["selected"], answers, test, extra)
    check_audits(folder, dev, answers)
    check_exit(folder, answers, test, spatial)
    check_readout(folder, extra)
    if not primary_only:
        check_suite(folder, dev)
        check_transport(folder, spatial)
        check_entry(folder, cfg, ident, answers, test, extra)
    expected = compute(folder, tables(folder / "topics.csv"))
    exported = tables(folder / "by_type.csv")
    for x, y in zip(expected, exported, strict=True):
        close(x, {k: type(x[k])(v) for k, v in y.items()})
    print("Descriptive type summaries verified with paired seed averaging")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("results/feedback"))
    parser.add_argument(
        "--primary-only",
        action="store_true",
        help="Verify the main pair, replication and probe without the additional Entry and held-sublayer runs",
    )
    args = parser.parse_args()
    verify(args.folder, primary_only=args.primary_only)
