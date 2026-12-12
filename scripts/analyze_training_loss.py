#!/usr/bin/env python3
"""CPU-only, read-only snapshot of training/held-out loss and gradient traces.

Run with an isolated plotting environment, e.g. artifacts/analysis_env/bin/python.
Never evaluates checkpoints or changes the running experiment's configuration.
"""

import argparse
import csv
import io
import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "P0": "Original + LoRA",
    "P1": "Naive loop",
    "P2": "Fixed gate",
    "P3": "Learned scalar",
    "P4": "LSTM gate",
}
COLORS = {"P0": "#43566f", "P1": "#d15c3f", "P2": "#298a70", "P3": "#9364b1", "P4": "#bd8c24"}


def read_rows(path):
    lines = path.read_text().splitlines()
    rows = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
            # Active log may be observed in the middle of its final write.
    if any(row["step"] != i + 1 for i, row in enumerate(rows)):
        raise ValueError("Training steps are not consecutive")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "artifacts/runs/gqa_pilot_seed42")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    timestamp = datetime.now(UTC)
    output = args.output or ROOT / "reports/training_loss_analysis" / timestamp.strftime("%Y%m%dT%H%M%SZ")
    output.mkdir(parents=True, exist_ok=False)
    config = json.loads((args.run / "control/protocol.json").read_text())["config"]
    summaries, snapshots, devsets, epoch_metrics = {}, {}, {}, {}
    for case in LABELS:
        directory = args.run / case
        path = directory / "training.jsonl"
        if not path.exists():
            continue
        rows = read_rows(path)
        if not rows:
            continue
        loss = np.array([row["answer_nll"] for row in rows])
        grad = np.array([row["gradient_norm_before_clip"] for row in rows])
        snapshots[case] = [
            {
                k: row[k]
                for k in ["step", "samples_seen", "answer_nll", "gradient_norm_before_clip", "learning_rates"]
            }
            for row in rows
        ]
        dev = [json.loads(p.read_text()) for p in sorted(directory.glob("dev_loss_step_*.json"))]
        devsets[case] = [{"step": v["state"]["step"], **v["metrics"]} for v in dev]
        if len({v["questions"] for v in devsets[case]}) > 1:
            raise ValueError("Periodic development sets differ in size")
        epochs = sorted(directory.glob("dev_step_*.json"))
        epoch_metrics[case] = json.loads(epochs[-1].read_text())["metrics"] if epochs else None
        complete = directory / "summary.json"
        status = json.loads(complete.read_text())["state"]["status"] if complete.exists() else "running"
        first, last = float(loss[:100].mean()), float(loss[-100:].mean())
        summaries[case] = {
            "updates": len(rows),
            "status": status,
            "train_first100": first if len(rows) >= 200 else None,
            "train_last100": last if len(rows) >= 200 else None,
            "train_change_percent": (last / first - 1) * 100 if len(rows) >= 200 else None,
            "dev_first_observed": devsets[case][0] if dev else None,
            "dev_last_observed": devsets[case][-1] if dev else None,
            "dev_monotone_nonincreasing": bool(np.all(np.diff([v["answer_nll"] for v in devsets[case]]) <= 0))
            if len(dev) >= 2
            else None,
            "grad_median": float(np.median(grad)),
            "grad_p95": float(np.quantile(grad, 0.95)),
            "grad_max": float(grad.max()),
            "clipped_updates_percent": float((grad > config["gradient_clip"]).mean() * 100),
            "nonfinite_loss_or_gradient": int((~np.isfinite(loss)).sum() + (~np.isfinite(grad)).sum()),
            "zero_gradient_updates": int((grad == 0).sum()),
            "lr_initial": rows[0]["learning_rates"][0],
            "lr_last": rows[-1]["learning_rates"][0],
            "train_bin250_means": [float(loss[i : i + 250].mean()) for i in range(0, len(loss) - 249, 250)],
        }
    result = {
        "as_of_utc": timestamp.isoformat(),
        "run": str(args.run),
        "metric": "QA-average answer-plus-EOS token CE, natural logarithm",
        "summaries": summaries,
        "periodic_dev": devsets,
        "epoch_dev_separate_set": epoch_metrics,
        "interpretation_limits": [
            "Training windows contain different QAs in a single shuffled epoch.",
            "Only periodic dev256 is the same set across checkpoints; full dev1000 is kept separate.",
            "No step-zero dev baseline is available in this main run.",
            "Loss includes EOS and is not exact-answer accuracy.",
            "Cosine learning rate approaches zero, so a late plateau does not prove optimal convergence.",
        ],
    }
    (output / "statistics.json").write_text(json.dumps(result, indent=2) + "\n")
    (output / "trace_snapshot.json").write_text(json.dumps(snapshots) + "\n")
    stream = io.StringIO()
    columns = [
        "case",
        "updates",
        "status",
        "train_first100",
        "train_last100",
        "train_change_percent",
        "grad_median",
        "grad_p95",
        "grad_max",
        "clipped_updates_percent",
        "nonfinite_loss_or_gradient",
        "zero_gradient_updates",
    ]
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    for case, values in summaries.items():
        writer.writerow({"case": case, **{k: values[k] for k in columns[1:]}})
    (output / "summary.csv").write_text(stream.getvalue())

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    for case, rows in snapshots.items():
        n = len(rows)
        label = f"{case} {LABELS[case]}" + (f" ({n}/1250)" if summaries[case]["status"] != "complete" else "")
        if n >= 50:
            smooth = np.convolve([r["answer_nll"] for r in rows], np.ones(50) / 50, mode="valid")
            axes[0].plot(
                [r["step"] for r in rows[49:]], smooth, label=label, color=COLORS[case], linewidth=1.8
            )
        dev = devsets[case]
        if dev:
            axes[1].plot(
                [r["step"] for r in dev],
                [r["answer_nll"] for r in dev],
                "o-",
                color=COLORS[case],
                label=label,
                markersize=5,
            )
    axes[0].set_title("Training loss: trailing 50-update mean")
    axes[1].set_title("Held-out loss: identical first 256 dev QAs")
    for axis in axes:
        axis.set(xlabel="Optimizer updates", ylabel="Mean answer + EOS cross entropy", xlim=(0, 1250))
        axis.grid(alpha=0.18)
        axis.legend(fontsize=8, loc="upper right")
    fig.suptitle("GQA pilot loss diagnostics | " + timestamp.strftime("%Y-%m-%d %H:%M UTC"), fontsize=12)
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(output / f"loss_curves.{extension}", dpi=180)
    plt.close(fig)

    nrows = max(1, (len(snapshots) + 1) // 2)
    fig, axes = plt.subplots(
        nrows, 2, figsize=(12, 3.5 * nrows), sharex=True, sharey=True, constrained_layout=True
    )
    for axis, case in zip(axes.flat, snapshots):
        rows = snapshots[case]
        loss = np.array([r["answer_nll"] for r in rows])
        axis.plot(
            [r["step"] for r in rows],
            loss,
            color=COLORS[case],
            alpha=0.22,
            linewidth=0.7,
            label="Raw microbatch-accumulated mean",
        )
        if len(rows) >= 50:
            axis.plot(
                [r["step"] for r in rows[49:]],
                np.convolve(loss, np.ones(50) / 50, mode="valid"),
                color=COLORS[case],
                linewidth=1.7,
                label="Trailing mean (50)",
            )
        axis.set(
            title=f"{case} {LABELS[case]}",
            xlabel="Optimizer updates",
            ylabel="Answer + EOS CE",
            xlim=(0, 1250),
        )
        axis.grid(alpha=0.18)
        axis.legend(fontsize=7)
    for axis in list(axes.flat)[len(snapshots) :]:
        axis.set_visible(False)
    fig.savefig(output / "raw_loss.png", dpi=160)
    plt.close(fig)
    findings = []
    for case, values in summaries.items():
        first, last = values["dev_first_observed"], values["dev_last_observed"]
        if first and last and first["step"] != last["step"]:
            findings.append(
                f"- {case}: 같은 dev{first['questions']} loss, step{first['step']} "
                f"{first['answer_nll']:.5f} → step{last['step']} {last['answer_nll']:.5f}; "
                f"관측 구간 단조 비증가={values['dev_monotone_nonincreasing']}.\n"
            )
    if epoch_metrics.get("P0") and epoch_metrics.get("P1"):
        findings.append(
            f"- 전체 dev1K 정확도: P0={epoch_metrics['P0']['accuracy']:.4f}, "
            f"P1={epoch_metrics['P1']['accuracy']:.4f}. NLL과 별도로 해석한다.\n"
        )
    pending = [c for c in LABELS if c not in summaries or summaries[c]["status"] != "complete"]
    if pending:
        findings.append(f"- 미완료 조건: {', '.join(pending)}. 완료 조건과 같은 예산으로 비교하기 이르다.\n")
    report = (
        "학습 loss 진단\nSnapshot UTC: " + timestamp.isoformat() + "\n\n" + stream.getvalue() + "\n해석\n"
        "- 앞/뒤100step은 서로 다른 QA다. 배치 난도와 순서 때문에 raw train loss는 흔들린다.\n"
        "- 과적합/학습 상태는 같은 dev256문항의 추세를 함께 본다. 전체 dev1K 값은 이 곡선에 섞지 않았다.\n"
        + "".join(findings)
        + "- Gradient norm은 clipping 전 수치다. Threshold1을 넘는 비율이 높으며, 특히 P1에서 clipping이 강하게 작용한다.\n"
        "- NaN/Inf 또는 zero gradient 업데이트가 있는지는 statistics.json에 집계했다.\n"
        "- 후반 LR은 cosine schedule로0에 가까워져 plateau만으로 충분한 최적 수렴을 단정하지 않는다.\n"
        "- EOS가 loss에 포함되므로 loss 감소가 시각 이해/정확도 개선을 직접 입증하지 않는다.\n"
        "- 학습 코드/설정/패키지는 변경하지 않았다. 별도 plotting 환경에서 CPU로 로그만 읽었다.\n"
    )
    (output / "REPORT.txt").write_text(report)
    print(
        json.dumps(
            {"output": str(output), "as_of_utc": timestamp.isoformat(), "summaries": summaries}, indent=2
        )
    )


if __name__ == "__main__":
    main()
