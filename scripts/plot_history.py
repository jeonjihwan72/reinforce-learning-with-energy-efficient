"""Plot evaluation histories from one or more PPO training runs."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


def read_history(paths: list[Path]) -> dict[float, dict[int, tuple[float, float]]]:
    episodes = defaultdict(list)
    seen_episodes = set()
    for path in paths:
        with path.open(encoding="utf-8", newline="") as history:
            reader = csv.DictReader(history)
            for row in reader:
                try:
                    weight = float(row["energy_weight"])
                    steps = int(row["training_steps"])
                    seed = int(row["train_seed"])
                    episode = int(row["eval_episode"])
                    success = int(row["success"])
                    work = float(row["mechanical_work_j"])
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"{path}, line {reader.line_num}: invalid evaluation record") from error

                if (
                    not math.isfinite(weight) or weight < 0 or steps < 0 or episode < 1
                    or success not in (0, 1) or not math.isfinite(work) or work < 0
                ):
                    raise ValueError(f"{path}, line {reader.line_num}: invalid evaluation value")
                key = weight, steps, seed, episode
                if key in seen_episodes:
                    raise ValueError(f"{path}, line {reader.line_num}: duplicate evaluation episode {key}")
                seen_episodes.add(key)
                episodes[weight, steps, seed].append((success, work))

    if not episodes:
        raise ValueError("No evaluation episodes found in the supplied CSV files")

    # Average within each run first so that training seeds carry equal weight.
    seed_means = defaultdict(list)
    for (weight, steps, _), samples in episodes.items():
        successes, work = zip(*samples)
        seed_means[weight, steps].append((mean(successes), mean(work)))

    history_by_weight = defaultdict(dict)
    for (weight, steps), samples in seed_means.items():
        successes, work = zip(*samples)
        history_by_weight[weight][steps] = 100 * mean(successes), mean(work)
    return dict(history_by_weight)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("histories", type=Path, nargs="+", help="Evaluation history CSV files to compare")
    parser.add_argument("--output", type=Path, default=Path("evaluation_history.pdf"))
    parser.add_argument("--show", action="store_true", help="Display the plot after saving the PDF")
    args = parser.parse_args(argv)
    if args.output.suffix.lower() != ".pdf":
        parser.error("--output must end in .pdf")
    try:
        history = read_history(args.histories)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    import matplotlib

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    with plt.rc_context({"font.size": 8, "pdf.fonttype": 42}):
        figure, (success_ax, work_ax) = plt.subplots(
            2, 1, sharex=True, figsize=(3.35, 3.5), layout="constrained",
        )
        markers = ("o", "s", "^", "D")
        for index, (weight, measurements) in enumerate(sorted(history.items())):
            steps = sorted(measurements)
            successes, work = zip(*(measurements[step] for step in steps))
            style = {"marker": markers[index % len(markers)], "markersize": 3, "linewidth": 1}
            success_ax.plot(steps, successes, label=rf"$\lambda_E={weight:g}$", **style)
            work_ax.plot(steps, work, **style)

        success_ax.set_ylabel("Grasp success (%)")
        success_ax.set_title("(a)", loc="left")
        success_ax.set_ylim(-4, 104)
        work_ax.set_ylabel("Mechanical work (J)")
        work_ax.set_title("(b)", loc="left")
        work_ax.set_ylim(bottom=0)
        work_ax.set_xlabel("Training steps")
        work_ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        for axis in (success_ax, work_ax):
            axis.grid(axis="y", alpha=0.25)
        handles, labels = success_ax.get_legend_handles_labels()
        figure.legend(handles, labels, loc="outside upper center", ncols=min(2, len(labels)), frameon=False)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(args.output)
        print(args.output.resolve())
        if args.show:
            plt.show()
        plt.close(figure)


if __name__ == "__main__":
    main()
