"""Plot G1 commanded and measured forward velocity from a CSV log."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "csv_path",
        nargs="?",
        default="../data/g1_velocity_log.csv",
        help="Path to g1_velocity_log.csv",
    )
    parser.add_argument(
        "--output",
        default="../figures/g1_velocity_tracking.png",
        help="Output figure path",
    )
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    csv_path = Path(args.csv_path).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()

    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    with csv_path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError(f"CSV contains no samples: {csv_path}")

    required = {"sim_time", "cmd_vx", "actual_vx"}
    missing = required.difference(rows[0])
    if missing:
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")

    sim_time = [float(row["sim_time"]) for row in rows]
    cmd_vx = [float(row["cmd_vx"]) for row in rows]
    actual_vx = [float(row["actual_vx"]) for row in rows]

    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 5))
    plt.plot(sim_time, cmd_vx, label="Target velocity", linewidth=2)
    plt.plot(sim_time, actual_vx, label="Actual velocity", linewidth=2)
    plt.xlabel("Simulation Time (s)")
    plt.ylabel("Forward Velocity (m/s)")
    plt.title("G1 Velocity Tracking Performance")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    print(f"Plot saved to: {output_path}")

    if not args.no_show:
        plt.show()
    else:
        plt.close()


if __name__ == "__main__":
    main()
