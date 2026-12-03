import json
from pathlib import Path

import matplotlib.pyplot as plt

gaps = []
errors = []
switches = []

for path in sorted(Path("results/gaps").glob("*/metrics.json")):
    metrics = json.loads(path.read_text())

    gaps.append(int(path.parent.name.split("_")[1]))
    errors.append(
        metrics["entry_count_error"]
        + metrics["exit_count_error"]
    )
    switches.append(metrics["id_switches"])

plt.figure(figsize=(9, 5))

plt.plot(gaps, errors, marker="o", label="Counting error")
plt.plot(gaps, switches, marker="s", label="ID switches")

plt.axvline(
    x=8,
    linestyle="--",
    color="gray",
    label="max_missed = 8"
)

plt.xlabel("Gap length (frames)")
plt.ylabel("Error count")
plt.title("Tracking robustness to missing detections")
plt.xticks(gaps)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("results/gap_experiment.png", dpi=300)
plt.show()