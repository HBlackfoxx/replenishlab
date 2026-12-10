"""Score the framework's policies on InventoryBench, an external benchmark.

Run with:  python examples/score_on_inventorybench.py PATH/TO/InventoryBench

InventoryBench (https://github.com/TianyiPeng/InventoryBench, MIT licence) is
not shipped with this project and nothing here downloads it: clone it
yourself and pass its folder. It holds 1,320 lost-sales games of about fifty
periods. A policy sees five past demands and then orders once a period; its
score is the share of the perfect-foresight reward it earns, between 0 and 1.

The benchmark's demand moves, so each policy is re-fitted at every period: an
item profile is fitted to the last few demands and to the arrivals seen so
far, and the policy (tuned by simulation on that profile when it has
parameters) gives one order. The analytic newsvendor rule takes a few
seconds for the whole benchmark, a tuned base-stock rule about three minutes
and a tuned capped base-stock rule more than half an hour.

With --out, each policy's decisions are written in the benchmark's submission
layout, so that its own evaluation script can score the same orders.
"""

import argparse
import time
from pathlib import Path

from replenishlab.evaluate.inventorybench import (
    BATCHES,
    Recalibrated,
    load_instances,
    play,
    summary,
    write_submission,
)

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("benchmark", type=Path, help="the cloned InventoryBench folder")
parser.add_argument(
    "--policy",
    action="append",
    help="newsvendor, base_stock, capped_base_stock ...; repeat for several",
)
parser.add_argument("--window", type=int, default=8, help="how many recent demands to fit")
parser.add_argument("--out", type=Path, help="folder for the submissions")
arguments = parser.parse_args()

instances = load_instances(arguments.benchmark / "benchmark")
print(f"{len(instances)} instances")
short = [batch.replace("_trajectory/lead_time_", ", L=") for batch in BATCHES]
print(f"{'policy':20s} overall  " + "  ".join(f"{name:>20s}" for name in short))
for name in arguments.policy or ["newsvendor", "base_stock"]:
    started = time.perf_counter()
    game = play(instances, Recalibrated(name, window=arguments.window))
    scores = summary(game.scores())
    cells = "  ".join(f"{scores['batches'][batch]['score']:20.4f}" for batch in BATCHES)
    seconds = time.perf_counter() - started
    print(f"{name:20s} {scores['overall_score']:.4f}  {cells}  ({seconds:,.0f} s)")
    if arguments.out is not None:
        write_submission(arguments.out / name, game)
