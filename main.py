"""CLI: Instanz(en) laden, loesen, Loesung schreiben, optional pruefen.

Beispiele:
    python main.py data/dataset/skillvrp_n50_v2_s3_k0.0_1.txt
    python main.py data/dataset/skillvrp_n50_v2_s3_k0.0_1.txt --check
    python main.py --all --check
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from heuristic import solve
from instance import load_instance

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "dataset"
CHECKER = PROJECT_DIR / "data" / "checker.py"
SOL_DIR = PROJECT_DIR / "solutions"


def run_one(instance_path: Path, check: bool = False) -> int:
    """Loest eine Instanz, schreibt die Loesung und gibt den Profit zurueck."""
    inst = load_instance(str(instance_path))

    t0 = time.perf_counter()
    sol = solve(inst)
    elapsed = time.perf_counter() - t0

    ok, errors = sol.is_feasible()
    SOL_DIR.mkdir(exist_ok=True)
    sol_path = SOL_DIR / f"{inst.name}.sol.txt"
    sol.write(str(sol_path))

    status = "feasible" if ok else "INFEASIBLE"
    print(f"{inst.name:38s} | Profit {sol.objective():7d} | "
          f"besucht {len(sol.visited):4d}/{inst.num_customers:<4d} | "
          f"{elapsed:6.2f}s | {status}")
    if not ok:
        for e in errors[:5]:
            print(f"    ! {e}")

    if check:
        _run_checker(instance_path, sol_path)

    return sol.objective()


def _run_checker(instance_path: Path, sol_path: Path) -> None:
    """Ruft den mitgelieferten checker.py als unabhaengige Pruefung auf."""
    proc = subprocess.run(
        [sys.executable, str(CHECKER), str(instance_path), str(sol_path)],
        capture_output=True, text=True,
    )
    tag = "OK" if proc.returncode == 0 else "FAIL"
    print(f"    checker[{tag}]: {proc.stdout.strip()}")
    if proc.returncode != 0 and proc.stderr.strip():
        print(f"    checker[stderr]: {proc.stderr.strip()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prize-Collecting Skill-VRP Heuristik")
    parser.add_argument("instance", nargs="?", help="Pfad zu einer Instanzdatei")
    parser.add_argument("--all", action="store_true",
                        help="alle Instanzen in data/dataset loesen")
    parser.add_argument("--check", action="store_true",
                        help="Loesung anschliessend mit data/checker.py pruefen")
    args = parser.parse_args()

    if args.all:
        instances = sorted(DATA_DIR.glob("*.txt"),
                           key=lambda p: int(p.name.split("_")[1][1:]))  # nach n sortieren
        total = 0
        for path in instances:
            total += run_one(path, check=args.check)
        print(f"\nGesamtprofit ueber {len(instances)} Instanzen: {total}")
    elif args.instance:
        run_one(Path(args.instance), check=args.check)
    else:
        parser.error("Bitte eine Instanzdatei angeben oder --all verwenden.")


if __name__ == "__main__":
    main()
