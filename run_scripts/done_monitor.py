"""Complete sequential candidate handoffs after validation and training.

Watches results/ for signal files results/<code_id>/signals/.DONE. Once the
current candidate is complete, loads its fitness and writes .DONE_END. The
list-based implementation also handles stale completed entries conservatively,
but the supported experiment contract has one evolution writer and one active
candidate transition at a time.

Usage:
    python run_scripts/done_monitor.py [--poll-interval 30]
"""

import argparse
import json
import logging
import os
import time
from pathlib import Path
from datetime import datetime


def get_pending_code_ids(results_dir: Path) -> list[str]:
    """Return code_ids that have .DONE but NOT .DONE_END yet."""
    pending = []
    if not results_dir.exists():
        return pending

    for entry in results_dir.iterdir():
        if not entry.is_dir():
            continue
        # Skip non-code-id directories (e.g. best_results, results_all)
        signals_dir = entry / "signals"
        if not signals_dir.exists():
            continue

        done_flag = signals_dir / ".DONE"
        done_end_flag = signals_dir / ".DONE_END"

        if done_flag.exists() and not done_end_flag.exists():
            pending.append(entry.name)

    return pending


def get_unfinished_code_ids(results_dir: Path) -> list[str]:
    """Return code_ids that have signals/ dir but NO .DONE yet (still running)."""
    unfinished = []
    if not results_dir.exists():
        return unfinished

    for entry in results_dir.iterdir():
        if not entry.is_dir():
            continue
        signals_dir = entry / "signals"
        if not signals_dir.exists():
            continue

        done_flag = signals_dir / ".DONE"
        done_end_flag = signals_dir / ".DONE_END"

        if not done_flag.exists() and not done_end_flag.exists():
            unfinished.append(entry.name)

    return unfinished


def load_fitness(results_dir: Path, code_id: str) -> float | None:
    """Load fitness from results/<code_id>/results.json."""
    results_path = results_dir / code_id / "results.json"
    if not results_path.exists():
        logging.warning("results.json not found for code_id=%s at %s", code_id, results_path)
        return None
    try:
        with open(results_path, "r") as f:
            data = json.load(f)
        return data.get("fitness", None)
    except (json.JSONDecodeError, IOError) as e:
        logging.warning("Failed to read %s for code_id=%s: %s", results_path, code_id, e)
        return None


def process_batch(results_dir: Path, pending_code_ids: list[str]):
    """Compare fitness across all pending code_ids, write .DONE_END signals."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    logging.info("Processing batch of %d code_ids: %s", len(pending_code_ids), pending_code_ids)

    # Load fitness for each code_id
    fitness_map: dict[str, float | None] = {}
    for code_id in pending_code_ids:
        fitness_map[code_id] = load_fitness(results_dir, code_id)

    # A promotion candidate must exceed the strict 100-unit SoC threshold.
    valid_entries = {cid: f for cid, f in fitness_map.items() if f is not None and f > 100}

    if not valid_entries:
        logging.warning("No candidate has fitness > 100; keeping the active checkpoint.")
        best_code_id = None
    else:
        best_code_id = max(valid_entries, key=valid_entries.get)
        logging.info("Best code_id: %s with fitness=%s", best_code_id, valid_entries[best_code_id])

    # Summary table
    header = f"{'code_id':<40} {'fitness':>12} {'best':>6}"
    logging.info(header)
    for code_id in pending_code_ids:
        f = fitness_map[code_id]
        is_best = code_id == best_code_id
        f_str = f"{f:.6f}" if f is not None else "N/A"
        logging.info("%s %s %s", f"{code_id:<40}", f"{f_str:>12}", "  ✓" if is_best else "")

    # Write .DONE_END signals
    for code_id in pending_code_ids:
        is_best = code_id == best_code_id
        done_end_path = results_dir / code_id / "signals" / ".DONE_END"
        with open(done_end_path, "w") as f:
            f.write("True\n" if is_best else "False\n")
            f.write(datetime.now().isoformat() + "\n")
        logging.info("Wrote %s: %s", done_end_path, "True" if is_best else "False")

    logging.info("Batch processing complete.")


def main():
    parser = argparse.ArgumentParser(description="Monitor results/ for .DONE signals and select best by fitness")
    parser.add_argument("--poll-interval", type=int, default=30, help="Polling interval in seconds (default: 30)")
    parser.add_argument("--results-dir", type=str, default=None,
                        help="Path to results directory (default: $PROJECT_ROOT/results)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [done_monitor] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    project_root = args.results_dir or os.environ.get("PROJECT_ROOT")
    if project_root is None:
        logging.error("Set PROJECT_ROOT env var or pass --results-dir")
        raise SystemExit(2)

    if args.results_dir:
        results_dir = Path(args.results_dir)
    else:
        results_dir = Path(project_root) / "results"

    logging.info("Monitoring %s for .DONE signals (poll interval: %ds)", results_dir, args.poll_interval)
    logging.info("Will select best by 'fitness' key from results.json")
    logging.info("Press Ctrl+C to stop.")

    while True:
        try:
            pending = get_pending_code_ids(results_dir)
            unfinished = get_unfinished_code_ids(results_dir)

            ts = datetime.now().strftime("%H:%M:%S")

            if not pending and not unfinished:
                logging.info("[%s] No pending or running evaluations.", ts)
            elif unfinished:
                logging.info(
                    "[%s] Waiting: %d still running, %d done. Running: %s",
                    ts,
                    len(unfinished),
                    len(pending),
                    unfinished,
                )
            elif pending and not unfinished:
                # All code_ids with signals/ dir have .DONE — process the batch
                process_batch(results_dir, pending)

            time.sleep(args.poll_interval)

        except KeyboardInterrupt:
            logging.info("Stopping monitor.")
            break
        except Exception:
            logging.exception("Fatal error in monitor loop")
            raise


if __name__ == "__main__":
    main()
