import argparse
from multiprocessing import Manager, Pool
import os
from pathlib import Path
import shutil
import sys
import threading
import time
import pickle

import pyarrow as pa
import pyarrow.ipc as ipc
from tqdm import tqdm

# Add project root to Python path
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from lacam.inference import LacamInference, LacamInferenceConfig

from dataset.instance_generator import (
    make_pogema_custom_instance,
    make_pogema_house_instance,
    make_pogema_maze_instance,
    make_pogema_random_instance,
)

DEFAULT_MAX_EPISODE_STEPS = 128


def save_to_arrow_with_grid(gt_actions, grid, starts, targets, seeds, filepath):
    schema = pa.schema([
        ('gt_actions', pa.list_(pa.list_(pa.int8()))),
        ('grid', pa.list_(pa.list_(pa.int8()))),
        ('starts', pa.list_(pa.list_(pa.int8()))),
        ('targets', pa.list_(pa.list_(pa.int8()))),
        ('seeds', pa.int64())
    ])
    gt_actions_col = pa.array(gt_actions, type=pa.list_(pa.list_(pa.int8())))
    grid_col = pa.array(grid, type=pa.list_(pa.list_(pa.int8())))
    starts_col = pa.array(starts, type=pa.list_(pa.list_(pa.int8())))
    targets_col = pa.array(targets, type=pa.list_(pa.list_(pa.int8())))
    seeds_col = pa.array(seeds, type=pa.int64())
    table = pa.Table.from_arrays([gt_actions_col, grid_col, starts_col, targets_col, seeds_col], schema=schema)
    if not os.path.exists(os.path.dirname(filepath)):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "wb") as f:
        with ipc.new_file(f, schema) as writer:
            writer.write(table)

def get_solved_instance(env):
    if os.path.exists("lacam/liblacam.so"):
        lacam_lib_path = "lacam/liblacam.so"
    elif os.path.exists("LC-MAPF/lacam/liblacam.so"):
        lacam_lib_path = "LC-MAPF/lacam/liblacam.so"
    else:
        raise ValueError("Lacam library not found")

    expert_algo = LacamInference(LacamInferenceConfig(
        time_limit=10,
        timeouts=[10],
        lacam_lib_path=lacam_lib_path,
    ))
    observations, *_ = env.reset()

    # `env` may be wrapped (e.g. by pogema metrics such as SumOfCostsAndMakespanMetric),
    # in which case `grid_config` lives on the underlying unwrapped environment.
    base_env = getattr(env, "unwrapped", env)
    max_episode_steps = getattr(
        getattr(base_env, "grid_config", None),
        "max_episode_steps",
        DEFAULT_MAX_EPISODE_STEPS,
    )

    actions, grid, starts, targets = expert_algo.get_full_solution(
        observations,
        max_episode_steps,
    )
    return actions, grid, starts, targets


def make_env_with_seed(instance_type, code_path, num_agents, max_episode_steps, seed):
    cfg = {
        "num_agents": num_agents,
        "max_episode_steps": max_episode_steps,
        "map_seed": seed,
        "scenario_seed": seed,
        "on_target": "nothing",
    }

    if instance_type == 'custom':
        cfg["code_path"] = code_path

    if instance_type == 'mazes':
        return make_pogema_maze_instance(**cfg)
    elif instance_type == 'random':
        return make_pogema_random_instance(**cfg)
    elif instance_type == 'house':
        return make_pogema_house_instance(**cfg)
    elif instance_type == 'custom':
        return make_pogema_custom_instance(**cfg)
    else:
        raise ValueError(f"Unknown instance_type: {instance_type}")

def run_worker(code_path, seeds, worker_id, instance_type, data_per_file, num_agents,
               dataset_path, files_per_worker, max_retry, progress_dict=None,
               save_failed=False, failed_folder='lacam_failed', code_id=None):
    all_gt_actions = []
    all_grids = []
    all_starts = []
    all_targets = []
    all_seeds = []
    total_generated = 0
    instances_processed = 0
    unsolved_instances = 0

    # Determine folder path based on instance type
    if instance_type == 'mazes':
        folder = f"{dataset_path}/mazes"
    elif instance_type == 'random':
        folder = f"{dataset_path}/random"
    elif instance_type == 'house':
        folder = f"{dataset_path}/house"
    elif instance_type == 'custom':
        folder = f"{dataset_path}/custom_map"
    else:
        raise ValueError(f"Unknown instance_type: {instance_type}")

    # Initialize progress
    if progress_dict is not None:
        progress_dict[worker_id] = {
            'files': 0,
            'total_files': files_per_worker,
            'instances': 0,
            'unsolved_instances': 0
        }

    seed_idx = 0
    num_seeds = len(seeds)

    # Iterate over seeds with explicit index so that retries which bump
    # `current_seed` do not interfere with the outer progression.
    while seed_idx < num_seeds and total_generated < files_per_worker:
        base_seed = seeds[seed_idx]

        attempts = 0
        current_seed = base_seed
        solved = False

        while attempts < max_retry and not solved:
            env = make_env_with_seed(
                instance_type=instance_type,
                code_path=code_path,
                num_agents=num_agents,
                max_episode_steps=DEFAULT_MAX_EPISODE_STEPS,
                seed=current_seed,
            )

            try:
                gt_actions, grid, starts, targets = get_solved_instance(env)
            except OverflowError:
                attempts += 1
                unsolved_instances += 1
                if attempts >= max_retry:
                    # Give up on this base seed and propagate the error.
                    raise
                # Try again with a next seed.
                current_seed += 1
                continue

            instances_processed += 1
            solved = True

        if gt_actions is None:
            if save_failed:
                save_dir = os.path.join(project_root, failed_folder)
                if code_id is not None:
                    save_dir = os.path.join(save_dir, code_id)
                else:
                    save_dir = os.path.join(save_dir, instance_type)
                os.makedirs(save_dir, exist_ok=True)

                failed_data = {
                    'map_array': grid,
                    'agent_starts_xy': starts,
                    'agent_targets_xy': targets,
                    'seed': current_seed
                }
                save_path = os.path.join(save_dir, f'failed_seed_{current_seed}.pickle')
                with open(save_path, 'wb') as f:
                    pickle.dump(failed_data, f)

            unsolved_instances += 1
            seed_idx += 1
            continue

        all_gt_actions.append(gt_actions)
        all_grids.append(grid)
        all_starts.append(starts)
        all_targets.append(targets)
        # Save the actual seed that produced this instance.
        all_seeds.append(current_seed)
        if len(all_gt_actions) >= data_per_file:
            save_to_arrow_with_grid(all_gt_actions[:data_per_file], all_grids[:data_per_file], all_starts[:data_per_file], all_targets[:data_per_file], all_seeds[:data_per_file], f"{folder}/part_{worker_id}_{total_generated}.arrow")
            all_gt_actions = all_gt_actions[data_per_file:]
            all_grids = all_grids[data_per_file:]
            all_starts = all_starts[data_per_file:]
            all_targets = all_targets[data_per_file:]
            all_seeds = all_seeds[data_per_file:]
            total_generated += 1

            # Update progress based on files generated
            if progress_dict is not None:
                progress_dict[worker_id] = {
                    'files': total_generated,
                    'total_files': files_per_worker,
                    'instances': instances_processed,
                    'unsolved_instances': unsolved_instances
                }

        seed_idx += 1

    # Mark as completed
    if progress_dict is not None:
        progress_dict[worker_id] = {
            'files': total_generated,
            'total_files': files_per_worker,
            'instances': instances_processed,
            'unsolved_instances': unsolved_instances,
            'completed': True
        }

    return total_generated, instances_processed

def run_worker_wrapper(args_tuple):
    """Wrapper function to unpack arguments for imap"""
    return run_worker(*args_tuple)

def progress_monitor(progress_dict, num_workers, bars, mode):
    """Monitor progress and either update tqdm bars or print simple progress."""
    # Track last reported file counts to avoid duplicate prints in default mode.
    last_files = {worker_id: -1 for worker_id in range(num_workers)}

    while True:
        all_completed = True
        for worker_id in range(num_workers):
            if worker_id in progress_dict:
                progress = progress_dict[worker_id]

                if mode == "tqdm":
                    bars[worker_id].n = progress['files']
                    bars[worker_id].set_postfix({
                        'instances': progress['instances'],
                        'unsolved': progress['unsolved_instances']
                    })
                    bars[worker_id].refresh()
                elif mode == "default":
                    files = progress['files']
                    total_files = progress.get('total_files', 0)
                    if files != last_files[worker_id]:
                        last_files[worker_id] = files
                        print(
                            f"Worker {worker_id}: {files}/{total_files} files "
                            f"(instances={progress['instances']}, unsolved={progress['unsolved_instances']})",
                            flush=True,
                        )

                if not progress.get('completed', False):
                    all_completed = False
            else:
                # Worker hasn't started yet
                all_completed = False

        if all_completed and len(progress_dict) == num_workers:
            break

        # Default mode does not need very frequent updates.
        time.sleep(0.1 if mode == "tqdm" else 1.0)

    # Final update for tqdm bars
    if mode == "tqdm":
        for worker_id in range(num_workers):
            if worker_id in progress_dict:
                progress = progress_dict[worker_id]
                bars[worker_id].n = progress['files']
                bars[worker_id].refresh()

def main():
    parser = argparse.ArgumentParser(description="Collect MAPF data.")
    parser.add_argument('--instance_type', choices=['mazes', 'random', 'house', 'custom'], default='mazes', help='Type of instance to generate: mazes or random or house or custom')
    parser.add_argument('--data_per_file', type=int, default=2**10, help='Number of data samples per file')
    parser.add_argument('--num_agents', type=int, default=32, help='Number of agents')
    parser.add_argument('--path', type=str, default='gt_data_mapf', help='Path to save the gt data')
    parser.add_argument('--workers', type=int, default=1, help='Number of worker processes')
    parser.add_argument('--total_files', type=int, default=512, help='Total number of files to generate')
    parser.add_argument('--code_id', type=str, default=None, help='map_generator id')
    parser.add_argument('--max_retry', type=int, default=5, help='Max retries per seed on initialization failures')
    parser.add_argument('--verbose', choices=['tqdm', 'default', 'false'], default='default', help="Verbosity mode")
    parser.add_argument('--save_failed', action='store_true', default=False, help='Save failed LaCAM scenarios')
    parser.add_argument('--failed_folder', type=str, default='lacam_failed', help='Path to save failed LaCAM scenarios')
    parser.add_argument('--source_dir', type=str, default='../results', help='Directory containing the code_id folders')
    args = parser.parse_args()

    files_per_worker, extra_files = divmod(args.total_files, args.workers)
    seeds = [i for i in range(128, 1000000*args.workers)]
    seeds_per_worker = len(seeds) // args.workers

    # Create shared progress dictionary only if monitoring is enabled
    manager = Manager()
    use_monitor = args.verbose != 'false'
    progress_dict = manager.dict() if use_monitor else None

    code_id = args.code_id
    code_path = None

    if args.instance_type == 'custom':
        if args.code_id is None:
            raise ValueError('code_id is required for custom instance type')

        code_id = args.code_id

        results_path = Path(f"{args.source_dir}/{code_id}/")

        code_path = results_path / "custom_map.pickle"

        if not os.path.exists(code_path):
            raise ValueError(f'code_path {code_path} does not exist')

    # Prepare worker arguments as tuples
    worker_args = [
        (
            code_path,
            seeds[i * seeds_per_worker:(i + 1) * seeds_per_worker],
            i,
            args.instance_type,
            args.data_per_file,
            args.num_agents,
            args.path,
            files_per_worker + (i < extra_files),
            args.max_retry,
            progress_dict,
            args.save_failed,
            args.failed_folder,
            code_id,
        )
        for i in range(args.workers)
    ]

    # Create progress bars and start monitor thread depending on verbosity
    bars = []
    monitor_thread = None
    if args.verbose == 'tqdm':
        for worker_id in range(args.workers):
            bar = tqdm(
                total=files_per_worker + (worker_id < extra_files),
                desc=f"Worker {worker_id}",
                position=worker_id,
                leave=True,
                unit="file"
            )
            bars.append(bar)

        monitor_thread = threading.Thread(
            target=progress_monitor,
            args=(progress_dict, args.workers, bars, 'tqdm'),
            daemon=True
        )
        monitor_thread.start()
    elif args.verbose == 'default':
        monitor_thread = threading.Thread(
            target=progress_monitor,
            args=(progress_dict, args.workers, bars, 'default'),
            daemon=True
        )
        monitor_thread.start()

    # Run workers
    with Pool(args.workers) as p:
        results = list(p.imap_unordered(run_worker_wrapper, worker_args))

    # Wait for monitor to finish, if it was started
    if monitor_thread is not None:
        monitor_thread.join(timeout=1.0)

    # Close all progress bars
    for bar in bars:
        bar.close()

    # Print summary
    total_files = sum(files for files, _ in results)
    total_instances = sum(instances for _, instances in results)
    print(f"\nCompleted: {total_files} files generated from {total_instances} instances processed")

if __name__ == "__main__":
    main()
