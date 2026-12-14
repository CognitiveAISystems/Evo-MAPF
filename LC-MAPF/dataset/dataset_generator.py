import math
import pyarrow as pa
import pyarrow.ipc as ipc
import os
import numpy as np
from pogema import GridConfig
import argparse
from multiprocessing import Pool
import sys
from pathlib import Path
# Add project root to Python path
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from cppimport import import_hook
from lc_mapf.observation_generator import ObservationGenerator, InputParameters

def save_to_arrow(inputs, gt_actions, agents_in_obs, filepath):
    # inputs: List[timestep][agent][int8] - [int8] is observation
    # gt_actions: List[timestep][agent][int8] - [int8] is list of actions (length 10)
    # agents_in_obs: List[timestep][agent][int8] - [int8] is list of agents in observation (variable length)
    schema = pa.schema([
        ('input_tensors', pa.list_(pa.list_(pa.int8()))),
        ('gt_actions', pa.list_(pa.list_(pa.int8()))),
        ('agents_in_obs', pa.list_(pa.list_(pa.int8())))
    ])

    input_tensors_col = pa.array(inputs, type=pa.list_(pa.list_(pa.int8())))
    gt_actions_col = pa.array(gt_actions, type=pa.list_(pa.list_(pa.int8())))
    agents_in_obs_col = pa.array(agents_in_obs, type=pa.list_(pa.list_(pa.int8())))
    table = pa.Table.from_arrays([input_tensors_col, gt_actions_col, agents_in_obs_col], schema=schema)

    if not os.path.exists(os.path.dirname(filepath)):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "wb") as f:
        with ipc.new_file(f, schema) as writer:
            writer.write(table)

def get_data_from_file(file_path):
    with pa.memory_map(file_path) as source:
        table = pa.ipc.open_file(source).read_all()
        gt_actions = table["gt_actions"].to_pylist()
        grid = table["grid"].to_pylist()
        starts = table["starts"].to_pylist()
        targets = table["targets"].to_pylist()
        seeds = table["seeds"].to_pylist()
    return gt_actions, grid, starts, targets, seeds

def generate_observations(gt_actions, grid, starts, targets):
    observation_generator = ObservationGenerator(grid, InputParameters(20, 13, 5, 256, 5, 5))
    observation_generator.create_agents(starts, targets)
    observation_generator.update_agents(starts, targets, [-1 for _ in range(len(starts))])
    # Accumulate per-timestep lists
    observations = []  # List[t][agent][...]
    actions = []       # List[t][agent][a0,a1,a2,...,a9] (10 actions)
    agents_in_obs = [] # List[t][agent][int8] - [int8] is list of agents in observation (variable length)
    positions = starts
    moves = GridConfig().MOVES
    for i in range(len(gt_actions)):
        current_observations = observation_generator.generate_observations()
        observations.append(current_observations)
        num_agents = len(current_observations)
        timestep_actions = []
        for agent_idx in range(num_agents):
            # Create action tuple with 10 actions (a0 through a9)
            action_tuple = []
            for j in range(10):
                if i + j < len(gt_actions):
                    action_tuple.append(gt_actions[i + j][agent_idx])
                else:
                    action_tuple.append(0)  # Pad with 0 if beyond available timesteps
            timestep_actions.append(action_tuple)
        actions.append(timestep_actions)
        agents_in_obs.append(observation_generator.get_agents_ids_in_observations())
        positions = [[positions[j][0] + moves[gt_actions[i][j]][0], positions[j][1] + moves[gt_actions[i][j]][1]] for j in range(len(positions))]
        observation_generator.update_agents(positions, targets, gt_actions[i])
    return observations, actions, agents_in_obs

def run_worker(files, log_path, dataset_path, samples_per_file, worker_id):
    # Buffers hold timesteps
    all_observations = []  # List[t][agent][...]
    all_actions = []       # List[t][agent][a0,a1,a2,...,a9] (10 actions)
    all_agents_in_obs = [] # List[t][agent][int8] - [int8] is list of agents in observation (variable length)
    part_id = 0
    for file in files:
        file_path = os.path.join(log_path, file)
        gt_actions, grid, starts, targets, seeds = get_data_from_file(file_path)
        for i in range(len(gt_actions)):
            observations, actions, agents_in_obs = generate_observations(gt_actions[i], grid[i], starts[i], targets[i])
            all_observations.extend(observations)
            all_actions.extend(actions)
            all_agents_in_obs.extend(agents_in_obs)
            if len(all_observations) >= samples_per_file:
                save_to_arrow(all_observations[:samples_per_file], all_actions[:samples_per_file], all_agents_in_obs[:samples_per_file], os.path.join(dataset_path, f"part_{worker_id}_{part_id}.arrow"))
                all_observations = all_observations[samples_per_file:]
                all_actions = all_actions[samples_per_file:]
                all_agents_in_obs = all_agents_in_obs[samples_per_file:]
                part_id += 1
        print(f"{file} processed")

def __main__():
    parser = argparse.ArgumentParser(description='Generate dataset')
    parser.add_argument('--log_path', type=str, default='gt_data_mapf/mazes', help='Path to the logs')
    parser.add_argument('--dataset_path', type=str, default='dataset/mazes', help='Path to the dataset')
    parser.add_argument('--samples_per_file', type=int, default=1000, help='Number of samples per file')
    parser.add_argument('--workers', type=int, default=1, help='Number of workers')
    args = parser.parse_args()
    file_path = args.log_path
    files = os.listdir(file_path)
    print(f"found {len(files)} gt_data files")
    # Proportional boundaries include every file, even with uneven worker counts.
    worker_files = [files[i * len(files) // args.workers:(i + 1) * len(files) // args.workers]
                    for i in range(args.workers)]
    with Pool(args.workers) as p:
        p.starmap(run_worker, [(worker_files[i], args.log_path, args.dataset_path, args.samples_per_file, i) for i in range(args.workers)])
    print("DONE")

if __name__ == "__main__":
    __main__()
