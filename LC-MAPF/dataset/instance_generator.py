import cloudpickle
import os
import numpy as np

from pogema import pogema_v0
from pogema_toolbox.create_env import Environment
from pogema_toolbox.generators.maze_generator import MazeGenerator, MazeRangeSettings
from pogema_toolbox.generators.random_generator import MapRangeSettings as RandomRangeSettings, generate_map

try:
    from dataset.house_generator import HouseGenerator, HouseRangeSettings
except ImportError:
    from pogema_toolbox.generators.house_generator import HouseGenerator, HouseRangeSettings

def make_pogema_house_instance(num_agents, max_episode_steps=256, width_min=10, width_max=20, height_min=10, height_max=20, obstacle_ratio_min=4,
                               obstacle_ratio_max=8, remove_edge_ratio_min=4, remove_edge_ratio_max=10, on_target='nothing', map_seed=None, scenario_seed=None):
    rng = np.random.default_rng()
    settings_gen = HouseRangeSettings(width_min=width_min, width_max=width_max,
                                     height_min=height_min, height_max=height_max,
                                     obstacle_ratio_min=obstacle_ratio_min,
                                     obstacle_ratio_max=obstacle_ratio_max,
                                     remove_edge_ratio_min=remove_edge_ratio_min,
                                     remove_edge_ratio_max=remove_edge_ratio_max,
                                     )
    if map_seed is None:
        map_seed = rng.integers(np.iinfo(np.int64).max)
    house = HouseGenerator.generate(**settings_gen.sample(seed=map_seed))
    if scenario_seed is None:
        scenario_seed = rng.integers(np.iinfo(np.int64).max)
    env_cfg = Environment(
        num_agents=num_agents,
        observation_type="MAPF",
        max_episode_steps=max_episode_steps,
        map=house,
        with_animation=False,
        on_target=on_target,
        seed=scenario_seed,
        collision_system='soft'
    )
    env = pogema_v0(env_cfg)
    env_cfg.map_name = f'house-seed-{str(map_seed)}-scenario-{str(scenario_seed)}'
    return env

def make_pogema_maze_instance(num_agents, max_episode_steps=256, size_min=17, size_max=21, wall_components_min=4,
                              wall_components_max=8, on_target='nothing', map_seed=None, scenario_seed=None):
    rng = np.random.default_rng()

    settings_gen = MazeRangeSettings(width_min=size_min, width_max=size_max,
                                     height_min=size_max, height_max=size_max,
                                     wall_components_min=wall_components_min,
                                     wall_components_max=wall_components_max,
                                     )
    if map_seed is None:
        map_seed = rng.integers(np.iinfo(np.int64).max)
    maze = MazeGenerator.generate_maze(**settings_gen.sample(seed=map_seed))
    if scenario_seed is None:
        scenario_seed = rng.integers(np.iinfo(np.int64).max)
    env_cfg = Environment(
        num_agents=num_agents,
        observation_type="MAPF",
        max_episode_steps=max_episode_steps,
        map=maze,
        with_animation=False,
        on_target=on_target,
        seed=scenario_seed,
        collision_system='soft'
    )

    env = pogema_v0(env_cfg)
    env_cfg.map_name = f'maze-seed-{str(map_seed)}-scenario-{str(scenario_seed)}'
    return env


def make_pogema_random_instance(num_agents, max_episode_steps=256, size_min=17, size_max=21, on_target='nothing', map_seed=None,
                                scenario_seed=None):
    rng = np.random.default_rng()
    settings_gen = RandomRangeSettings(width_min=size_min, width_max=size_max, height_min=size_max, height_max=size_max)
    if map_seed is None:
        map_seed = rng.integers(np.iinfo(np.int64).max)
    maze = generate_map(settings_gen.sample(map_seed))
    if scenario_seed is None:
        scenario_seed = rng.integers(np.iinfo(np.int64).max)
    env_cfg = Environment(
        num_agents=num_agents,
        observation_type="MAPF",
        max_episode_steps=max_episode_steps,
        map=maze,
        with_animation=False,
        on_target=on_target,
        seed=scenario_seed,
        collision_system='soft'
    )

    env = pogema_v0(env_cfg)
    env_cfg.map_name = f'random-seed-{str(map_seed)}-scenario-{str(scenario_seed)}'
    return env

def make_pogema_custom_instance(code_path, num_agents, max_episode_steps=256, on_target='nothing', map_seed=None, scenario_seed=None):
    if not os.path.exists(code_path):
        raise ValueError(f'code_path {code_path} does not exist')

    with open(code_path, 'rb') as f:
        code = cloudpickle.load(f)

    map_generator = code

    rng = np.random.default_rng()

    if map_seed is None:
        map_seed = rng.integers(np.iinfo(np.int64).max)

    # height = rng.choice([28, 30, 32, 40])
    # width = rng.choice([28, 30, 32, 40])
    size = rng.choice([24, 26, 28, 30, 32])
    width = size
    height = size
    maze = map_generator(map_seed, width, height)

    env_cfg = Environment(
        num_agents=num_agents,
        observation_type="MAPF",
        max_episode_steps=max_episode_steps,
        map=maze,
        with_animation=False,
        on_target=on_target,
        seed=scenario_seed,
        collision_system='soft'
    )

    env = pogema_v0(env_cfg)
    env_cfg.map_name = f'custom-seed-{str(map_seed)}-scenario-{str(scenario_seed)}'

    return env
