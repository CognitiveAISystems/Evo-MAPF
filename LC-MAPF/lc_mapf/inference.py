from pathlib import Path
from typing import Literal, Optional

import os
import torch
from pogema_toolbox.algorithm_config import AlgoBase
from pogema_toolbox.registry import ToolboxRegistry
from pogema_toolbox.run_episode import run_episode
from pydantic import Extra

from lc_mapf.model import LCMAPF, Config
from lc_mapf.training_regularization import checkpoint_uses_unmerged_lora_state
from cppimport import import_hook
from lc_mapf.observation_generator import ObservationGenerator, InputParameters

from pogema import pogema_v0, AnimationMonitor, AnimationConfig
from pogema.wrappers.metrics import RuntimeMetricWrapper, Wrapper
from pogema_toolbox.create_env import MultiMapWrapper
from lc_mapf.cs_pibt import PIBTCollisionShielding


class LCMAPFInferenceConfig(AlgoBase, extra=Extra.forbid):
    name: Literal["LC-MAPF"] = "LC-MAPF"
    num_agents: int = 13
    num_previous_actions: int = 5
    cost2go_value_limit: int = 20
    agents_radius: int = 5
    cost2go_radius: int = 5
    path_to_weights: Optional[str] = "weights/ckpt.pt"
    device: str = "cuda"
    context_size: int = 256
    repo_id: str = ''
    num_rounds: int = 4
    use_cs_pibt: bool = True


def _device_is_available(device: str) -> bool:
    if device == "cpu":
        return True
    if device == "mps":
        return torch.backends.mps.is_available()
    if device == "cuda":
        return torch.cuda.is_available()
    if device.startswith("cuda:"):
        if not torch.cuda.is_available():
            return False
        index_text = device.split(":", 1)[1]
        return index_text.isdecimal() and int(index_text) < torch.cuda.device_count()
    return True


def strip_prefix_from_state_dict(state_dict, prefix="_orig_mod."):
    """
    strips the given prefix from the keys in the state dictionary
    """
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith(prefix):
            new_key = k[len(prefix):]
            new_state_dict[new_key] = v
        else:
            new_state_dict[k] = v
    return new_state_dict


class LCMAPFInference:
    def __init__(self, cfg: LCMAPFInferenceConfig):
        self.cfg: LCMAPFInferenceConfig = cfg
        self.input_parameters = InputParameters(
            cfg.cost2go_value_limit,
            cfg.num_agents,
            cfg.num_previous_actions,
            cfg.context_size,
            cfg.cost2go_radius,
            cfg.agents_radius
        )
        self.observation_generator = None
        self.pibt_collision_shielding = None
        self.last_actions = None
        path_to_weights = Path(self.cfg.path_to_weights)

        if not _device_is_available(self.cfg.device):
            ToolboxRegistry.warning(f'{self.cfg.device} is not available, using cpu instead!')
            self.cfg.device = 'cpu'

        self.torch_generator = torch.Generator(device=self.cfg.device)
        self.torch_generator.manual_seed(0)

        checkpoint = torch.load(Path(self.cfg.path_to_weights),
                                map_location=self.cfg.device,
                                weights_only=False)
        if checkpoint_uses_unmerged_lora_state(checkpoint):
            raise ValueError(
                "LCMAPFInference cannot load an unmerged LoRA adapter checkpoint. "
                "Use a merged checkpoint saved with lora_merge_on_save=true for inference/benchmarking."
            )

        model_state_dict = strip_prefix_from_state_dict(checkpoint["model"])
        config_dict = checkpoint.get("model_args")
        config_dict["n_comm_rounds"] = cfg.num_rounds
        config = Config(**config_dict)

        self.net = LCMAPF(config)
        self.net.load_state_dict(model_state_dict, strict=False)
        self.net.to(self.cfg.device)
        self.net.eval()

    def act(self, observations, custom_num_agents=None, infos=None):
        positions = [obs["global_xy"] for obs in observations]
        goals = [obs["global_target_xy"] for obs in observations]

        state_size = len(positions)
        if self.cfg.use_cs_pibt and self.pibt_collision_shielding is None:
            self.pibt_collision_shielding = PIBTCollisionShielding(
                obstacles=observations[0]['global_obstacles'].copy().astype(int),
                starts=positions,
                goals=goals,
                seed=0,
                do_sample=True,
                dist_priorities=True
            )
        if self.observation_generator is None:
            self.observation_generator = ObservationGenerator(
                observations[0]["global_obstacles"].copy().astype(int).tolist(),
                self.input_parameters
            )
            self.observation_generator.create_agents(positions, goals)
            self.last_actions = [-1 for _ in range(len(observations))]
        self.observation_generator.update_agents(positions, goals, self.last_actions)
        inputs = self.observation_generator.generate_observations()
        tensor_obs = torch.tensor(inputs, dtype=torch.long, device=self.cfg.device)
        tensor_obs = tensor_obs[None, :, :]

        agent_chat_ids = self.observation_generator.get_agents_ids_in_observations()
        agent_chat_ids = torch.tensor(agent_chat_ids, dtype=torch.long, device=self.cfg.device)
        agent_chat_ids = agent_chat_ids[None, :, :]

        if self.cfg.use_cs_pibt:
            action_probs = torch.squeeze(self.net.get_action_probs(obs=tensor_obs, agent_chat_ids=agent_chat_ids)).cpu()
            if action_probs.dim() == 1:
                action_probs = action_probs.unsqueeze(0)
            actions = self.pibt_collision_shielding(action_probs)
        else:
            actions = torch.squeeze(self.net.act(obs=tensor_obs, agent_chat_ids=agent_chat_ids)).tolist()
            if not isinstance(actions, list):
                actions = [actions]

        self.last_actions = actions.copy()
        return actions

    def reset_states(self):
        self.observation_generator = None
        self.pibt_collision_shielding = None
        self.torch_generator.manual_seed(0)


class CollisionsWrapper(Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.agent_collisions = 0
        self.obstacle_collisions = 0

    def _get_grid_env(self):
        """
        Unwrap nested pogema wrappers to find the base env that exposes
        'grid' and 'grid_config' attributes. Newer pogema versions wrap
        the environment with metric wrappers like SumOfCostsAndMakespanMetric,
        which do not define these attributes directly.
        """
        env = self.env
        # Avoid infinite loops in case of unexpected wrapper cycles.
        for _ in range(10):
            if hasattr(env, "grid") and hasattr(env, "grid_config"):
                return env
            if not hasattr(env, "env"):
                break
            env = env.env
        return None

    def step(self, actions):
        desired_actions = actions.copy()
        observations, rewards, terminated, truncated, infos = self.env.step(actions)
        base_env = self._get_grid_env()
        if base_env is not None:
            for i in range(len(observations)):
                if actions[i] != desired_actions[i]:
                    x = base_env.grid.positions_xy[i][0] + base_env.grid_config.MOVES[desired_actions[i]][0]
                    y = base_env.grid.positions_xy[i][1] + base_env.grid_config.MOVES[desired_actions[i]][1]
                    if base_env.grid.obstacles[x][y] == 1:
                        self.obstacle_collisions += 1
                    else:
                        self.agent_collisions += 1
        if all(terminated) or all(truncated):
            infos[0]["metrics"]["a_collisions"] = self.agent_collisions
            infos[0]["metrics"]["o_collisions"] = self.obstacle_collisions
        return observations, rewards, terminated, truncated, infos

    def reset(self, **kwargs):
        self.agent_collisions = 0
        self.obstacle_collisions = 0
        observations, info = self.env.reset(**kwargs)
        return observations, info


class LcMapfAnimationMonitor(AnimationMonitor):
    """
    Custom animation monitor that adds num_agents to the SVG filename so that
    runs with different agent counts do not overwrite each other's files.
    """

    @staticmethod
    def pick_name(grid_config, episode_idx=None, zfill_ep=5):
        gc = grid_config
        name = "pogema"
        if episode_idx is not None:
            name += f"-ep{str(episode_idx).zfill(zfill_ep)}"
        if gc:
            if getattr(gc, "map_name", None):
                name += f"-{gc.map_name}"
            if getattr(gc, "seed", None) is not None:
                name += f"-seed{gc.seed}"
            # key difference from the default implementation: include num_agents
            if getattr(gc, "num_agents", None) is not None:
                name += f"-n{gc.num_agents}"
        else:
            name += "-render"
        return name + ".svg"


def create_eval_env(config):
    env = pogema_v0(grid_config=config)
    env = MultiMapWrapper(env)
    env = CollisionsWrapper(env)
    # Prefer explicit animation_dir (so callers can control where files go),
    # otherwise fall back to config.with_animation / default toolbox behavior.
    animation_dir = getattr(config, "animation_dir", None)
    if animation_dir:
        os.makedirs(animation_dir, exist_ok=True)
        env = LcMapfAnimationMonitor(
            env,
            AnimationConfig(directory=animation_dir, save_every_idx_episode=1),
        )
    elif getattr(config, "with_animation", False):
        env = LcMapfAnimationMonitor(env, AnimationConfig(save_every_idx_episode=None))
    env = RuntimeMetricWrapper(env)
    return env


def main():
    from pogema_toolbox.create_env import Environment

    env = create_eval_env(Environment(size=8, num_agents=2, seed=42, observation_type='MAPF'))
    algo = LCMAPFInference(LCMAPFInferenceConfig(path_to_weights='../weights/ckpt.pt'))
    results = run_episode(env, algo)
    print(results)


if __name__ == '__main__':
    main()
