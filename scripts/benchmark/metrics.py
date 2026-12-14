#!/usr/bin/env python3
"""Pure trajectory and interaction metrics shared by all evaluators."""

from __future__ import annotations

import itertools
from typing import Any, Iterable, Sequence

MOVES: tuple[tuple[int, int], ...] = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
MOVE_TO_ACTION = {move: index for index, move in enumerate(MOVES)}


def path_to_actions(path: Sequence[Sequence[Sequence[int]]]) -> list[list[int]]:
    actions: list[list[int]] = []
    for current, following in zip(path, path[1:]):
        joint = []
        for before, after in zip(current, following):
            delta = (int(after[0]) - int(before[0]), int(after[1]) - int(before[1]))
            if delta not in MOVE_TO_ACTION:
                raise ValueError(f"Illegal path delta: {delta}")
            joint.append(MOVE_TO_ACTION[delta])
        actions.append(joint)
    return actions


def validate_joint_path(
    grid: Sequence[Sequence[int]],
    starts: Sequence[Sequence[int]],
    goals: Sequence[Sequence[int]],
    path: Sequence[Sequence[Sequence[int]]],
    require_goal: bool = True,
) -> None:
    if not path:
        raise ValueError("Empty path")
    normalized_starts = [list(map(int, point)) for point in starts]
    if [list(map(int, point)) for point in path[0]] != normalized_starts:
        raise ValueError("Path does not begin at starts")
    agent_count = len(starts)
    height, width = len(grid), len(grid[0])
    for timestep, joint in enumerate(path):
        if len(joint) != agent_count:
            raise ValueError(f"Wrong agent count at timestep {timestep}")
        points = [tuple(map(int, point)) for point in joint]
        if len(set(points)) != agent_count:
            raise ValueError(f"Vertex collision at timestep {timestep}")
        for x, y in points:
            if not (0 <= x < height and 0 <= y < width) or grid[x][y]:
                raise ValueError(f"Blocked position {(x, y)} at timestep {timestep}")
        if timestep:
            previous = [tuple(map(int, point)) for point in path[timestep - 1]]
            for index, (before, after) in enumerate(zip(previous, points)):
                if abs(before[0] - after[0]) + abs(before[1] - after[1]) > 1:
                    raise ValueError(f"Illegal move for agent {index} at timestep {timestep}")
            for left, right in itertools.combinations(range(agent_count), 2):
                if previous[left] == points[right] and previous[right] == points[left] and previous[left] != previous[right]:
                    raise ValueError(f"Edge swap at timestep {timestep}")
    if require_goal and [list(map(int, point)) for point in path[-1]] != [list(map(int, point)) for point in goals]:
        raise ValueError("Path does not finish at goals")



def summarize_trajectory(positions, actions, goals, step_limit):
    """Reference SoC convention used by the submitted evaluation.

    Each agent starts at cost one; its cost is updated after each step away
    from its goal. This matches the frozen benchmark's cost convention.
    """
    goals = [tuple(map(int, goal)) for goal in goals]
    costs = [1] * len(goals)
    first_arrival = [0 if tuple(start) == goal else None
                     for start, goal in zip(positions[0], goals)]
    for timestep, joint in enumerate(positions[1:], 1):
        for index, point in enumerate(joint):
            if tuple(point) != goals[index]:
                costs[index] = timestep + 1
            elif first_arrival[index] is None:
                first_arrival[index] = timestep
    completed = [tuple(point) == goal for point, goal in zip(positions[-1], goals)]
    return {
        "success": all(completed),
        "individual_success_rate": sum(completed) / len(completed),
        "soc_hmagat": sum(costs),
        "makespan": max(first_arrival) if all(completed) else None,
    }
