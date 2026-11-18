import json
from typing import Any

from agent import Agent
from barriers import make_barrier

# The parsed setup file, handed around whole: run parameters, agents, modes,
# transitions and environment all live in it, so nothing downstream needs a
# default of its own. It stays a plain dictionary because it is plain JSON.
Setup = dict[str, Any]


def read_setup_file(setup_file: str) -> Setup:
    with open(setup_file, "r") as f:
        setup_data = json.load(f)
    return setup_data


def load_agents(setup_data: Setup) -> list[Agent]:
    environment = setup_data["environment"]
    agents = []
    for name in setup_data["agents"]:
        spec = setup_data[name]
        # initial_velocity is read as the agent's speed limit: the hare is
        # faster than the turtle, and that difference is the heterogeneity.
        agents.append(
            Agent(
                name=name,
                model=spec["model"],
                initial_position=spec["initial_position"],
                initial_velocity=spec["initial_velocity"],
                goal_position=spec["goal_position"],
                max_speed=spec["max_speed"],
                barrier=make_barrier(spec["unsafe_in"], environment),
            )
        )
    return agents


def initialize_simulation(setup_file: str) -> tuple[list[Agent], Setup]:
    # The whole setup file is handed back, not just the agents: the run
    # parameters, the environment and the title all live in it, so nothing
    # downstream needs a default of its own.
    setup_data = read_setup_file(setup_file)
    agents = load_agents(setup_data)
    return agents, setup_data
