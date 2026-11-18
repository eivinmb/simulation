import sys

import numpy as np

from agent import Agent
from kinematics import BLOCK, Matrix, Vector
from qp import qp
from setup import Setup, initialize_simulation

DEFAULT_SETUP = "egersted_paperet/egersted.json"


def setting(simulation: Setup, name: str, default: float) -> float:
    # These are all plain numbers, and dict.get with a default is awkward to
    # type when the dictionary's value type is Any, as a parsed JSON file's is.
    return float(simulation[name]) if name in simulation else default


def nominal_input(agent: Agent, simulation: Setup) -> Vector:
    # The nominal controller drives at the goal and ignores safety.
    #
    # With a double integrator the input is an acceleration, so a purely
    # proportional law has nothing to dissipate: the agent sails past the goal
    # and oscillates about it forever. The damping term is what settles it,
    # and 2*sqrt(gain) is the critically damped choice.
    gain = float(simulation["gain"])
    command = gain * (agent.goal_position - agent.position)
    if agent.model == "double_integrator":
        damping = setting(simulation, "damping", 2.0 * np.sqrt(gain))
        command = command - damping * agent.velocity

    # max_speed bounds the input, which in this model is an acceleration, not
    # a speed. Nothing here limits how fast the agent ends up going.
    size = float(np.linalg.norm(command))
    if size > agent.max_speed:
        command = command * agent.max_speed / size
    return command


def barrier_row(agent: Agent, simulation: Setup) -> tuple[Vector, float]:
    # The CBF condition reduced to one row, a . u >= b.
    gamma = float(simulation["gamma"])
    if agent.model != "double_integrator":
        # hdot = grad(h) . u, so the input is already in the first derivative.
        return agent.grad_h(), -gamma * agent.h()

    # With a double integrator hdot = grad(h) . v carries no input at all:
    # L_g h = 0, and no choice of u can satisfy the first-order condition when
    # it bites. The standard answer is to differentiate once more. Taking
    #
    #   psi = hdot + gamma * h
    #
    # as the barrier, the condition psidot >= -gamma2 * psi does contain u:
    #
    #   grad(h) . u  >=  -gamma2 * psi - v' H v - gamma * grad(h) . v
    #
    # Worth being clear about the price. The set this certifies is no longer
    # {h >= 0} but the smaller set where psi >= 0 as well, so an agent heading
    # for the boundary has to start braking well before it, and how early is
    # set by gamma rather than by anything physical.
    gradient, velocity = agent.grad_h(), agent.velocity
    h_dot = float(gradient @ velocity)
    psi = h_dot + gamma * agent.h()
    curvature = float(velocity @ agent.hess_h() @ velocity)
    gamma2 = setting(simulation, "gamma2", gamma)
    return gradient, -gamma2 * psi - curvature - gamma * h_dot


def filtered_input(agent: Agent, simulation: Setup) -> tuple[Vector, bool]:
    # The nominal controller wants the goal and ignores safety. The QP hands
    # back the closest input that satisfies the barrier row.
    return qp(
        nominal_input(agent, simulation),
        *barrier_row(agent, simulation),
        agent.max_speed,
    )


def run(
    setup_file: str,
) -> tuple[Vector, dict[str, Matrix], dict[str, int], Setup]:
    agents, setup_data = initialize_simulation(setup_file)
    simulation = setup_data["simulation"]
    dt = simulation["dt"]
    steps = int(simulation["duration"] / dt)

    time = np.arange(steps + 1) * dt
    positions = {agent.name: np.zeros((steps + 1, BLOCK)) for agent in agents}
    infeasible = {agent.name: 0 for agent in agents}
    for agent in agents:
        positions[agent.name][0] = agent.position

    for k in range(steps):
        for agent in agents:
            u, feasible = filtered_input(agent, simulation)
            infeasible[agent.name] += not feasible
            agent.step(u, dt)
            positions[agent.name][k + 1] = agent.position

    return time, positions, infeasible, setup_data


if __name__ == "__main__":
    setup_file = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SETUP
    time, positions, infeasible, setup_data = run(setup_file)
    for name, track in positions.items():
        print(
            f"{name:7} start {track[0]}  end {track[-1]}  "
            f"infeasible steps {infeasible[name]}"
        )
