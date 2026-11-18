import sys

import numpy as np

from agent import Agent
from automaton import make_automaton, targets
from kinematics import BLOCK, Matrix, Vector
from qp import qp
from setup import Setup, initialize_simulation

DEFAULT_SETUP = "egersted_paperet/egersted.json"

# One line of the transition log: when it fired and which transition was taken.
Event = tuple[float, tuple[str, str]]


def setting(tuning: Setup, name: str, default: float) -> float:
    # These are all plain numbers, and dict.get with a default is awkward to
    # type when the dictionary's value type is Any, as a parsed JSON file's is.
    return float(tuning[name]) if name in tuning else default


def tuning_for(simulation: Setup, model: str) -> Setup:
    # The gains cannot be shared across models. The input is a velocity in one
    # and an acceleration in the other, so a class-K gain that is right for one
    # is wrong for the other by a wide margin -- gamma = 100 holds a single
    # integrator at the boundary and sends a double integrator straight
    # through it, because there the braking distance is finite.
    #
    # So each model gets its own block in the setup file, and anything it
    # leaves out falls back to the shared one. Switching "model" on an agent
    # then needs no other edit.
    return {**simulation, **simulation.get(model, {})}


def nominal_input(agent: Agent, tuning: Setup, target: Vector) -> Vector:
    # The nominal controller drives at the goal and ignores safety.
    #
    # With a double integrator the input is an acceleration, so a purely
    # proportional law has nothing to dissipate: the agent sails past the goal
    # and oscillates about it forever. The damping term is what settles it,
    # and 2*sqrt(gain) is the critically damped choice.
    # The target is passed in rather than read off the agent, because the mode
    # decides it and in a collaboration it is not always the agent's own goal.
    gain = float(tuning["gain"])
    command = gain * (target - agent.position)
    if agent.model == "double_integrator":
        damping = setting(tuning, "damping", 2.0 * np.sqrt(gain))
        command = command - damping * agent.velocity

    # max_speed bounds the input, which in this model is an acceleration, not
    # a speed. Nothing here limits how fast the agent ends up going.
    size = float(np.linalg.norm(command))
    if size > agent.max_speed:
        command = command * agent.max_speed / size
    return command


def barrier_row(agent: Agent, tuning: Setup) -> tuple[Vector, float]:
    # The CBF condition reduced to one row, a . u >= b.
    gamma = float(tuning["gamma"])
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
    gamma2 = setting(tuning, "gamma2", gamma)
    return gradient, -gamma2 * psi - curvature - gamma * h_dot


def filtered_input(
    agent: Agent, simulation: Setup, target: Vector
) -> tuple[Vector, bool]:
    # The nominal controller wants the target and ignores safety. The QP hands
    # back the closest input that satisfies the barrier row.
    tuning = tuning_for(simulation, agent.model)
    return qp(
        nominal_input(agent, tuning, target),
        *barrier_row(agent, tuning),
        agent.max_speed,
    )


def run(
    setup_file: str,
) -> tuple[Vector, dict[str, Matrix], dict[str, int], list[Event], Setup]:
    agents, setup_data = initialize_simulation(setup_file)
    hybrid = make_automaton(setup_data, agents)
    modes = setup_data.get("modes", {})
    simulation = setup_data["simulation"]
    dt = simulation["dt"]
    steps = int(simulation["duration"] / dt)

    time = np.arange(steps + 1) * dt
    positions = {agent.name: np.zeros((steps + 1, BLOCK)) for agent in agents}
    infeasible = {agent.name: 0 for agent in agents}
    for agent in agents:
        positions[agent.name][0] = agent.position

    log: list[Event] = []
    for k in range(steps):
        # The discrete state moves first, then the continuous problem the new
        # mode defines is solved. Targets are read off one state for everybody,
        # before anyone moves, so nobody chases a position that does not exist
        # yet. The filtering below is still per agent, which is fine only while
        # every row touches one agent's input; a shared row needs the inputs
        # computed together.
        transition = hybrid.update(agents)
        if transition:
            log.append((k * dt, transition))
        chosen = targets(agents, modes.get(hybrid.mode, {}))
        for agent in agents:
            u, feasible = filtered_input(agent, simulation, chosen[agent.name])
            infeasible[agent.name] += not feasible
            agent.step(u, dt)
            positions[agent.name][k + 1] = agent.position

    return time, positions, infeasible, log, setup_data


if __name__ == "__main__":
    setup_file = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SETUP
    time, positions, infeasible, log, setup_data = run(setup_file)
    for name, track in positions.items():
        print(
            f"{name:7} start {track[0]}  end {track[-1]}  "
            f"infeasible steps {infeasible[name]}"
        )
    for when, (before, after) in log:
        print(f"t={when:5.2f}  {before} -> {after}")
