import sys

import numpy as np

from agent import Agent
from automaton import Automaton, make_automaton, spec_for, targets
from collaboration import certified_by
from hocbf import MAX_DEGREE
from kinematics import BLOCK, Matrix, Vector
from qp import qp
from setup import Setup, initialize_simulation

DEFAULT_SETUP = "egersted_paperet/egersted.json"

# One line of the transition log: when it fired, whose mode moved, and from
# where to where. Per agent now, since the modes are.
Event = tuple[float, str, tuple[str, str]]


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


def higher_order_row(agent: Agent, tuning: Setup) -> tuple[Vector, float]:
    # No input reaches h in one derivative, so h is not a CBF for these
    # dynamics and the condition has to be differentiated further. The
    # iteration lives in hocbf.py and follows the derivation exactly:
    #
    #   B_0 = h,    B_{k+1} = L_f B_k + gamma_k B_k    while L_g B_k = 0
    #
    # stopping at the first level where the input appears. Nothing is
    # assembled by hand here, and no Hessian: sympy differentiates, and the
    # relative degree is whatever the iteration counted.
    #
    # Worth being clear about the price. The set this certifies is no longer
    # {h >= 0} but the smaller set where every B_k >= 0 as well, so an agent
    # heading for the boundary has to start braking well before it, and how
    # early is set by the gains rather than by anything physical.
    gamma = float(tuning["gamma"])
    gamma2 = setting(tuning, "gamma2", gamma)
    return agent.own_row([gamma] + [gamma2] * MAX_DEGREE)


def block(index: int) -> slice:
    return slice(BLOCK * index, BLOCK * (index + 1))


def composite_row(
    agent: Agent,
    agents: list[Agent],
    order: dict[str, int],
    spec: Setup,
    tuning: Setup,
) -> tuple[Vector, float, float]:
    # The CBF condition as one row over the stacked input, plus the value of
    # the composite barrier itself.
    #
    # It is built in two steps that know nothing about each other. The first
    # is geometry: where does H point, with respect to each agent's position.
    # The second is dynamics: what can each agent actually do about that,
    # given its own f and g. Collapsing the two is what made the old version
    # assume every agent was a single integrator without ever saying so.
    gamma = float(tuning["gamma"])

    # Step 1, geometry. H is a function of where things are, never of how fast
    # they are going, so every term lands on somebody's position.
    #
    # H_i = h_i + sum_j h_ij, the paper's compositional barrier. Addition,
    # with zero as the identity: safety is non-negativity, so an agent with
    # nothing to add keeps its own barrier and needs no special case.
    value = agent.h()
    wrt = {other.name: np.zeros(BLOCK) for other in agents}

    # A passenger does not actuate: g_{q,i} = 0, and its motion is its
    # carrier's. So its own barrier gradient is attributed to the carrier,
    # and step 2 routes it through the carrier's dynamics.
    mover = spec["carried_by"] if "carried_by" in spec else agent.name
    wrt[mover] += agent.grad_h()

    name = spec.get("certified_by")
    if name is not None:
        term, grad_rider, grad_carrier = certified_by(agent, agents[order[name]])
        value += term
        wrt[mover] += grad_rider
        wrt[name] += grad_carrier

    # Step 2, dynamics. Each agent turns its own dH/dp into a row block and a
    # drift term through its own f and g. No model is named here: g decides
    # whether an input reaches the barrier at all, and f carries whatever
    # moves it regardless of the input.
    #
    #   row_j = dH/dp_j . g_j|position      drift += dH/dp_j . f_j|position
    #
    # A single integrator has g|position = I and f|position = 0, so the whole
    # gradient lands on its input. A double integrator has them the other way
    # round, so it contributes drift and no row at all: its acceleration
    # cannot move its position this instant, but the velocity it already
    # carries is moving the barrier right now.
    row = np.zeros(BLOCK * len(agents))
    drift = 0.0
    for other in agents:
        gradient = wrt[other.name]
        drift += float(gradient @ other.f(other.x)[:BLOCK])
        row[block(order[other.name])] = gradient @ other.g(other.x)[:BLOCK, :]

    if np.any(row) or not any(np.any(g) for g in wrt.values()):
        # Either an input reaches the barrier, or there is no barrier to
        # reach: the identity CBF h = 0 has no gradient and constrains
        # nothing, which is precisely why it is in the formalism.
        return row, -gamma * value - drift, value

    # A real barrier that no input reaches. Relative degree two.
    if name is not None:
        raise NotImplementedError(
            "the second-order condition is derived for an agent's own "
            f"barrier, not for a composite one, and {agent.name} has both. "
            "The cross terms v' hess(h) v for each agent have to be worked "
            "out before this case can run."
        )
    own_a, b = higher_order_row(agent, tuning)
    row[block(order[mover])] = own_a
    return row, b, value


def step_all(
    agents: list[Agent], setup_data: Setup, hybrid: Automaton, dt: float
) -> tuple[bool, list[tuple[str, str, str]]]:
    # One step of the hybrid system: the discrete state moves first, then the
    # continuous problem the new mode defines is solved.
    #
    # Every input is computed from the same state, and only then does anyone
    # move. Stepping one agent before filtering the next lets the second see a
    # state that does not exist yet -- harmless while they are independent,
    # wrong the moment a row spans both of them.
    transitions = hybrid.update(agents, dt)
    modes = setup_data.get("modes", {})
    simulation = setup_data["simulation"]
    order = {agent.name: i for i, agent in enumerate(agents)}
    chosen = targets(agents, modes, hybrid.modes)

    nominal = np.concatenate(
        [
            nominal_input(a, tuning_for(simulation, a.model), chosen[a.name])
            for a in agents
        ]
    )
    limits = np.concatenate([np.full(BLOCK, a.max_speed) for a in agents])
    rows = []
    # Mounting is a jump, not a limit. The paper's pairwise CBF, eq (14), is
    # defined as -h_r(x_t) only where x_r = x_t exactly and zero everywhere
    # else, so the term means nothing at all until the two coincide. Freeze
    # whatever offset the rendezvous happened to leave and the composite
    # H_r = x_r^2 - x_t^2 turns negative the moment the pair crosses the
    # midline, and the QP stops the carrier dead in the water.
    #
    # So the pair is made to coincide when it mounts. That is the jump map of
    # the hybrid system, and the paper does not mention having one.
    #
    # The carrier moves to the rider, not the other way round. The rider is
    # the one that is stuck, and it is stuck at a place that means something:
    # its own boundary, h = 0. Moving it to wherever the carrier happened to
    # stop would shift it off that boundary by the mount tolerance -- in the
    # wrong direction if the carrier approached from the safe side, which
    # hands the pair a margin it did not earn and makes the exit guard true
    # the instant the mode is entered.
    by_name = {agent.name: agent for agent in agents}
    for name, _, after in transitions:
        entered = modes.get(after, {}).get(name, {})
        if "carried_by" in entered:
            carrier = by_name[entered["carried_by"]]
            carrier.x[:BLOCK] = by_name[name].position

    riders = {
        a.name: spec_for(modes, hybrid.modes, a.name)["carried_by"]
        for a in agents
        if "carried_by" in spec_for(modes, hybrid.modes, a.name)
    }

    if simulation.get("enforce_safety", True):
        rows = [
            composite_row(
                a,
                agents,
                order,
                spec_for(modes, hybrid.modes, a.name),
                tuning_for(simulation, a.model),
            )
            for a in agents
        ]

        # A row with no gradient reaches no input at all, so when it is
        # satisfied it constrains nothing and is dropped. That is the identity
        # CBF h = 0: it is in the formalism precisely so that it can disappear.
        rows = [row for row in rows if np.any(row[0]) or row[1] > 0.0]
        if len(rows) > 1:
            raise NotImplementedError(
                f"{len(rows)} active rows, and the exact QP solves one. "
                "A second coupled row is where a real solver has to come in."
            )

    if rows:
        velocity, feasible = qp(nominal, rows[0][0], rows[0][1], limits)
    else:
        velocity, feasible = np.clip(nominal, -limits, limits), True

    for i, agent in enumerate(agents):
        agent.step(velocity[block(i)], dt)

    # A passenger's position is its carrier's, which is what being carried
    # means. Done after the step and against the carrier's *position* rather
    # than its input, so it holds whatever model the carrier has: copying the
    # input would only mean "same velocity" for a single integrator.
    for name, carrier in riders.items():
        by_name[name].x[:BLOCK] = by_name[carrier].position
    return feasible, transitions


def run(
    setup_file: str,
) -> tuple[Vector, dict[str, Matrix], int, list[Event], Setup]:
    agents, setup_data = initialize_simulation(setup_file)
    hybrid = make_automaton(setup_data, agents)
    simulation = setup_data["simulation"]
    dt = simulation["dt"]
    steps = int(simulation["duration"] / dt)

    time = np.arange(steps + 1) * dt
    positions = {agent.name: np.zeros((steps + 1, BLOCK)) for agent in agents}
    for agent in agents:
        positions[agent.name][0] = agent.position

    # Feasibility is a property of the system now, not of an agent: one row
    # over one stacked input either has an admissible answer or it does not.
    infeasible = 0
    log: list[Event] = []
    for k in range(steps):
        feasible, transitions = step_all(agents, setup_data, hybrid, dt)
        infeasible += not feasible
        for name, before, after in transitions:
            log.append((k * dt, name, (before, after)))
        for agent in agents:
            positions[agent.name][k + 1] = agent.position

    return time, positions, infeasible, log, setup_data


if __name__ == "__main__":
    setup_file = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SETUP
    time, positions, infeasible, log, setup_data = run(setup_file)
    for name, track in positions.items():
        print(f"{name:7} start {track[0]}  end {track[-1]}")
    for when, name, (before, after) in log:
        print(f"t={when:5.2f}  {name:7} {before} -> {after}")
    print(f"infeasible steps {infeasible} of {len(time) - 1}")
