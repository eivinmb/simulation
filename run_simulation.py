import sys

import numpy as np

from agent import Agent
from automaton import Automaton, make_automaton, spec_for, targets
from collaboration import certified_by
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


def block(index: int) -> slice:
    return slice(BLOCK * index, BLOCK * (index + 1))


def composite_row(
    agent: Agent,
    agents: list[Agent],
    order: dict[str, int],
    spec: Setup,
    tuning: Setup,
) -> tuple[Vector, float]:
    # H_i = h_i + sum_j h_ij, the paper's compositional barrier. Addition, with
    # zero as the identity: safety is non-negativity, so an agent with nothing
    # to add keeps its own barrier and needs no special case written for it.
    #
    # The agent's own row comes from barrier_row and is whatever order its
    # model needs. The collaborative term is added on top, and its gradient
    # lands on the *partner's* block, because h_ij depends on the partner's
    # position and with g = I that is the partner's velocity. One barrier, one
    # row, two agents' inputs -- still one row, so still one multiplier.
    own_a, b = barrier_row(agent, tuning)
    gradient = np.zeros(BLOCK * len(agents))

    # g_{q,i} = 0 for a passenger. The paper indexes the dynamics on the mode
    # in eq (10) and then never uses it, but this is what it is for: while
    # carried, the rider does not actuate at all. Its motion is the carrier's,
    # so its own barrier gradient multiplies the *carrier's* input, not its
    # own. That one move is the whole difference between a rider and an agent
    # being asked nicely to keep pace.
    mine = block(order[spec["carried_by"] if "carried_by" in spec else agent.name])
    gradient[mine] += own_a

    name = spec.get("certified_by")
    if name is None:
        return gradient, b

    if agent.model != "single_integrator":
        raise NotImplementedError(
            "the collaborative term is written in first order, so it is "
            f"single-integrator only for now, and {agent.name} is not."
        )
    term, grad_rider, grad_carrier = certified_by(agent, agents[order[name]])
    gradient[mine] += grad_rider
    gradient[block(order[name])] += grad_carrier
    return gradient, b - float(tuning["gamma"]) * term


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
    # So the rider is reset onto the carrier when it mounts. That is the jump
    # map of the hybrid system, and the paper does not mention having one.
    by_name = {agent.name: agent for agent in agents}
    for name, _, after in transitions:
        entered = modes.get(after, {}).get(name, {})
        if "carried_by" in entered:
            by_name[name].x[:BLOCK] = by_name[entered["carried_by"]].position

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
        # A passenger is integrated along its carrier's input. No snap to the
        # carrier's position: whatever offset the pair mounted with is frozen,
        # which is honest about the fact that mounting never made them equal.
        source = order[riders[agent.name]] if agent.name in riders else i
        agent.step(velocity[block(source)], dt)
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
