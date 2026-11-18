from collections.abc import Callable
from typing import Any

import numpy as np

from agent import Agent
from kinematics import Vector
from setup import Setup

SAMPLES = 32

# One transition out of the setup file: from, to, guard, subject, and whatever
# else that guard reads. Plain JSON, so a plain dictionary.
Transition = dict[str, Any]

# A guard reads the subject, the partner it was given if it needs one, and its
# own transition for thresholds. Every guard in the registry has this shape.
Guard = Callable[[Agent, Agent | None, Transition], bool]


# A guard is a predicate on the continuous state that decides whether one
# named transition fires. It is written against the agent's *geometric*
# barrier, never against the composite H, because the mode is what decides
# which H applies. Guarding on H would close the definition in a circle.
def blocked(subject: Agent, partner: Agent | None, spec: Transition) -> bool:
    # The straight line to the goal passes through somewhere the subject
    # cannot be. The goal itself has to be safe first, or the subject is not
    # blocked but doomed, and no carrier can help with that.
    start, goal = subject.position, subject.goal_position
    if subject.h_at(goal) < 0.0:
        return False
    return any(
        subject.h_at(start + (goal - start) * s) < 0.0
        for s in np.linspace(0.0, 1.0, spec.get("samples", SAMPLES))
    )


def reachable(subject: Agent, partner: Agent | None, spec: Transition) -> bool:
    return not blocked(subject, partner, spec)


def coincident(
    subject: Agent, partner: Agent | None, spec: Transition
) -> bool:
    # Close enough to count as mounted. Squared on both sides: there is no
    # square root to be non-differentiable at zero, which is where the
    # mounted case lives.
    #
    # This is the one guard that needs a second agent, so a transition using
    # it has to name one. Every guard takes the same three arguments, which
    # means the signature cannot say that, and this line does instead.
    if partner is None:
        raise ValueError('guard "coincident" needs a partner, named by "with"')
    offset = subject.position - partner.position
    return float(offset @ offset) <= spec.get("distance", 0.1) ** 2


GUARDS: dict[str, Guard] = {
    "blocked": blocked,
    "reachable": reachable,
    "coincident": coincident,
}


class Automaton:
    # The discrete half of the hybrid system. The mode is stored state, not a
    # function of the current position, and that is the whole point: a
    # transition is a triple (from, to, guard), so you leave a mode only when
    # that mode's own exit guard fires.
    #
    # Recomputing the best-fitting mode every step instead looks equivalent
    # and is not. Drifting apart would then silently un-mount the pair, and
    # the pair would chatter at the mount radius forever. With a real
    # automaton the drift stays a safety question -- H sinks and the QP has to
    # answer for it -- which is where this construction should be examined.
    def __init__(self, mode: str, transitions: list[Transition]) -> None:
        self.mode = mode
        self.transitions = transitions

    def update(self, agents: list[Agent]) -> tuple[str, str] | None:
        # Transitions out of the current mode only, first match wins, so the
        # order in the setup file is the priority order. Returns the
        # transition taken, or None.
        by_name = {agent.name: agent for agent in agents}
        for spec in self.transitions:
            if spec["from"] != self.mode:
                continue
            subject = by_name[spec["subject"]]
            partner = by_name.get(spec.get("with", ""))
            if GUARDS[spec["guard"]](subject, partner, spec):
                taken = (self.mode, spec["to"])
                self.mode = spec["to"]
                return taken
        return None


def make_automaton(setup_data: Setup, agents: list[Agent]) -> Automaton:
    # Single integrator only, for now, and deliberately loudly so.
    #
    # Nothing in the automaton itself cares about the model: modes, guards and
    # transitions are the discrete layer and know nothing of f and g. What is
    # missing is everything below. Once a mode also chooses f_q and g_q, or
    # carries a collaborative term, the barrier row has to be built per mode,
    # and with a double integrator that row is a second-order condition whose
    # cross terms have to be worked out. Until then this would run and quietly
    # mean nothing, which is worse than refusing.
    transitions = setup_data.get("transitions", [])
    others = [a.name for a in agents if a.model != "single_integrator"]
    if transitions and others:
        raise NotImplementedError(
            f"the automaton is single-integrator only for now, and {others} "
            "are not. Drop the transitions, or switch the model back."
        )
    return Automaton(setup_data.get("initial_mode", "individual"), transitions)


def targets(
    agents: list[Agent], mode_spec: dict[str, Any]
) -> dict[str, Vector]:
    # What each agent aims at in this mode. The mode changes the nominal
    # controller, and only the nominal controller: "goal" names either another
    # agent, meaning go and fetch it, or another agent's goal, meaning take it
    # there. Said nothing, an agent pursues its own goal.
    #
    # Worth being clear about what this means. The rendezvous is not produced
    # by the barrier. No CBF ever asked the turtle to fetch the hare; a mode
    # switch did. The barrier only certifies the result afterwards.
    by_name = {agent.name: agent for agent in agents}
    chosen: dict[str, Vector] = {}
    for agent in agents:
        goal = mode_spec.get(agent.name, {}).get("goal")
        if goal is None:
            chosen[agent.name] = agent.goal_position
        elif goal.endswith(".goal"):
            chosen[agent.name] = by_name[goal[: -len(".goal")]].goal_position
        else:
            chosen[agent.name] = by_name[goal].position
    return chosen
