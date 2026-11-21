from collections.abc import Callable
from typing import Any

import numpy as np

from agent import Agent
from kinematics import BLOCK, Vector
from setup import Setup

SAMPLES = 32

# The paper's q1: carrying out your own task, alone. Every agent starts here
# unless the setup file says otherwise, because collaboration is what the
# automaton has to be driven into, never where it begins.
#
# The three names are the paper's own, from figures 2 and 3: individual task
# (q1), collaboration setup (q2), collaborative act (q3).
DEFAULT_MODE = "individual_task"

# One transition out of the setup file: from, to, guard, subject, and whatever
# else that guard reads. Plain JSON, so a plain dictionary.
Transition = dict[str, Any]

# A guard reads the subject, the partner it was given if it needs one, its own
# transition for thresholds, and the sampling period, because the paper's
# conditions look one of those ahead. Every guard has this shape.
Guard = Callable[[Agent, Agent | None, Transition, float], bool]


def lookahead(subject: Agent, dt: float) -> float:
    # The paper's event-triggered signal, eq (8) and (9): where the individual
    # barrier lands one sampling period from now, along the input being
    # applied right now.
    #
    #   h_i(x_i) + <grad h_i(x_i), f_i(x_i, u_i)> dt
    #
    # Only the position block of xdot reaches h, since h is a function of
    # position alone. One step of warning and no more, which is the point:
    # the agent carries out its own task until danger is a sample away.
    rate = subject.f(subject.x) + subject.g(subject.x) @ subject.u
    return subject.h() + float(subject.grad_h() @ rate[:BLOCK]) * dt


def imminent(
    subject: Agent, partner: Agent | None, spec: Transition, dt: float
) -> bool:
    # Figure 3, the q1 -> q2 trigger: this agent predicts it will be unsafe at
    # the next sample, so it asks for help.
    return lookahead(subject, dt) < 0.0


def recovered(
    subject: Agent, partner: Agent | None, spec: Transition, dt: float
) -> bool:
    # Figure 3, leaving q3: safe now, and not about to stop being. The paper
    # writes h_i + min{0, <grad h_i, f_i> dt} >= 0, and the min is what makes
    # moving away from danger count as merely safe instead of as credit.
    return subject.h() >= 0.0 and lookahead(subject, dt) >= 0.0


# A guard is a predicate on the continuous state that decides whether one
# named transition fires. It is written against the agent's *geometric*
# barrier, never against the composite H, because the mode is what decides
# which H applies. Guarding on H would close the definition in a circle.
def blocked(
    subject: Agent, partner: Agent | None, spec: Transition, dt: float
) -> bool:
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


def reachable(
    subject: Agent, partner: Agent | None, spec: Transition, dt: float
) -> bool:
    return not blocked(subject, partner, spec, dt)


def coincident(
    subject: Agent, partner: Agent | None, spec: Transition, dt: float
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


def stalled(
    subject: Agent, partner: Agent | None, spec: Transition, dt: float
) -> bool:
    # The agent has stopped moving, is sitting on its own barrier, and is not
    # where it wanted to go. That is being stuck, and it is a different
    # question from the one eq (9) asks.
    #
    # Eq (9) predicts a violation one sample ahead, which only ever happens to
    # an agent that runs at the boundary without slowing down -- relative
    # degree one, where the filter has to stop it dead. Give the same agent a
    # second-order condition and it brakes smoothly to rest exactly at h = 0,
    # violates nothing, predicts nothing, and waits there forever.
    #
    # Figure 6(a) in the paper describes the rabbit as "stuck at the boundary
    # of the land subdomain". This is that sentence. It holds whatever the
    # relative degree, because it reads the motion that actually happened
    # rather than the motion the barrier was about to forbid.
    rate = subject.f(subject.x) + subject.g(subject.x) @ subject.u
    moving = float(np.linalg.norm(rate[:BLOCK]))
    remaining = float(np.linalg.norm(subject.goal_position - subject.position))
    return (
        moving <= spec.get("speed", 0.05)
        and remaining > spec.get("tolerance", 0.1)
        and subject.h() <= spec.get("margin", 1e-3)
    )


GUARDS: dict[str, Guard] = {
    "stalled": stalled,
    "imminent": imminent,
    "recovered": recovered,
    "coincident": coincident,
    # Kept because they read the whole path to the goal rather than one step,
    # which is a different and far more anticipatory question than the paper
    # asks. Useful for showing what changes when the trigger changes.
    "blocked": blocked,
    "reachable": reachable,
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
    # Each agent carries its own mode. The paper's transition conditions are
    # quantified over the whole team, so strictly it has one mode for the
    # system -- but its notation is f_{q,i}, g_{q,i}, H_{q,i}, indexed by agent
    # as well, and with more than two agents one shared mode cannot be right:
    # one pair collaborating would drag every bystander into q2 with them.
    #
    # "subject" is whose mode moves. "about" is whose state the guard reads,
    # and defaults to the subject. They differ exactly where the paper writes
    # an existential: the turtle leaves q1 because the *hare* is in trouble.
    def __init__(
        self,
        modes: dict[str, str],
        transitions: list[Transition],
        cycle: list[str],
    ) -> None:
        self.modes = modes
        self.transitions = transitions
        self.cycle = cycle

        # How long each agent has been in its current mode. A transition may
        # ask for a minimum with "after", which is the dwell time every
        # hybrid system needs and this paper never mentions.
        #
        # Without one, a mode whose exit guard already holds at the moment of
        # entry is left on the very next step. That is not hypothetical: a
        # rider that brakes to rest exactly on its own boundary mounts at
        # h = 0, and "safe now and not getting worse" is true immediately.
        self.since = {name: 0.0 for name in modes}

    def next_mode(self, mode: str) -> str:
        # Figure 2 in the paper is a ring: individual task -> collaboration
        # setup -> collaborative act -> individual task. Declaring the ring
        # once and letting a transition say only which mode it leaves means
        # the cycle is stated in one place instead of inferred from six
        # arrows, and it closes by construction rather than because somebody
        # remembered to write the last one. A transition may still name "to"
        # explicitly, for a branch off the ring.
        if mode not in self.cycle:
            raise ValueError(
                f"mode {mode!r} is not on the cycle {self.cycle}, so there is "
                'no next mode. Name "to" on the transition, or list it.'
            )
        return self.cycle[(self.cycle.index(mode) + 1) % len(self.cycle)]

    def update(
        self, agents: list[Agent], dt: float
    ) -> list[tuple[str, str, str]]:
        # Transitions out of each agent's own current mode, first match wins
        # per agent, so the order in the setup file is the priority order. An
        # agent moves at most once per step; taking two would skip a mode
        # whose entry nobody ever read. Returns (agent, from, to) for each.
        by_name = {agent.name: agent for agent in agents}
        taken: list[tuple[str, str, str]] = []
        moved: set[str] = set()
        for name in self.since:
            self.since[name] += dt
        for spec in self.transitions:
            name = spec["subject"]
            if name in moved or spec["from"] != self.modes[name]:
                continue
            if self.since[name] < spec.get("after", 0.0):
                continue
            about = by_name[spec["about"] if "about" in spec else name]
            partner = by_name.get(spec.get("with", ""))
            if GUARDS[spec["guard"]](about, partner, spec, dt):
                current = self.modes[name]
                to = spec["to"] if "to" in spec else self.next_mode(current)
                taken.append((name, current, to))
                self.modes[name] = to
                self.since[name] = 0.0
                moved.add(name)
        return taken


def make_automaton(setup_data: Setup, agents: list[Agent]) -> Automaton:
    # Nothing here cares about the dynamics model. Modes, guards and
    # transitions are the discrete layer and know nothing of f and g, and the
    # barrier row now reads both off each agent, so no model has to be
    # refused at the door.
    transitions = setup_data.get("transitions", [])
    # The head of the cycle is where the ring starts, which is the individual
    # task, which is where every agent begins. "initial_mode" overrides it
    # with one name for everybody or a name per agent, but it rarely should:
    # collaboration is what the automaton is driven into, never where it
    # opens.
    cycle = setup_data.get("cycle", [])
    start = cycle[0] if cycle else DEFAULT_MODE
    initial = setup_data.get("initial_mode", start)
    if isinstance(initial, str):
        modes = {agent.name: initial for agent in agents}
    else:
        modes = {a.name: initial.get(a.name, start) for a in agents}
    return Automaton(modes, transitions, cycle)


def spec_for(modes: Setup, current: dict[str, str], name: str) -> Setup:
    # One agent's entry in the mode *it* is in. Every lookup downstream goes
    # through here, so no caller has to remember that the modes are per agent.
    return modes.get(current.get(name, DEFAULT_MODE), {}).get(name, {})


def targets(
    agents: list[Agent], modes: Setup, current: dict[str, str]
) -> dict[str, Vector]:
    # What each agent aims at, read from its own mode. The mode changes the
    # nominal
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
        goal = spec_for(modes, current, agent.name).get("goal")
        if goal is None:
            chosen[agent.name] = agent.goal_position
        elif goal.endswith(".goal"):
            chosen[agent.name] = by_name[goal[: -len(".goal")]].goal_position
        else:
            chosen[agent.name] = by_name[goal].position
    return chosen
