"""Case 1: compositional barriers H_i(x, q_i), one mode per agent.

State: x = (p_rabbit, p_turtle, v_rabbit, v_turtle) and a mode q_i in {1, 2, 3}
for each robot. Safety is H_i >= 0. Both robots are single integrators (the
input is a velocity, v unused) or both are double integrators (the input is an
acceleration), as set by "model" in the setup file.

    python compositional.py [setup.json]
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from qp import qp

HERE = Path(__file__).resolve().parent
setup = json.loads(
    Path(sys.argv[1] if len(sys.argv) > 1 else HERE / "egersted_paperet/egersted.json").read_text()
)
sim, hare, turtle = setup["simulation"], setup["hare"], setup["turtle"]
assert hare["model"] == turtle["model"] in ("single_integrator", "double_integrator")
DOUBLE = hare["model"] == "double_integrator"
SUFFIX = "_double" if DOUBLE else ""  # keeps the two models' figures apart

water = setup["environment"]["water"]
CENTER, HALF_WIDTH = water["center"], water["width"] / 2
DT = sim["dt"]
tuning = {**sim, **sim.get(hare["model"], {})}  # the model's own block wins
GAIN, GAMMA = tuning["gain"], tuning["gamma"]
GAMMA2 = tuning.get("gamma2", GAMMA)  # second class-K gain, double integrator only
DAMPING = tuning.get("damping", 2.0 * np.sqrt(GAIN))  # critical damping
EPS = 0.1  # distance at which the robots count as together
DWELL = 0.1  # least time in q = 3 before the carry may end

goal_r = np.array(hare["goal_position"], float)
goal_t = np.array(turtle["goal_position"], float)
limits = np.repeat([hare["max_speed"], turtle["max_speed"]], 2).astype(float)

R, T = slice(0, 2), slice(2, 4)  # positions in x; the blocks of u
VR, VT = slice(4, 6), slice(6, 8)  # velocities in x


# --- Barriers ------------------------------------------------------------

def h_r(p):
    """Rabbit alone: positive on land, zero at the water's edge."""
    return (p[0] - CENTER) ** 2 - HALF_WIDTH**2


def grad_h_r(p):
    return np.array([2.0 * (p[0] - CENTER), 0.0])


HESS_h_r = np.diag([2.0, 0.0])


def H_r(x, q):
    """H_r = h_r + h_rt. The pair term -h_r(p_t) only exists in mode 3."""
    return h_r(x[R]) - h_r(x[T]) if q["r"] == 3 else h_r(x[R])


def grad_H_r(x, q):
    if q["r"] == 3:
        return np.concatenate([grad_h_r(x[R]), -grad_h_r(x[T])])
    return np.concatenate([grad_h_r(x[R]), np.zeros(2)])


def hess_H_r(x, q):
    Z = np.zeros((2, 2))
    return np.block([[HESS_h_r, Z], [Z, -HESS_h_r if q["r"] == 3 else Z]])


# The turtle is safe everywhere: its barrier is the identity H_t = 0, and it
# adds no row. So the only constraint in the team is the rabbit's.


# --- Flow: u = kappa(x, q) -------------------------------------------------

def g(q):
    """Which robot's input moves which block of the position (or velocity)."""
    G = np.eye(4)
    if q["r"] == 3:  # the rabbit is carried: it moves with the turtle's input
        G[R, R], G[R, T] = 0.0, np.eye(2)
    return G


def flow(x, u, q):
    """Single integrator: p_dot = g u. Double: p_dot = v, v_dot = g u."""
    if DOUBLE:
        return np.concatenate([x[4:], g(q) @ u])
    return np.concatenate([g(q) @ u, np.zeros(4)])


def drive(p, v, target, speed):
    command = GAIN * (target - p)
    if DOUBLE:  # the input is an acceleration: damp, or it never settles
        command = command - DAMPING * v
    size = np.linalg.norm(command)
    return command * speed / size if size > speed else command


def nominal(x, q):
    """Each robot's mode alone decides what it aims at."""
    target_r = goal_r
    target_t = {1: goal_t, 2: x[R], 3: goal_r}[q["t"]]  # fetch, then carry
    return np.concatenate(
        [
            drive(x[R], x[VR], target_r, hare["max_speed"]),
            drive(x[T], x[VT], target_t, turtle["max_speed"]),
        ]
    )


def kappa(x, q):
    """Closest input to nominal satisfying the barrier condition.

    A single integrator needs grad H . g u >= -gamma H. A double integrator
    reaches H only through its drift, so the condition is taken one
    derivative further:

        H_ddot + (gamma + gamma2) H_dot + gamma gamma2 H >= 0,

    with H_ddot = v' hess H v + grad H . g u, which is again one row in u.
    """
    grad_H, H = grad_H_r(x, q), H_r(x, q)
    row = grad_H @ g(q)
    if not DOUBLE:
        return qp(nominal(x, q), row, -GAMMA * H, limits)
    v = x[4:]
    rest = v @ hess_H_r(x, q) @ v + (GAMMA + GAMMA2) * grad_H @ v + GAMMA * GAMMA2 * H
    return qp(nominal(x, q), row, -rest, limits)


# --- Transitions: each robot leaves its own mode on its own guard ---------

def lookahead(x, q, u):
    """Where the rabbit's own barrier lands one sample ahead."""
    rate = flow(x, u, q)[R]
    return h_r(x[R]) + grad_h_r(x[R]) @ rate * DT


def imminent(x, q, u):  # q = 1 -> 2: unsafe at the next sample, ask for help
    if DOUBLE:
        # A double integrator brakes smoothly and never predicts a violation:
        # it stops on the boundary. So the trigger is being stuck there.
        stopped = np.linalg.norm(x[VR]) <= 0.05
        return stopped and h_r(x[R]) <= 1e-3 and np.linalg.norm(goal_r - x[R]) > EPS
    return lookahead(x, q, u) < 0.0


def together(x, q, u):  # q = 2 -> 3: close enough to mount
    return np.linalg.norm(x[R] - x[T]) <= EPS


def recovered(x, q, u):  # q = 3 -> 1: safe, and not about to stop being
    return h_r(x[R]) >= 0.0 and lookahead(x, q, u) >= 0.0


GUARDS = {1: imminent, 2: together, 3: recovered}


def transition(x, q, u, dwell):
    """Returns the new modes and x. Mounting is a jump: the turtle moves under the rabbit."""
    new = dict(q)
    for i in ("r", "t"):
        if q[i] == 3 and dwell < DWELL:
            continue
        if GUARDS[q[i]](x, q, u):
            new[i] = q[i] % 3 + 1
    if new["r"] == 3 and q["r"] != 3:
        x = x.copy()
        x[T] = x[R]
        x[VR] = x[VT]  # which then rides along at the turtle's velocity
    return x, new


# --- Simulate -------------------------------------------------------------

def simulate():
    x = np.concatenate(
        [hare["initial_position"], turtle["initial_position"],
         hare["initial_velocity"], turtle["initial_velocity"]]
    ).astype(float)
    q = {"r": 1, "t": 1}
    u = np.zeros(4)
    dwell, j = 0.0, 0
    history, jumps, infeasible = [], [], 0
    for k in range(round(sim["duration"] / DT) + 1):
        t = k * DT
        dwell += DT
        x, new = transition(x, q, u, dwell)
        if new != q:
            q, dwell, j = new, 0.0, j + 1
            jumps.append((t, j, dict(q)))
        u, feasible = kappa(x, q)
        history.append((t, j, dict(q), x.copy(), H_r(x, q)))
        infeasible += not feasible
        x = x + DT * flow(x, u, q)
    return history, jumps, infeasible


def plot(history):
    t = [row[0] for row in history]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(3.2, 2.8), sharex=True)
    top.plot(t, [row[4] for row in history], color="black")
    top.axhline(0.0, color="tab:red", lw=0.8, ls="--")
    top.set_ylabel("$H_r(x,q_r)$")
    bottom.step(t, [row[2]["r"] for row in history], where="post", color="tab:red", label="rabbit")
    bottom.step(t, [row[2]["t"] for row in history], where="post", color="tab:green", ls="--", label="turtle")
    bottom.set_yticks([1, 2, 3])
    bottom.set_ylabel("$q_i$")
    bottom.set_xlabel("$t$ [s]")
    bottom.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    output = HERE.parent / "Images" / f"compositional_H_q{SUFFIX}.pdf"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output)


def plot_paths(history):
    """Paths of both robots, coloured by the mode each was in."""
    colors = {1: "tab:gray", 2: "tab:orange", 3: "black"}
    names = {1: "$q_i=1$", 2: "$q_i=2$", 3: "$q_i=3$"}
    fig, axes = plt.subplots(2, 1, figsize=(3.2, 2.8), sharex=True)
    for ax, key, block, title, goal in (
        (axes[0], "r", R, "Rabbit", goal_r),
        (axes[1], "t", T, "Turtle", goal_t),
    ):
        ax.axvspan(CENTER - HALF_WIDTH, CENTER + HALF_WIDTH, color="tab:blue", alpha=0.15)
        labelled = set()
        # one segment per mode change, so nothing is drawn across a switch
        for j in sorted({row[1] for row in history}):
            segment = [row for row in history if row[1] == j]
            mode = segment[0][2][key]
            path = np.array([row[3][block] for row in segment])
            ax.plot(*path.T, color=colors[mode], lw=2, label=None if mode in labelled else names[mode])
            labelled.add(mode)
        ax.plot(*history[0][3][block], "o", color="black")
        ax.plot(*goal, "*", color="black", ms=11)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("$y$")
        ax.set_ylim(-2.5, 0.5)
    axes[1].set_xlabel("$x$")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(HERE.parent / "Images" / f"compositional_paths{SUFFIX}.pdf")


if __name__ == "__main__":
    history, jumps, infeasible = simulate()
    for t, j, q in jumps:
        print(f"t={t:5.2f}  j={j}  q_r={q['r']}  q_t={q['t']}")
    end = history[-1][3]
    print(f"rabbit ends at {end[R].round(3)}, turtle at {end[T].round(3)}")
    print(f"min H_r = {min(row[4] for row in history):.2e}, infeasible steps: {infeasible}")
    plot(history)
    plot_paths(history)
