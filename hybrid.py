"""Case 2: the converted hybrid system H = (C, F, D, G) with barrier B(x, q).

State: x = (p_rabbit, p_turtle, v_rabbit, v_turtle) and the team mode q in
{1, 2, 3}. Safety is B(x, q) <= 0. Both robots are single integrators (the
input is a velocity, v unused) or both are double integrators (the input is an
acceleration), as set by "model" in the setup file.

    python hybrid.py [setup.json]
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
DELTA = 0.0  # no hysteresis margin in D_3
EPS = 0.1  # distance at which the robots count as together

goal_r = np.array(hare["goal_position"], float)
goal_t = np.array(turtle["goal_position"], float)
limits = np.repeat([hare["max_speed"], turtle["max_speed"]], 2).astype(float)

R, T = slice(0, 2), slice(2, 4)  # positions in x; the blocks of u
VR, VT = slice(4, 6), slice(6, 8)  # velocities in x
SIGMA = {1: 2, 2: 3, 3: 1}


# --- Barriers ------------------------------------------------------------

def B_r(p):
    """Rabbit alone: positive in the water."""
    return HALF_WIDTH**2 - (p[0] - CENTER) ** 2


def grad_B_r(p):
    return np.array([-2.0 * (p[0] - CENTER), 0.0])


HESS_B_r = np.diag([-2.0, 0.0])


def B(x, q):
    """Hybrid barrier. In mode 3 this is -H_r = B_r(p_r) - B_r(p_t)."""
    return B_r(x[R]) - B_r(x[T]) if q == 3 else B_r(x[R])


def grad_B(x, q):
    if q == 3:
        return np.concatenate([grad_B_r(x[R]), -grad_B_r(x[T])])
    return np.concatenate([grad_B_r(x[R]), np.zeros(2)])


def hess_B(x, q):
    Z = np.zeros((2, 2))
    return np.block([[HESS_B_r, Z], [Z, -HESS_B_r if q == 3 else Z]])


# --- Flow: u = kappa(x, q) -------------------------------------------------

def g(q):
    """Which robot's input moves which block of the position (or velocity)."""
    G = np.eye(4)
    if q == 3:  # the rabbit is carried: it moves with the turtle's input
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
    target_r, target_t = {
        1: (goal_r, goal_t),
        2: (goal_r, x[R]),  # the turtle fetches the rabbit
        3: (goal_r, goal_r),  # the turtle carries it to its goal
    }[q]
    return np.concatenate(
        [
            drive(x[R], x[VR], target_r, hare["max_speed"]),
            drive(x[T], x[VT], target_t, turtle["max_speed"]),
        ]
    )


def kappa(x, q):
    """Closest input to nominal satisfying the barrier condition.

    With H = -B >= 0 as the safe set, a single integrator needs
    grad H . g u >= -gamma H. A double integrator reaches H only through its
    drift, so the condition is taken one derivative further:

        H_ddot + (gamma + gamma2) H_dot + gamma gamma2 H >= 0,

    with H_ddot = v' hess H v + grad H . g u, which is again one row in u.
    """
    grad_H, H = -grad_B(x, q), -B(x, q)
    row = grad_H @ g(q)
    if not DOUBLE:
        return qp(nominal(x, q), row, -GAMMA * H, limits)
    v = x[4:]
    rest = v @ -hess_B(x, q) @ v + (GAMMA + GAMMA2) * grad_H @ v + GAMMA * GAMMA2 * H
    return qp(nominal(x, q), row, -rest, limits)


# --- Jump set and jump map -------------------------------------------------

def lookahead(x, q, u):
    """Where the rabbit's own barrier lands one sample ahead along u."""
    return B_r(x[R]) + grad_B_r(x[R]) @ flow(x, u, q)[R] * DT


def in_D(x, q, u):
    if q == 1 and DOUBLE:
        # A double integrator brakes smoothly and never predicts a violation:
        # it stops on the boundary. So the trigger is being stuck there.
        stopped = np.linalg.norm(x[VR]) <= 0.05
        return stopped and B_r(x[R]) >= -1e-3 and np.linalg.norm(goal_r - x[R]) > EPS
    if q == 1:  # predicted violation under the NOMINAL input
        return lookahead(x, q, nominal(x, q)) >= 0.0
    if q == 2:  # together, and the new barrier holds where the jump lands
        return np.linalg.norm(x[R] - x[T]) <= EPS and B(*G(x, q)) <= 0.0
    rate = flow(x, u, q)[R]
    return B_r(x[R]) + max(0.0, grad_B_r(x[R]) @ rate * DT) <= -DELTA


def G(x, q):
    x = x.copy()
    if SIGMA[q] == 3:  # mounting puts the turtle exactly under the rabbit
        x[T] = x[R]
        x[VR] = x[VT]  # which then rides along at the turtle's velocity
    return x, SIGMA[q]


# --- Simulate on hybrid time (t, j) ---------------------------------------

def simulate():
    x = np.concatenate(
        [hare["initial_position"], turtle["initial_position"],
         hare["initial_velocity"], turtle["initial_velocity"]]
    ).astype(float)
    q, j = 1, 0
    history, jumps, infeasible = [], [], 0
    for k in range(round(sim["duration"] / DT) + 1):
        t = k * DT
        u, feasible = kappa(x, q)
        if in_D(x, q, u):  # jump has priority where C and D overlap
            history.append((t, j, q, x.copy(), B(x, q)))
            x, q = G(x, q)
            j += 1
            jumps.append((t, j, q))
            u, feasible = kappa(x, q)
        history.append((t, j, q, x.copy(), B(x, q)))
        infeasible += not feasible
        x = x + DT * flow(x, u, q)
    return history, jumps, infeasible


def plot(history):
    t = [row[0] for row in history]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.4, 3.6), sharex=True)
    top.plot(t, [row[4] for row in history], color="black")
    top.axhline(0.0, color="tab:red", lw=0.8, ls="--")
    top.set_ylabel("$B(x,q)$")
    bottom.step(t, [row[2] for row in history], where="post", color="black")
    bottom.set_yticks([1, 2, 3])
    bottom.set_ylabel("$q$")
    bottom.set_xlabel("$t$ [s]")
    fig.tight_layout()
    output = HERE.parent / "Images" / f"hybrid_B_q{SUFFIX}.pdf"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output)


def plot_hybrid_paths(history):
    """Paths of both robots, coloured by the mode they were driven in."""
    colors = {1: "tab:gray", 2: "tab:orange", 3: "black"}
    names = {1: "$q=1$", 2: "$q=2$", 3: "$q=3$"}
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8), sharey=True)
    for ax, block, title, goal in ((axes[0], R, "Rabbit", goal_r), (axes[1], T, "Turtle", goal_t)):
        ax.axvspan(CENTER - HALF_WIDTH, CENTER + HALF_WIDTH, color="tab:blue", alpha=0.15)
        labelled = set()
        # one segment per jump counter j, so nothing is drawn across a jump
        for j in sorted({row[1] for row in history}):
            segment = [row for row in history if row[1] == j]
            q = segment[0][2]
            path = np.array([row[3][block] for row in segment])
            ax.plot(*path.T, color=colors[q], lw=2, label=None if q in labelled else names[q])
            labelled.add(q)
        ax.plot(*history[0][3][block], "o", color="black")
        ax.plot(*goal, "*", color="black", ms=11)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("$x$")
        ax.set_ylim(-2.5, 0.5)
    axes[0].set_ylabel("$y$")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(HERE.parent / "Images" / f"hybrid_paths{SUFFIX}.pdf")


if __name__ == "__main__":
    history, jumps, infeasible = simulate()
    for t, j, q in jumps:
        print(f"t={t:5.2f}  j={j}  q={q}")
    end = history[-1][3]
    print(f"rabbit ends at {end[R].round(3)}, turtle at {end[T].round(3)}")
    print(f"max B = {max(row[4] for row in history):.2e}, infeasible steps: {infeasible}")
    plot(history)
    plot_hybrid_paths(history)
