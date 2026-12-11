"""Case 2: the converted hybrid system H = (C, F, D, G) with barrier B(x, q).

State: x = (p_rabbit, p_turtle) and the team mode q in {1, 2, 3}.
Safety is B(x, q) <= 0. Single integrators only.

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
assert hare["model"] == turtle["model"] == "single_integrator"

water = setup["environment"]["water"]
CENTER, HALF_WIDTH = water["center"], water["width"] / 2
DT, GAMMA, GAIN = sim["dt"], sim["gamma"], sim["gain"]
DELTA = 0.05  # hysteresis margin in D_3
EPS = 0.1  # distance at which the robots count as together

goal_r = np.array(hare["goal_position"], float)
goal_t = np.array(turtle["goal_position"], float)
limits = np.repeat([hare["max_speed"], turtle["max_speed"]], 2).astype(float)

R, T = slice(0, 2), slice(2, 4)  # blocks of x and u
SIGMA = {1: 2, 2: 3, 3: 1}


# --- Barriers ------------------------------------------------------------

def B_r(p):
    """Rabbit alone: positive in the water."""
    return HALF_WIDTH**2 - (p[0] - CENTER) ** 2


def grad_B_r(p):
    return np.array([-2.0 * (p[0] - CENTER), 0.0])


def B(x, q):
    """Hybrid barrier. In mode 3 this is -H_r = B_r(p_r) - B_r(p_t)."""
    return B_r(x[R]) - B_r(x[T]) if q == 3 else B_r(x[R])


def grad_B(x, q):
    if q == 3:
        return np.concatenate([grad_B_r(x[R]), -grad_B_r(x[T])])
    return np.concatenate([grad_B_r(x[R]), np.zeros(2)])


# --- Flow: x_dot = g_q u, u = kappa(x, q) ---------------------------------

def g(q):
    G = np.eye(4)
    if q == 3:  # the rabbit is carried: it moves with the turtle's input
        G[R, R], G[R, T] = 0.0, np.eye(2)
    return G


def drive(p, target, speed):
    command = GAIN * (target - p)
    size = np.linalg.norm(command)
    return command * speed / size if size > speed else command


def nominal(x, q):
    target_r, target_t = {
        1: (goal_r, goal_t),
        2: (goal_r, x[R]),  # the turtle fetches the rabbit
        3: (goal_r, goal_r),  # the turtle carries it to its goal
    }[q]
    return np.concatenate(
        [drive(x[R], target_r, hare["max_speed"]), drive(x[T], target_t, turtle["max_speed"])]
    )


def kappa(x, q):
    """Closest input to nominal with grad B . g u <= -gamma B."""
    row = -grad_B(x, q) @ g(q)
    return qp(nominal(x, q), row, GAMMA * B(x, q), limits)


# --- Jump set and jump map -------------------------------------------------

def in_D(x, q, u):
    if q == 1:  # predicted violation under the NOMINAL input
        return B_r(x[R]) + grad_B_r(x[R]) @ nominal(x, q)[R] * DT >= 0.0
    if q == 2:  # together, and the new barrier is satisfied
        return np.linalg.norm(x[R] - x[T]) <= EPS and B(x, 3) <= 0.0
    rate = (g(q) @ u)[R]
    return B_r(x[R]) + max(0.0, grad_B_r(x[R]) @ rate * DT) <= -DELTA


def G(x, q):
    x = x.copy()
    if SIGMA[q] == 3:  # mounting puts the turtle exactly under the rabbit
        x[T] = x[R]
    return x, SIGMA[q]


# --- Simulate on hybrid time (t, j) ---------------------------------------

def simulate():
    x = np.concatenate([hare["initial_position"], turtle["initial_position"]]).astype(float)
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
        x = x + DT * (g(q) @ u)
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
    output = HERE.parent / "Images" / "hybrid_B_q.pdf"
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
    fig.savefig(HERE.parent / "Images" / "hybrid_paths.pdf")


if __name__ == "__main__":
    history, jumps, infeasible = simulate()
    for t, j, q in jumps:
        print(f"t={t:5.2f}  j={j}  q={q}")
    end = history[-1][3]
    print(f"rabbit ends at {end[R].round(3)}, turtle at {end[T].round(3)}")
    print(f"max B = {max(row[4] for row in history):.2e}, infeasible steps: {infeasible}")
    plot(history)
    plot_hybrid_paths(history)
