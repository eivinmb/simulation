import sys

from collections.abc import Callable

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle
import numpy as np

from agent import Agent
from automaton import make_automaton, spec_for
from barriers import Environment, Region
from run_simulation import DEFAULT_SETUP, composite_row, step_all, tuning_for
from setup import initialize_simulation


def draw_region(ax: Axes, region: Region) -> None:
    # Drawn from the same shape the barrier is built from, so the picture and
    # the constraint cannot drift apart.
    color = region.get("color", "tab:blue")
    shape = region["shape"]
    if shape == "strip":
        half_width = region["width"] / 2
        span = ax.axvspan if region.get("axis", "x") == "x" else ax.axhspan
        span(
            region["center"] - half_width,
            region["center"] + half_width,
            color=color,
            alpha=0.3,
        )
    elif shape == "disc":
        ax.add_patch(
            Circle(
                region["center"], region["radius"], color=color, alpha=0.3
            )
        )


def draw_environment(ax: Axes, environment: Environment) -> None:
    # Anything in the environment carrying a shape is a region worth drawing.
    for region in environment.values():
        if isinstance(region, dict) and "shape" in region:
            draw_region(ax, region)


def make_scene(
    setup_file: str,
) -> tuple[Figure, Callable[[], None], int, float]:
    # One run, drawn into a figure, plus the function that advances it by a
    # frame. Returned rather than displayed, so watching it and recording it
    # are the same simulation and the same picture.
    agents, setup_data = initialize_simulation(setup_file)
    hybrid = make_automaton(setup_data, agents)
    order = {agent.name: i for i, agent in enumerate(agents)}
    simulation = setup_data["simulation"]

    def composite(agent: Agent) -> float:
        # The composite barrier H, not the agent's own h. In a collaboration
        # they are different numbers, and H is the one being certified.
        modes = setup_data.get("modes", {})
        spec = spec_for(modes, hybrid.modes, agent.name)
        tuning = tuning_for(simulation, agent.model)
        gamma = float(tuning["gamma"])
        return -composite_row(agent, agents, order, spec, tuning)[1] / gamma

    dt = simulation["dt"]
    fps = simulation["fps"]

    show_barriers = simulation.get("show_barriers", True)
    if show_barriers:
        fig, (ax, ax_h) = plt.subplots(
            2, 1, figsize=(7, 7), height_ratios=[2, 1], constrained_layout=True
        )
    else:
        fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
        ax_h = None

    draw_environment(ax, setup_data["environment"])
    corners = np.array(
        [agent.position for agent in agents]
        + [agent.goal_position for agent in agents]
    )
    ax.set_xlim(corners[:, 0].min() - 1, corners[:, 0].max() + 1)
    ax.set_ylim(corners[:, 1].min() - 1, corners[:, 1].max() + 1)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(setup_data["title"])

    # h is the whole point: positive is safe, negative is not, and the zero
    # line is the boundary of the safe set.
    if ax_h is not None:
        ax_h.axhline(0.0, color="k", lw=0.8)
        ax_h.set_xlim(0.0, simulation["duration"])
        ax_h.set_xlabel("t [s]")
        ax_h.set_ylabel("H")

    trails = {}
    markers = {}
    tracks = {}
    curves = {}
    values = {}
    for agent in agents:
        (markers[agent.name],) = ax.plot([], [], "o", label=agent.name)
        color = markers[agent.name].get_color()
        (trails[agent.name],) = ax.plot([], [], "-", lw=1, color=color)
        ax.plot(*agent.goal_position, "x", color=color)
        tracks[agent.name] = [agent.position.copy()]
        if ax_h is not None:
            (curves[agent.name],) = ax_h.plot([], [], "-", lw=1.2, color=color)
            values[agent.name] = [composite(agent)]
    ax.legend(loc="best")
    time_text = ax.text(0.98, 0.04, "", transform=ax.transAxes, ha="right")

    # The physics step is smaller than a frame, so take several steps per frame
    # and redraw once. The integration stays independent of the frame rate,
    # whether the frames go to a screen or to a file.
    steps_per_frame = max(1, round(1.0 / (fps * dt)))
    frames = int(simulation["duration"] / (dt * steps_per_frame))

    times = [0.0]

    def update() -> None:
        for _ in range(steps_per_frame):
            step_all(agents, setup_data, hybrid, dt)
            for agent in agents:
                tracks[agent.name].append(agent.position.copy())
        times.append(times[-1] + steps_per_frame * dt)
        for agent in agents:
            track = np.array(tracks[agent.name])
            trails[agent.name].set_data(track[:, 0], track[:, 1])
            markers[agent.name].set_data([agent.position[0]], [agent.position[1]])
            if ax_h is not None:
                values[agent.name].append(composite(agent))
                curves[agent.name].set_data(times, values[agent.name])
        if ax_h is not None:
            ax_h.relim()
            ax_h.autoscale_view(scalex=False)
        # The mode is shown because it is the thing doing the work. Watch it
        # change and you are watching the automaton, not the barrier.
        shown = "   ".join(
            f"{n}: {m.replace('_', ' ')}" for n, m in hybrid.modes.items()
        )
        time_text.set_text(f"t = {times[-1]:.1f} s    {shown}")

    return fig, update, frames, steps_per_frame * dt


def animate(setup_file: str) -> None:
    # Watch it live. The scene does the work; this only paces it.
    fig, update, frames, frame_time = make_scene(setup_file)
    for _ in range(frames):
        update()
        plt.pause(frame_time)
    plt.show()


if __name__ == "__main__":
    animate(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SETUP)
