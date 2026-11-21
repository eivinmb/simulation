import numpy as np
import numpy.typing as npt

import kinematics
from barriers import Barrier
from hocbf import Row
from kinematics import BLOCK, Matrix, Vector


class Agent:
    def __init__(
        self,
        name: str,
        model : str,
        initial_position: npt.ArrayLike,
        initial_velocity: npt.ArrayLike,
        goal_position: npt.ArrayLike,
        max_speed: float,
        barrier: Barrier,
        row: Row | None = None,
    ) -> None:
        self.name = name
        self.model = model
        self.goal_position = np.array(goal_position, dtype=float)
        self.max_speed = max_speed
        self._h, self._grad_h = barrier

        # The CBF condition as a row, derived symbolically at load by
        # iterating Lie derivatives until the input appears. None when there
        # is no single barrier expression to differentiate.
        self._row = row

        # One state vector, laid out as [position, velocity] in both models, so
        # that f and g are plain constant matrices. position and velocity below
        # are views into it rather than copies, which is the whole point: a
        # step rebinds x and they follow, so they can never go stale.
        self.x = np.concatenate(
            (
                np.array(initial_position, dtype=float),
                np.array(initial_velocity, dtype=float),
            )
        )

        # The input most recently applied. The paper's event-triggered signal,
        # eq (9), is evaluated along u_i(k) -- the input running right now, not
        # the one about to be chosen -- so a guard has to be able to ask for it.
        self.u = np.zeros(BLOCK)

    @property
    def position(self) -> Vector:
        return self.x[:BLOCK]

    @property
    def velocity(self) -> Vector:
        return self.x[BLOCK:]

    # The input comes in from the outside every step. Nothing stale can be
    # left lying on the agent.
    def step(self, u: Vector, dt: float) -> None:
        self.u = u
        xdot = self.f(self.x) + self.g(self.x) @ u
        self.x = self.x + xdot * dt


    # The dynamics themselves stay in kinematics.py as plain functions.
    def f(self, x : Vector) -> Vector:
        match self.model:
            case "double_integrator":
                return kinematics.f_double_integrator(x)
            case "single_integrator":
                return kinematics.f_single_integrator(x)
            case _:
                raise ValueError(f"Unknown model: {self.model}")

    def g(self, x : Vector) -> Matrix:
        match self.model:
            case "double_integrator":
                return kinematics.g_double_integrator(x)
            case "single_integrator":
                return kinematics.g_single_integrator(x)
            case _:
                raise ValueError(f"Unknown model: {self.model}")

    # The barrier is bound to the environment when the agent is loaded, so
    # the agent only has to supply its own position.
    def h(self) -> float:
        return self.h_at(self.position)

    # The same barrier asked about somewhere the agent is not. The guards need
    # it: "can I reach my goal" is a question about points along a line, not
    # about where I happen to be standing.
    def h_at(self, position: Vector) -> float:
        return self._h(position)

    def grad_h_at(self, position: Vector) -> Vector:
        return self._grad_h(position)

    def grad_h(self) -> Vector:
        return self._grad_h(self.position)

    # The condition a . u >= b at the current state, at whatever relative
    # degree this agent's dynamics give the barrier. One gain per level of
    # differentiation, plus one for the condition itself.
    def own_row(self, gains: list[float]) -> tuple[Vector, float]:
        if self._row is None:
            raise NotImplementedError(
                f"{self.name} has no symbolic barrier row. One is built only "
                "for an agent with exactly one unsafe region."
            )
        return self._row(self.x, gains)

    def __repr__(self) -> str:
        return f"Agent({self.name}, position={self.position})"
