import numpy as np
import numpy.typing as npt

import kinematics
from barriers import Barrier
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
    ) -> None:
        self.name = name
        self.model = model
        self.goal_position = np.array(goal_position, dtype=float)
        self.max_speed = max_speed
        self._h, self._grad_h, self._hess_h = barrier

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

    @property
    def position(self) -> Vector:
        return self.x[:BLOCK]

    @property
    def velocity(self) -> Vector:
        return self.x[BLOCK:]

    # The input comes in from the outside every step. Nothing stale can be
    # left lying on the agent.
    def step(self, u: Vector, dt: float) -> None:
        xdot = self.f(self.x) + self.g(self.x) @ u
        self.x = self.x + xdot * dt
        if self.model != "double_integrator":
            # Here the input *is* the velocity, so the velocity slot is not a
            # state. Write it anyway, so that reading it tells the truth
            # instead of returning whatever it was initialised with.
            self.x[BLOCK:] = u

    # The dynamics themselves stay in kinematics.py as plain functions.
    def f(self, x : Vector) -> Vector:
        if self.model == "double_integrator":
            return kinematics.f_double_integrator(x)
        return kinematics.kinematics_f(x)

    def g(self, x : Vector) -> Matrix:
        if self.model == "double_integrator":
            return kinematics.g_double_integrator(x)
        return kinematics.kinematics_g(x)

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

    # Needed only by the second-order condition, where the input reaches h
    # through the drift instead of directly.
    def hess_h(self) -> Matrix:
        return self._hess_h(self.position)

    def __repr__(self) -> str:
        return f"Agent({self.name}, position={self.position})"
