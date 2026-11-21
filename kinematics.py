import numpy as np
import numpy.typing as npt

# A point or a velocity in the plane, and a matrix acting on one. Everything
# that moves is one of these, so the aliases live here with the kinematics
# rather than in a module of their own, and the rest import them from here.
Vector = npt.NDArray[np.float64]
Matrix = npt.NDArray[np.float64]

BLOCK = 2  # coordinates per agent, so the state [position, velocity] is 2*BLOCK


# Both models are written as xdot = f(x) + g(x) u, which is the form the CBF-QP
# needs: the constraint grad(h) . xdot >= -alpha(h) is only linear in u if f and
# g are available separately.
#
# The state is laid out as [position, velocity] in both models, so that one
# layout serves both and f and g are plain constant matrices. The input is
# always a plane vector: a velocity command in one model, an acceleration
# command in the other.
ZERO = np.zeros((BLOCK, BLOCK))
EYE = np.eye(BLOCK)

# Single integrator: pdot = u, and the velocity slot is not a state at all.
G_SINGLE: Matrix = np.block([[EYE], [ZERO]])

# Double integrator: pdot = v, vdot = u. The drift carries the velocity into
# the position, which is exactly why the input no longer reaches h directly.
A_DOUBLE: Matrix = np.block([[ZERO, EYE], [ZERO, ZERO]])
G_DOUBLE: Matrix = np.block([[ZERO], [EYE]])

A_SINGLE: Matrix = np.zeros((2 * BLOCK, 2 * BLOCK))

# The same two models as plain matrices, for anything that has to
# differentiate through them symbolically instead of evaluating them.
MATRICES: dict[str, tuple[Matrix, Matrix]] = {
    "single_integrator": (A_SINGLE, G_SINGLE),
    "double_integrator": (A_DOUBLE, G_DOUBLE),
}


def f_single_integrator(x: Vector) -> Vector:
    return np.zeros_like(x, dtype=float)


def g_single_integrator(x: Vector) -> Matrix:
    return G_SINGLE


def f_double_integrator(x: Vector) -> Vector:
    return A_DOUBLE @ x


def g_double_integrator(x: Vector) -> Matrix:
    return G_DOUBLE
