from collections.abc import Callable

import numpy as np
import sympy

from kinematics import Matrix, Vector

# Position and velocity symbols for the full state, in the order the agents
# store it: x = [p, v].
SYMBOLS = sympy.symbols("p_x p_y v_x v_y")
MAX_DEGREE = 6

# The row of the CBF condition, a . u >= b, evaluated at a state with a list
# of class-K gains, one per level of differentiation plus one for the
# condition itself.
Row = Callable[[Vector, list[float]], tuple[Vector, float]]


def make_row(h_expr: sympy.Expr, drift: Matrix, input_matrix: Matrix) -> tuple[int, Row]:
    # The standard higher-order construction, written as the derivation does
    # it: iterate Lie derivatives until the input shows up.
    #
    #   B_0 = h
    #   B_{k+1} = L_f B_k + gamma_k B_k        while L_g B_k = 0
    #
    # and at the first level where L_g B_r is not zero, the condition
    #
    #   L_f B_r + L_g B_r u >= -gamma_r B_r
    #
    # does contain u, so it is a row. Nothing is assembled by hand and no
    # Hessian appears: sympy differentiates, and the relative degree is
    # whatever the loop counts rather than something the code branches on.
    #
    # A single integrator leaves immediately with degree 0 and gives back the
    # ordinary condition grad(h) . u >= -gamma_0 h. A double integrator takes
    # one turn. The code never asks which model it is holding.
    state = sympy.Matrix(SYMBOLS)
    f = sympy.Matrix(drift) * state
    g = sympy.Matrix(input_matrix)

    gammas: list[sympy.Symbol] = []
    current = h_expr
    for degree in range(MAX_DEGREE):
        jacobian = sympy.Matrix([current]).jacobian(state)
        lie_g = sympy.simplify(jacobian * g)
        lie_f = sympy.simplify((jacobian * f)[0])
        if any(entry != 0 for entry in lie_g):
            # One more gain, for the condition itself rather than for a level.
            gammas.append(sympy.Symbol(f"gamma_{degree}"))
            a_expr = list(lie_g)
            b_expr = -gammas[-1] * current - lie_f
            arguments = (*SYMBOLS, *gammas)
            a_fn = sympy.lambdify(arguments, a_expr, "numpy")
            b_fn = sympy.lambdify(arguments, b_expr, "numpy")

            def row(x: Vector, gains: list[float]) -> tuple[Vector, float]:
                used = gains[: len(gammas)]
                return (
                    np.array(a_fn(*x, *used), dtype=float),
                    float(b_fn(*x, *used)),
                )

            return degree, row

        gammas.append(sympy.Symbol(f"gamma_{degree}"))
        current = lie_f + gammas[-1] * current

    raise ValueError(
        f"the input never reaches this barrier within {MAX_DEGREE} "
        "derivatives, so it is not a control barrier function for these "
        "dynamics at any order the loop will try."
    )
