import numpy as np

from agent import Agent
from kinematics import BLOCK, Vector


def certified_by(rider: Agent, carrier: Agent) -> tuple[float, Vector, Vector]:
    # The paper's mutualistic term, exactly as written:
    #
    #   h_rt = -h_r(x_t)
    #
    # The rider's own barrier, asked about where the carrier is standing. So
    # the rider is certified by the ground the carrier is on, and nothing
    # else. Mounted, the two positions coincide and the composite collapses to
    #
    #   H_r = h_r(x) - h_r(x) = 0
    #
    # exactly, for the whole crossing. Certified, with no margin whatsoever.
    #
    # Returns the value and the gradient split over the two agents' inputs.
    # Note what the rider's own block is: zero. The term depends on the
    # carrier's position alone, so the rider's input has no purchase on it.
    # Whatever this constraint buys, the rider is not the one buying it.
    value = rider.h_at(carrier.position)
    return -value, np.zeros(BLOCK), -rider.grad_h_at(carrier.position)
