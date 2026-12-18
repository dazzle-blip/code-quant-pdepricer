import numpy as np
from pde_pricer.boundary.constant import Constant
from pde_pricer.boundary.forward import Forward
from pde_pricer.boundary.forward_call import ForwardCall
from pde_pricer.engine.axis import Axis
from pde_pricer.engine.grid import SpaceGridSpec, SinhGridSpec
from pde_pricer.event.call import Call
from pde_pricer.model.cir import CIR
from pde_pricer.model.stochastic_vol_equity import StochasticVolEquity
from pde_pricer.underlying.base import Underlying
from pde_pricer.underlying.stock import Stock


def heston_call(strike, maturity, forward_curve, spot=100.0, v0=0.04,
               kappa=2.0, theta=0.04, xi=0.3, rho=-0.7,
               s_max=3.0, v_max=0.4, s_nodes=100, v_nodes=50):
    """European call under Heston. Axis 0 is the spot, axis 1 the variance."""
    S, v = Stock(spot), Underlying(v0)
    E1 = Call(S, strike, maturity)
    M1 = StochasticVolEquity(S, v, np.sqrt, forward_curve)
    M2 = CIR(v, kappa, theta, xi)

    # Axis 0 Boundaries (S):
    # S = 0: OTM. The call has no value.
    # S large: ITM. Near-certain, so the call is close to its forward value.
    LB1 = Constant(0.0)
    UB1 = Forward(S, strike, forward_curve, maturity)

    # Axis 1 Boundaries (variance v, each runs along S so its value depends on S):
    # v = 0: No randomness left, so worth the forward intrinsic value. TEMPORARY, see ForwardCall.
    # v large: Exercise is rare but the payoff is huge. The call tends to S, the ceiling. Only a 
    # limit and v_max is far from infinity, so this edge is rough.
    
    # The intersection between S and v at upper limit disagree. Axis 1 takes priority.
    LB2 = ForwardCall(S, strike, forward_curve, maturity)
    UB2 = Forward(S, 0.0, forward_curve, maturity) 

    ax1 = Axis(M1, LB1, UB1, SpaceGridSpec(0, s_max * spot, s_nodes))
    ax2 = Axis(M2, LB2, UB2, SinhGridSpec(0, v_max, v_nodes, centre=0.0, width=v_max / 20))

    return (ax1, ax2), (E1,), {(S, v): rho}