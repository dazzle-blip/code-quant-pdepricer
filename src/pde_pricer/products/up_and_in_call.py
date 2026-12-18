from pde_pricer.boundary.constant import Constant
from pde_pricer.boundary.forward import Forward
from pde_pricer.engine.axis import Axis
from pde_pricer.event.call import Call
from pde_pricer.event.knock_in import KnockIn
from pde_pricer.model.black_scholes import BlackScholes
from pde_pricer.underlying.stock import Stock


def up_and_in_call(strike, barrier, maturity, forward_curve, spot=100.0):
    S1 = Stock(spot)
    E1 = Call(S1, strike, maturity, state=1) # Application when State 1 (KI-ed)
    E2 = KnockIn(S1, barrier, 0, maturity, state=0, in_state=1) # State 0 -> 1 (the KI)
    M1 = BlackScholes(S1, forward_curve)

    # Axis Boundaries, the same for both states:
    # S = 0: OTM. Spot stays at 0, so the call is worthless in either state.
    # S large: ITM. State 1 is deep in the money. State 0 is above the barrier, so it has already 
    # knocked in. Both are close to the forward value. Only holds if the grid reaches well above 
    # both the strike and the barrier.
    LB = Constant(0.0)
    UB = Forward(S1, strike, forward_curve, maturity)

    ax = Axis(M1, LB, UB)

    return (ax,), (E1, E2), {}