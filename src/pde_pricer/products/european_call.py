from pde_pricer.boundary.constant import Constant
from pde_pricer.boundary.forward import Forward
from pde_pricer.engine.axis import Axis
from pde_pricer.engine.grid import SinhGridSpec
from pde_pricer.event.call import Call
from pde_pricer.model.black_scholes import BlackScholes
from pde_pricer.underlying.stock import Stock


def european_call(strike, maturity, forward_curve, spot=100.0, sigma=0.2):
    S1 = Stock(spot)
    E1 = Call(S1, strike, maturity)
    M1 = BlackScholes(S1, forward_curve, sigma=sigma)

    # Axis Boundaries:
    # S = 0: OTM. The call has no value
    # S large: ITM. Near-certain so the call close to limit of forward value.
    LB = Constant(0)
    UB = Forward(S1, strike, forward_curve, maturity)

    # Grid: nodes clustered round the strike, where the payoff has its kink.
    grid_spec = SinhGridSpec(0, 5 * spot, 100, centre=strike, width=strike / 5)

    ax = Axis(M1, LB, UB, grid_spec)

    return (ax,), (E1,), {}