from pde_pricer.boundary.constant import Constant
from pde_pricer.boundary.difference import Difference
from pde_pricer.boundary.forward import Forward
from pde_pricer.engine.axis import Axis
from pde_pricer.engine.grid import SinhGridSpec
from pde_pricer.event.exchange import Exchange
from pde_pricer.model.black_scholes import BlackScholes
from pde_pricer.underlying.stock import Stock


def exchange_option(maturity, forward_curve1, forward_curve2, spot1=100.0, spot2=100.0,
                   vol1=0.2, vol2=0.25, rho=0.3, nodes=100):
    """Option to receive S1 in exchange for S2: max(S1 - S2, 0). Axis 0 is S1, axis 1 is S2."""

    # Axis 0 Boundaries (each runs along the other axis, so its value can depend on S2):
    S1 = Stock(spot1)
    S2 = Stock(spot2)
    M1 = BlackScholes(S1, forward_curve1, sigma=vol1)
    # S1 = 0: OTM.
    # S1 large: ITM. Worth S1 - S2. Approximate, a little time value is left.
    LB1 = Constant(0.0)
    UB1 = Difference(S1, S2, forward_curve1, forward_curve2, maturity)

    # Axis 1 Boundaries (each runs along S1):
    M2 = BlackScholes(S2, forward_curve2, sigma=vol2)
    # S2 = 0: ITM. Worth S1 - S2. Reduces to S1.
    # S2 large: OTM. 
    LB2 = Forward(S1, 0.0, forward_curve1, maturity)   # strike 0: the value of receiving S1
    UB2 = Constant(0.0)

    # Grid: the kink is where S1 = S2, so each axis clusters round the other stock's spot.
    grid_spec1 = SinhGridSpec(0, 5 * spot1, nodes, centre=spot2, width=spot2 / 5)
    grid_spec2 = SinhGridSpec(0, 5 * spot2, nodes, centre=spot1, width=spot1 / 5)

    ax1 = Axis(M1, LB1, UB1, grid_spec1)
    ax2 = Axis(M2, LB2, UB2, grid_spec2)

    E1 = Exchange(S1, S2, maturity)
    
    return (ax1, ax2), (E1,), {(S1, S2): rho}