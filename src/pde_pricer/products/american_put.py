from pde_pricer.boundary.constant import Constant
from pde_pricer.engine.axis import Axis
from pde_pricer.event.early_exercise import EarlyExercise
from pde_pricer.event.put import Put
from pde_pricer.model.black_scholes import BlackScholes
from pde_pricer.underlying.stock import Stock


def american_put(strike, maturity, forward_curve, spot=100.0, sigma=0.2):
    """American: exercisable at every time step from today to maturity."""
    S1 = Stock(spot)
    
    M1 = BlackScholes(S1, forward_curve, sigma=sigma)

    E1 = Put(S1, strike, maturity) #Payoff
    E2 = EarlyExercise(E1, 0, maturity)

    # Axis Boundaries:
    # S = 0: ITM. Exercised at once, so worth the strike with no discounting.
    # S large: OTM. The put has no value.
    LB = Constant(strike)
    UB = Constant(0.0)
    

    ax = Axis(M1, LB, UB)

    return (ax,), (E1, E2), {}