import pytest

from pde_pricer.engine.solution import PDESolution
from pde_pricer.engine.solver import PDESolver
from pde_pricer.interpolator.linear import LinearInterpolator
from pde_pricer.scheme.adi import ADIScheme
from pde_pricer.scheme.theta import ThetaScheme
from pde_pricer.term_structure.flat import FlatTermStructure

from pde_pricer.reference.black_scholes import black_scholes_call
from pde_pricer.reference.margrabe import margrabe

from pde_pricer.products.american_put import american_put
from pde_pricer.products.european_call import european_call
from pde_pricer.products.exchange_option import exchange_option
from pde_pricer.products.heston_call import heston_call
from pde_pricer.products.up_and_in_call import up_and_in_call



curve = FlatTermStructure(0.05)


def price(product, scheme, discount_curve=curve):
    """Solve, then read today's value at spot by linear interpolation."""
    axes, events, correlations = product
    solver = PDESolver(scheme, axes, events, discount_curve, correlations=correlations)
    solver.solve()
    return PDESolution(solver, LinearInterpolator()).price()


@pytest.mark.parametrize("product, scheme, expected", [
    (european_call(100, 1.0, curve), ThetaScheme(), 10.4486),
    (american_put(100, 1.0, curve), ThetaScheme(), 6.0849),
    (up_and_in_call(100, 120, 1.0, curve), ThetaScheme(), 9.0698),
    (exchange_option(1.0, curve, curve), ADIScheme(), 10.7007),
    (heston_call(100, 1.0, curve), ADIScheme(), 10.3631),
])
def test_price_has_not_changed(product, scheme, expected):
    assert price(product, scheme) == pytest.approx(expected, abs=1e-4)


def test_european_call_matches_black_scholes():
    """The PDE price of a European call should be close to the Black-Scholes price:

    C = S * N(d1) - K * exp(-r * (T - t)) * N(d2), here with t = 0.
    """
    S = 100
    K = 100
    T = 1.0
    rate = 0.05
    sigma = 0.2

    expected = black_scholes_call(S, K, T, rate, sigma)

    # The grid is currently out by about 0.002.
    product = european_call(K, T, FlatTermStructure(rate), spot=S, sigma=sigma)
    assert price(product, ThetaScheme(), FlatTermStructure(rate)) == pytest.approx(expected, abs=0.02)


def test_european_call_with_dividend_yield_matches_black_scholes():
    """Different forward and discount curves: a stock paying a dividend yield q.

    C = S * exp(-q * T) * N(d1) - K * exp(-r * T) * N(d2)
    """
    S = 100
    K = 100
    T = 1.0
    r = 0.05
    q = 0.02
    sigma = 0.2

    expected = black_scholes_call(S, K, T, r, sigma, dividend_yield=q)

    forward_curve = FlatTermStructure(r - q)   # the stock grows at r - q
    discount_curve = FlatTermStructure(r)
    product = european_call(K, T, forward_curve, spot=S, sigma=sigma)
    assert price(product, ThetaScheme(), discount_curve) == pytest.approx(expected, abs=0.02)


def test_exchange_option_matches_margrabe():
    """Margrabe: a Black-Scholes call with strike 1 on the ratio S1 / S2, measured in units of S2.

    V = S1 * N(d1) - S2 * N(d2)
    """
    S1 = 100
    S2 = 100
    T = 1.0
    sigma1 = 0.2
    sigma2 = 0.25
    rho = 0.3

    expected = margrabe(S1, S2, T, sigma1, sigma2, rho)

    product = exchange_option(T, curve, curve, spot1=S1, spot2=S2, vol1=sigma1, vol2=sigma2, rho=rho)
    assert price(product, ADIScheme()) == pytest.approx(expected, abs=0.02)
