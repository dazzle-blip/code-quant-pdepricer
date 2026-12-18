import numpy as np
import pytest

from pde_pricer.engine.solution import PDESolution
from pde_pricer.engine.solver import PDESolver
from pde_pricer.interpolator.linear import LinearInterpolator
from pde_pricer.scheme.theta import ThetaScheme
from pde_pricer.term_structure.flat import FlatTermStructure
from pde_pricer.term_structure.interpolated import InterpolatedTermStructure

from pde_pricer.products.european_call import european_call
from pde_pricer.reference.black_scholes import black_scholes_call

def test_flat_term_structure():
    """A flat rate gives exp(-r * t), and the same rate over any period."""
    r = 0.05
    curve = FlatTermStructure(r)

    assert curve.discount(0.0) == pytest.approx(1.0)
    assert curve.discount(2.0) == pytest.approx(np.exp(-r * 2.0))
    assert curve.discount_between(0.5, 2.0) == pytest.approx(np.exp(-r * 1.5))
    assert curve.rate(0.5, 2.0) == pytest.approx(r)


def two_rate_curve():
    """3% for the first six months, 6% for the next six."""
    pillars = [0.5, 1.0]
    discount_factors = [np.exp(-0.015), np.exp(-0.045)]
    return InterpolatedTermStructure(pillars, discount_factors, LinearInterpolator())


def test_interpolated_term_structure():
    """Linear log P gives a constant rate between pillars, and nothing beyond the last one."""
    curve = two_rate_curve()

    assert curve.discount(0.0) == pytest.approx(1.0)
    assert curve.rate(0.0, 0.5) == pytest.approx(0.03)
    assert curve.rate(0.5, 1.0) == pytest.approx(0.06)
    assert curve.rate(0.6, 0.7) == pytest.approx(0.06)
    with pytest.raises(ValueError):
        curve.discount(1.5)


def test_european_call_on_a_curve_matches_black_scholes():
    """With rates known in advance, a European call is Black-Scholes with the average rate to maturity."""
    S = 100
    K = 100
    T = 1.0
    r = 0.045   # the average of 3% and 6%
    sigma = 0.2

    expected = black_scholes_call(S, K, T, r, sigma)

    axes, events, correlations = european_call(K, T, two_rate_curve(), spot=S, sigma=sigma)
    solver = PDESolver(ThetaScheme(), axes, events, two_rate_curve(), correlations=correlations)
    solver.solve()
    price = PDESolution(solver, LinearInterpolator()).price()

    print(f"PDE {price:.4f}  Black-Scholes {expected:.4f}")
    assert price == pytest.approx(expected, abs=0.02)
