from math import exp, log, sqrt
from statistics import NormalDist


def black_scholes_call(spot, strike, maturity, rate, sigma, dividend_yield=0.0):
    """Today's price of a European call, with constant rate, volatility and dividend yield.

    C = S * exp(-q * T) * N(d1) - K * exp(-r * T) * N(d2)
    """
    S = spot
    K = strike
    T = maturity
    r = rate
    q = dividend_yield

    # d1 = (ln(S / K) + (r - q + sigma^2 / 2) * T) / (sigma * sqrt(T))
    # d2 = d1 - sigma * sqrt(T)
    d1 = (log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)

    N = NormalDist().cdf   # standard normal cumulative probability
    return S * exp(-q * T) * N(d1) - K * exp(-r * T) * N(d2)
