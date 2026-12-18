from math import log, sqrt
from statistics import NormalDist


def margrabe(spot1, spot2, maturity, sigma1, sigma2, rho):
    """Today's price of the option to receive S1 in exchange for S2, with no dividends.

    V = S1 * N(d1) - S2 * N(d2)
    """
    S1 = spot1
    S2 = spot2
    T = maturity

    # sigma is the volatility of S1 / S2. The rate does not appear.
    sigma = sqrt(sigma1**2 + sigma2**2 - 2 * rho * sigma1 * sigma2)
    d1 = (log(S1 / S2) + 0.5 * sigma**2 * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)

    N = NormalDist().cdf   # standard normal cumulative probability

    # In units of S2 this is a call on R = S1 / S2 with strike 1 and no rate:
    #   V / S2 = R * N(d1) - N(d2)
    # Multiply by S2 to get back to money. S2 * R = S1, so:
    #   V = S1 * N(d1) - S2 * N(d2)
    return S1 * N(d1) - S2 * N(d2)
