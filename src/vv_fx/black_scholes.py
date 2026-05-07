"""
Garman-Kohlhagen (Black-Scholes for FX) pricing and Greeks.

The Garman-Kohlhagen model extends Black-Scholes to FX by treating
the foreign risk-free rate r_f as a continuous dividend yield:

    C = S·exp(-r_f·T)·N(d1) - K·exp(-r_d·T)·N(d2)
    P = K·exp(-r_d·T)·N(-d2) - S·exp(-r_f·T)·N(-d1)

where:
    d1 = [ln(S/K) + (r_d - r_f + σ²/2)·T] / (σ·√T)
    d2 = d1 - σ·√T
"""

from __future__ import annotations
import dataclasses
import numpy as np
from scipy.stats import norm
from typing import Literal


@dataclasses.dataclass
class BSGreeks:
    """Black-Scholes/Garman-Kohlhagen Greeks."""
    delta: float    # dV/dS
    gamma: float    # d²V/dS²
    vega: float     # dV/dσ  (per 1% move in vol, i.e. /100)
    vanna: float    # d²V/(dS·dσ) = dDelta/dσ = dVega/dS/S
    volga: float    # d²V/dσ² = dVega/dσ
    theta: float    # dV/dT (per calendar day)
    rho: float      # dV/dr_d


def _d1d2(S: float, K: float, r_d: float, r_f: float, sigma: float, T: float):
    d1 = (np.log(S / K) + (r_d - r_f + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2


def black_scholes_price(
    S: float,
    K: float,
    r_d: float,
    r_f: float,
    sigma: float,
    T: float,
    option_type: Literal["call", "put"] = "call",
) -> float:
    """Garman-Kohlhagen option price."""
    if T <= 0:
        if option_type == "call":
            return max(S - K, 0.0)
        return max(K - S, 0.0)

    d1, d2 = _d1d2(S, K, r_d, r_f, sigma, T)
    df_d = np.exp(-r_d * T)
    df_f = np.exp(-r_f * T)

    if option_type == "call":
        return S * df_f * norm.cdf(d1) - K * df_d * norm.cdf(d2)
    else:
        return K * df_d * norm.cdf(-d2) - S * df_f * norm.cdf(-d1)


def black_scholes_greeks(
    S: float,
    K: float,
    r_d: float,
    r_f: float,
    sigma: float,
    T: float,
    option_type: Literal["call", "put"] = "call",
) -> BSGreeks:
    """
    Compute all Greeks analytically.

    Vanna and Volga are the key second-order Greeks for VV method:

    Vanna = ∂²V/∂S∂σ = -exp(-r_f·T)·φ(d1)·d2/σ
    Volga = ∂²V/∂σ²  =  S·exp(-r_f·T)·φ(d1)·√T·d1·d2/σ

    where φ = standard normal PDF.
    """
    if T <= 1e-10:
        return BSGreeks(delta=0, gamma=0, vega=0, vanna=0, volga=0, theta=0, rho=0)

    d1, d2 = _d1d2(S, K, r_d, r_f, sigma, T)
    df_d = np.exp(-r_d * T)
    df_f = np.exp(-r_f * T)
    phi_d1 = norm.pdf(d1)
    sqrtT = np.sqrt(T)

    # Delta
    if option_type == "call":
        delta = df_f * norm.cdf(d1)
    else:
        delta = -df_f * norm.cdf(-d1)

    # Gamma (same for call and put)
    gamma = df_f * phi_d1 / (S * sigma * sqrtT)

    # Vega (per unit vol, not per 1%)
    vega = S * df_f * phi_d1 * sqrtT

    # Vanna: ∂²V/∂S∂σ = -df_f * φ(d1) * d2/σ
    vanna = -df_f * phi_d1 * d2 / sigma

    # Volga: ∂²V/∂σ² = S * df_f * φ(d1) * √T * d1*d2/σ
    volga = S * df_f * phi_d1 * sqrtT * d1 * d2 / sigma

    # Theta (per calendar day)
    if option_type == "call":
        theta = (
            -S * df_f * phi_d1 * sigma / (2 * sqrtT)
            - r_d * K * df_d * norm.cdf(d2)
            + r_f * S * df_f * norm.cdf(d1)
        ) / 365.0
    else:
        theta = (
            -S * df_f * phi_d1 * sigma / (2 * sqrtT)
            + r_d * K * df_d * norm.cdf(-d2)
            - r_f * S * df_f * norm.cdf(-d1)
        ) / 365.0

    # Rho (per 1% rate move)
    if option_type == "call":
        rho = K * T * df_d * norm.cdf(d2) / 100.0
    else:
        rho = -K * T * df_d * norm.cdf(-d2) / 100.0

    return BSGreeks(
        delta=delta, gamma=gamma, vega=vega,
        vanna=vanna, volga=volga, theta=theta, rho=rho
    )


def implied_vol(
    market_price: float,
    S: float,
    K: float,
    r_d: float,
    r_f: float,
    T: float,
    option_type: Literal["call", "put"] = "call",
    tol: float = 1e-8,
    max_iter: int = 200,
) -> float:
    """
    Newton-Raphson implied volatility inversion.
    Robust fallback to Brent's method if Newton diverges.
    """
    from scipy.optimize import brentq

    def objective(sigma):
        return black_scholes_price(S, K, r_d, r_f, sigma, T, option_type) - market_price

    # Newton-Raphson with vega as derivative
    sigma = 0.15  # initial guess
    for _ in range(max_iter):
        price = black_scholes_price(S, K, r_d, r_f, sigma, T, option_type)
        vega = black_scholes_greeks(S, K, r_d, r_f, sigma, T, option_type).vega
        if abs(vega) < 1e-12:
            break
        err = price - market_price
        if abs(err) < tol:
            return sigma
        sigma -= err / vega
        sigma = max(sigma, 1e-6)

    # Fallback to Brent
    try:
        return brentq(objective, 1e-6, 5.0, xtol=tol, maxiter=max_iter)
    except ValueError:
        return float("nan")
