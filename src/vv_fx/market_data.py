"""
FX market data structures.

Standard FX vol market convention uses three pillars:
  - ATM:   At-the-money straddle volatility (delta-neutral strike)
  - 25Δ RR: 25-delta risk reversal = σ(25Δ call) - σ(25Δ put)
  - 25Δ BF: 25-delta butterfly = [σ(25Δ call) + σ(25Δ put)] / 2 - σ(ATM)

These are the quantities quoted in the interbank FX options market.
We recover individual strike vols from these three pillars.
"""

from __future__ import annotations
import dataclasses
from typing import Optional
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq


@dataclasses.dataclass
class VolPillar:
    """Standard FX vol market quotes for a single expiry."""
    tenor: str              # e.g. "1W", "1M", "3M", "6M", "1Y"
    T: float                # time to expiry in years
    sigma_atm: float        # ATM (DN) straddle vol
    rr_25d: float           # 25Δ risk reversal (call - put)
    bf_25d: float           # 25Δ butterfly ([c+p]/2 - ATM)
    rr_10d: float = 0.0     # 10Δ risk reversal (optional)
    bf_10d: float = 0.0     # 10Δ butterfly (optional)

    @property
    def sigma_25d_call(self) -> float:
        return self.sigma_atm + self.bf_25d + 0.5 * self.rr_25d

    @property
    def sigma_25d_put(self) -> float:
        return self.sigma_atm + self.bf_25d - 0.5 * self.rr_25d

    @property
    def sigma_10d_call(self) -> float:
        return self.sigma_atm + self.bf_10d + 0.5 * self.rr_10d

    @property
    def sigma_10d_put(self) -> float:
        return self.sigma_atm + self.bf_10d - 0.5 * self.rr_10d


@dataclasses.dataclass
class FXMarketData:
    """
    Full market snapshot for an FX pair.

    Parameters
    ----------
    spot : float
        Current spot FX rate (units of domestic per foreign, e.g. EURUSD = 1.08)
    r_d : float
        Domestic risk-free rate (continuously compounded)
    r_f : float
        Foreign risk-free rate (continuously compounded)
    pillars : list of VolPillar
        Vol surface pillars (one per expiry)
    pair : str
        Currency pair label, e.g. "EURUSD"
    """
    spot: float
    r_d: float
    r_f: float
    pillars: list[VolPillar]
    pair: str = "EURUSD"

    def forward(self, T: float) -> float:
        """Garman-Kohlhagen forward: F = S * exp((r_d - r_f) * T)"""
        return self.spot * np.exp((self.r_d - self.r_f) * T)

    def get_pillar(self, tenor: str) -> Optional[VolPillar]:
        """Return pillar by tenor string."""
        for p in self.pillars:
            if p.tenor == tenor:
                return p
        return None


def delta_to_strike(
    delta: float,
    S: float,
    F: float,
    T: float,
    sigma: float,
    r_d: float,
    option_type: str = "call",
    delta_convention: str = "spot",
) -> float:
    """
    Invert delta to find strike.

    For spot delta convention:
        Δ_call = exp(-r_f * T) * N(d1)
        Δ_put  = -exp(-r_f * T) * N(-d1)
    where d1 = [ln(F/K) + σ²T/2] / (σ√T)

    Parameters
    ----------
    delta : float
        Target delta (e.g. 0.25 for 25Δ call, -0.25 for 25Δ put)
    S, F, T, sigma : float
        Spot, forward, time, vol
    delta_convention : "spot" | "forward"
    """
    r_f = -np.log(F / S) / T + r_d  # recover r_f from F = S*exp((r_d-r_f)*T)

    def d1(K):
        return (np.log(F / K) + 0.5 * sigma ** 2 * T) / (sigma * np.sqrt(T))

    if option_type == "call":
        if delta_convention == "spot":
            objective = lambda K: np.exp(-r_f * T) * norm.cdf(d1(K)) - delta
        else:
            objective = lambda K: norm.cdf(d1(K)) - delta
    else:
        if delta_convention == "spot":
            objective = lambda K: -np.exp(-r_f * T) * norm.cdf(-d1(K)) - delta
        else:
            objective = lambda K: -norm.cdf(-d1(K)) - delta

    # Bracket the root
    K_lo, K_hi = F * 0.01, F * 10.0
    return brentq(objective, K_lo, K_hi, xtol=1e-10, maxiter=200)


def atm_dn_strike(F: float, T: float, sigma: float) -> float:
    """
    Delta-neutral (DN) ATM strike:
        K_DN = F * exp(σ²T/2)
    For delta-neutral straddle, Δ_call + Δ_put = 0.
    """
    return F * np.exp(0.5 * sigma ** 2 * T)
