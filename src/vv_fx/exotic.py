"""
FX exotic option pricing via Vanna-Volga adjustment.

Products implemented:
- Barrier options (single knock-out/knock-in)
- Double barrier options
- Digital (binary) options
- Touch/no-touch options

For barriers, the VV correction uses the "survival probability" weighting:
    P_VV(barrier) ≈ P_BS(barrier) + p_surv * VV_correction(vanilla)

where p_surv is the risk-neutral probability of not hitting the barrier,
approximated from the BS barrier formula.

Reference: Castagna (2010), "FX Options and Structured Products", Ch. 3-4.
"""

from __future__ import annotations
import dataclasses
import numpy as np
from scipy.stats import norm
from typing import Literal, Optional

from .black_scholes import black_scholes_price, black_scholes_greeks
from .vanna_volga import VannaVolgaPricer, VVAdjustment
from .market_data import FXMarketData, VolPillar


def _bs_barrier_price(
    S: float,
    K: float,
    H: float,
    r_d: float,
    r_f: float,
    sigma: float,
    T: float,
    option_type: Literal["call", "put"],
    barrier_type: Literal["up-out", "down-out", "up-in", "down-in"],
) -> float:
    """
    Analytical Black-Scholes barrier option price (Garman-Kohlhagen).

    Uses the reflection principle: barrier options can be decomposed as
    vanilla options ± "reflected" options at the barrier level.
    """
    mu = (r_d - r_f - 0.5 * sigma ** 2)
    lam = np.sqrt(mu ** 2 + 2 * r_d * sigma ** 2) / sigma ** 2

    phi = 1 if option_type == "call" else -1
    eta = 1 if "down" in barrier_type else -1

    sqrtT = np.sqrt(T)

    def d1(x):
        return (np.log(S / x) + (r_d - r_f + 0.5 * sigma ** 2) * T) / (sigma * sqrtT)

    def d2(x):
        return d1(x) - sigma * sqrtT

    def x1(x):
        return np.log(S / x) / (sigma * sqrtT) + (1 + mu / sigma ** 2) * sigma * sqrtT

    def x2(x):
        return np.log(H ** 2 / (S * x)) / (sigma * sqrtT) + (1 + mu / sigma ** 2) * sigma * sqrtT

    df_d = np.exp(-r_d * T)
    df_f = np.exp(-r_f * T)

    A = phi * S * df_f * norm.cdf(phi * d1(K)) - phi * K * df_d * norm.cdf(phi * d2(K))
    B = phi * S * df_f * norm.cdf(phi * d1(H)) - phi * K * df_d * norm.cdf(phi * d2(H))
    C = (phi * S * df_f * (H / S) ** (2 * (mu / sigma ** 2 + 1)) * norm.cdf(eta * x1(K))
         - phi * K * df_d * (H / S) ** (2 * mu / sigma ** 2) * norm.cdf(eta * x2(K)))
    D = (phi * S * df_f * (H / S) ** (2 * (mu / sigma ** 2 + 1)) * norm.cdf(eta * x1(H))
         - phi * K * df_d * (H / S) ** (2 * mu / sigma ** 2) * norm.cdf(eta * x2(H)))

    # Check if barrier is already breached
    if "up" in barrier_type and S >= H:
        return 0.0 if "out" in barrier_type else black_scholes_price(S, K, r_d, r_f, sigma, T, option_type)
    if "down" in barrier_type and S <= H:
        return 0.0 if "out" in barrier_type else black_scholes_price(S, K, r_d, r_f, sigma, T, option_type)

    if barrier_type == "down-out":
        if K > H:
            return A - C
        else:
            return B - D
    elif barrier_type == "up-out":
        if K < H:
            return A - B + C - D
        else:
            return 0.0
    elif barrier_type == "down-in":
        vanilla = black_scholes_price(S, K, r_d, r_f, sigma, T, option_type)
        return vanilla - _bs_barrier_price(S, K, H, r_d, r_f, sigma, T, option_type, "down-out")
    else:  # up-in
        vanilla = black_scholes_price(S, K, r_d, r_f, sigma, T, option_type)
        return vanilla - _bs_barrier_price(S, K, H, r_d, r_f, sigma, T, option_type, "up-out")


@dataclasses.dataclass
class BarrierOption:
    """
    Single-barrier FX option with Vanna-Volga pricing.

    The VV correction for a barrier option uses a survival probability
    weighting to account for the reduced sensitivity near the barrier.
    """
    K: float       # Strike
    H: float       # Barrier level
    T: float       # Time to expiry
    option_type: Literal["call", "put"] = "call"
    barrier_type: Literal["up-out", "down-out", "up-in", "down-in"] = "down-out"

    def price(self, market: FXMarketData, pillar: Optional[VolPillar] = None) -> dict:
        """Price barrier option with VV adjustment."""
        if pillar is None:
            pillar = min(market.pillars, key=lambda p: abs(p.T - self.T))

        S, r_d, r_f = market.spot, market.r_d, market.r_f
        sigma = pillar.sigma_atm

        # BS barrier price
        bs_price = _bs_barrier_price(
            S, self.K, self.H, r_d, r_f, sigma, self.T,
            self.option_type, self.barrier_type
        )

        # VV correction on equivalent vanilla
        vv_pricer = VannaVolgaPricer(market)
        vanilla_adj = vv_pricer.price(self.K, self.T, self.option_type, pillar, sigma)

        # Survival probability weighting (Castagna approximation)
        surv_prob = self._survival_prob(S, r_d, r_f, sigma)
        vv_correction = surv_prob * vanilla_adj.vv_correction

        return {
            "bs_price": bs_price,
            "vv_correction": vv_correction,
            "vv_price": bs_price + vv_correction,
            "vanilla_vv_correction": vanilla_adj.vv_correction,
            "survival_prob": surv_prob,
        }

    def _survival_prob(self, S: float, r_d: float, r_f: float, sigma: float) -> float:
        """
        Probability of NOT hitting the barrier under risk-neutral measure.
        Approximated via reflection principle.
        """
        mu = r_d - r_f - 0.5 * sigma ** 2
        if "down" in self.barrier_type:
            if S <= self.H:
                return 0.0
            # P(min_{0≤s≤T} S_s > H) ≈ N(x) - (H/S)^(2μ/σ²) * N(y)
            x = (np.log(S / self.H) + mu * self.T) / (sigma * np.sqrt(self.T))
            y = (np.log(self.H / S) + mu * self.T) / (sigma * np.sqrt(self.T))
            return float(norm.cdf(x) - (self.H / S) ** (2 * mu / sigma ** 2) * norm.cdf(y))
        else:  # up barrier
            if S >= self.H:
                return 0.0
            x = (np.log(self.H / S) - mu * self.T) / (sigma * np.sqrt(self.T))
            y = (np.log(self.H / S) + mu * self.T) / (sigma * np.sqrt(self.T))
            return float(norm.cdf(x) - (self.H / S) ** (2 * mu / sigma ** 2) * norm.cdf(-y))


@dataclasses.dataclass
class DigitalOption:
    """
    FX digital (binary) option: pays 1 unit of domestic if S_T > K (call) or S_T < K (put).
    Priced via VV-adjusted density (call/put spread approximation).
    """
    K: float
    T: float
    option_type: Literal["call", "put"] = "call"
    eps: float = 0.01  # Call spread width for approximation

    def price(self, market: FXMarketData, pillar: Optional[VolPillar] = None) -> dict:
        """Price digital as call spread: [C(K-ε) - C(K+ε)] / (2ε)."""
        if pillar is None:
            pillar = min(market.pillars, key=lambda p: abs(p.T - self.T))

        S, r_d, r_f = market.spot, market.r_d, market.r_f
        vv_pricer = VannaVolgaPricer(market)

        eps = self.eps * self.K  # relative spread

        if self.option_type == "call":
            adj_lo = vv_pricer.price(self.K - eps, self.T, "call", pillar)
            adj_hi = vv_pricer.price(self.K + eps, self.T, "call", pillar)
            bs_price = (adj_lo.bs_price - adj_hi.bs_price) / (2 * eps)
            vv_price = (adj_lo.vv_price - adj_hi.vv_price) / (2 * eps)
        else:
            adj_lo = vv_pricer.price(self.K - eps, self.T, "put", pillar)
            adj_hi = vv_pricer.price(self.K + eps, self.T, "put", pillar)
            bs_price = (adj_hi.bs_price - adj_lo.bs_price) / (2 * eps)
            vv_price = (adj_hi.vv_price - adj_lo.vv_price) / (2 * eps)

        return {
            "bs_price": bs_price,
            "vv_price": vv_price,
            "vv_correction": vv_price - bs_price,
        }


@dataclasses.dataclass
class DoubleBarrierOption:
    """
    Double knock-out option: knocked out if S_T touches either barrier.
    Priced via series expansion (Ikeda-Kunitomo 1992).
    """
    K: float
    L: float  # Lower barrier
    U: float  # Upper barrier
    T: float
    option_type: Literal["call", "put"] = "call"
    n_terms: int = 5  # Series truncation

    def bs_price(self, S: float, r_d: float, r_f: float, sigma: float) -> float:
        """Ikeda-Kunitomo series expansion."""
        mu = r_d - r_f - 0.5 * sigma ** 2
        df_d = np.exp(-r_d * self.T)
        df_f = np.exp(-r_f * self.T)
        sqrtT = np.sqrt(self.T)

        lnUL = np.log(self.U / self.L)
        price = 0.0

        for n in range(-self.n_terms, self.n_terms + 1):
            Hn = (self.U / self.L) ** (2 * n)
            Sn_plus = S * (self.U / self.L) ** (2 * n)
            Sn_minus = S * (self.L / self.U) ** (2 * n)

            for sign, Sn in [(1, Sn_plus), (-1, Sn_minus)]:
                d1 = (np.log(Sn / self.K) + (r_d - r_f + 0.5 * sigma ** 2) * self.T) / (sigma * sqrtT)
                d2 = d1 - sigma * sqrtT

                if self.option_type == "call":
                    term = (Sn * df_f * norm.cdf(d1) - self.K * df_d * norm.cdf(d2))
                else:
                    term = (self.K * df_d * norm.cdf(-d2) - Sn * df_f * norm.cdf(-d1))

                lam = (self.U / self.L) ** (n * (mu / sigma ** 2 - 1))
                price += sign * lam * term if n != 0 else term

        return max(price, 0.0)
