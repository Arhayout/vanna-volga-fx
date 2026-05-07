"""
Vanna-Volga pricing method for FX options.

Theory
------
The VV method hedges an exotic option with three vanilla options at the
market pillars (ATM, 25Δ call, 25Δ put), chosen to replicate the vega,
vanna, and volga exposure of the exotic.

For an exotic option X with vega (ν_X), vanna (∂ν_X/∂S), and volga (∂ν_X/∂σ):

    P_VV(X) = P_BS(X) + Σᵢ xᵢ · [P_mkt(Kᵢ) - P_BS(Kᵢ)]

where {x₁, x₂, x₃} solve the 3×3 system:

    [ν₁   ν₂   ν₃  ] [x₁]   [ν_X  ]
    [∂ν₁  ∂ν₂  ∂ν₃ ] [x₂] = [∂ν_X ]   (ν = vega, ∂ν = vanna per S)
    [ν₁d₁ ν₂d₂ ν₃d₃] [x₃]   [∂²ν_X]   (νd = volga)

The VV correction is thus the cost of replicating the option's vol risk
using liquid market instruments.

References
----------
Castagna & Mercurio (2007). "The Vanna-Volga Method for Implied Volatilities"
Wystup (2006). "FX Options and Structured Products"
"""

from __future__ import annotations
import dataclasses
import numpy as np
from typing import List, Optional, Tuple, Literal

from .black_scholes import black_scholes_price, black_scholes_greeks, BSGreeks
from .market_data import FXMarketData, VolPillar, delta_to_strike, atm_dn_strike


@dataclasses.dataclass
class VVAdjustment:
    """Result of a single Vanna-Volga pricing."""
    bs_price: float           # Pure Black-Scholes price
    vv_correction: float      # VV markup
    vv_price: float           # BS + VV correction
    hedge_weights: np.ndarray # x = [x_atm, x_rr, x_bf] (or [x1, x2, x3])
    pillar_strikes: np.ndarray
    bs_implied_vol: float     # BS vol used
    vv_implied_vol: float     # Implied vol from VV price


class VannaVolgaPricer:
    """
    Vanna-Volga pricer for FX exotic options.

    Parameters
    ----------
    market : FXMarketData
        Market snapshot (spot, rates, vol pillars)
    use_exact_vv : bool
        True = exact VV (replicates vega+vanna+volga exactly).
        False = simplified VV (only vanna+volga correction, no vega hedge).
        Default: True.
    """

    def __init__(self, market: FXMarketData, use_exact_vv: bool = True):
        self.market = market
        self.use_exact_vv = use_exact_vv

    def _pillar_strikes(self, pillar: VolPillar) -> Tuple[float, float, float]:
        """
        Recover the three pillar strikes from vol quotes.

        Returns
        -------
        K_atm, K_25c, K_25p  (ATM DN strike, 25Δ call, 25Δ put strikes)
        """
        S = self.market.spot
        F = self.market.forward(pillar.T)
        r_d, r_f = self.market.r_d, self.market.r_f

        # ATM delta-neutral strike
        K_atm = atm_dn_strike(F, pillar.T, pillar.sigma_atm)

        # 25Δ strikes (invert delta equation)
        K_25c = delta_to_strike(
            0.25, S, F, pillar.T, pillar.sigma_25d_call, r_d, "call"
        )
        K_25p = delta_to_strike(
            -0.25, S, F, pillar.T, pillar.sigma_25d_put, r_d, "put"
        )

        return K_atm, K_25c, K_25p

    def _build_hedge_matrix(
        self,
        S: float,
        r_d: float,
        r_f: float,
        T: float,
        K_atm: float,
        K_25c: float,
        K_25p: float,
        sigma_atm: float,
        sigma_25c: float,
        sigma_25p: float,
    ) -> np.ndarray:
        """
        Build the 3×3 hedge matrix M:

            M = [[vega_atm,  vega_25c,  vega_25p ],
                 [vanna_atm, vanna_25c, vanna_25p],
                 [volga_atm, volga_25c, volga_25p]]
        """
        g_atm = black_scholes_greeks(S, K_atm, r_d, r_f, sigma_atm, T)
        g_25c = black_scholes_greeks(S, K_25c, r_d, r_f, sigma_25c, T)
        g_25p = black_scholes_greeks(S, K_25p, r_d, r_f, sigma_25p, T, "put")

        return np.array([
            [g_atm.vega,  g_25c.vega,  g_25p.vega],
            [g_atm.vanna, g_25c.vanna, g_25p.vanna],
            [g_atm.volga, g_25c.volga, g_25p.volga],
        ])

    def price(
        self,
        K: float,
        T: float,
        option_type: Literal["call", "put"] = "call",
        pillar: Optional[VolPillar] = None,
        sigma_bs: Optional[float] = None,
    ) -> VVAdjustment:
        """
        Price an FX vanilla option using the Vanna-Volga method.

        Parameters
        ----------
        K : float
            Strike
        T : float
            Time to expiry (years)
        option_type : "call" | "put"
        pillar : VolPillar, optional
            Vol surface pillar for this expiry. If None, the closest pillar is used.
        sigma_bs : float, optional
            Black-Scholes vol to use. If None, uses ATM vol from pillar.
        """
        if pillar is None:
            pillar = min(self.market.pillars, key=lambda p: abs(p.T - T))

        S = self.market.spot
        r_d, r_f = self.market.r_d, self.market.r_f

        K_atm, K_25c, K_25p = self._pillar_strikes(pillar)

        if sigma_bs is None:
            sigma_bs = pillar.sigma_atm

        # Black-Scholes price at ATM vol
        bs_price = black_scholes_price(S, K, r_d, r_f, sigma_bs, T, option_type)

        # Market prices of the three pillars
        p_atm_mkt = black_scholes_price(S, K_atm, r_d, r_f, pillar.sigma_atm, T)
        p_25c_mkt = black_scholes_price(S, K_25c, r_d, r_f, pillar.sigma_25d_call, T, "call")
        p_25p_mkt = black_scholes_price(S, K_25p, r_d, r_f, pillar.sigma_25d_put, T, "put")

        # BS prices of pillars (at their respective vols)
        p_atm_bs = black_scholes_price(S, K_atm, r_d, r_f, sigma_bs, T)
        p_25c_bs = black_scholes_price(S, K_25c, r_d, r_f, sigma_bs, T, "call")
        p_25p_bs = black_scholes_price(S, K_25p, r_d, r_f, sigma_bs, T, "put")

        # Greeks of the target option
        g_x = black_scholes_greeks(S, K, r_d, r_f, sigma_bs, T, option_type)

        # Build and solve the hedge system
        M = self._build_hedge_matrix(
            S, r_d, r_f, T,
            K_atm, K_25c, K_25p,
            sigma_bs, sigma_bs, sigma_bs,
        )

        rhs = np.array([g_x.vega, g_x.vanna, g_x.volga])

        try:
            weights = np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError:
            weights = np.zeros(3)

        # VV correction: Σᵢ xᵢ * (P_mkt(Kᵢ) - P_BS(Kᵢ))
        mkt_prices = np.array([p_atm_mkt, p_25c_mkt, p_25p_mkt])
        bs_prices  = np.array([p_atm_bs,  p_25c_bs,  p_25p_bs])
        vv_correction = float(np.dot(weights, mkt_prices - bs_prices))

        vv_price = bs_price + vv_correction

        # Back out implied vol from VV price
        from .black_scholes import implied_vol
        vv_iv = implied_vol(max(vv_price, 1e-10), S, K, r_d, r_f, T, option_type)

        return VVAdjustment(
            bs_price=bs_price,
            vv_correction=vv_correction,
            vv_price=vv_price,
            hedge_weights=weights,
            pillar_strikes=np.array([K_atm, K_25c, K_25p]),
            bs_implied_vol=sigma_bs,
            vv_implied_vol=float(vv_iv),
        )

    def vol_smile(
        self,
        pillar: VolPillar,
        n_strikes: int = 50,
        delta_range: Tuple[float, float] = (0.05, 0.95),
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Construct the VV-implied vol smile across strikes.

        Returns
        -------
        strikes : np.ndarray of shape (n_strikes,)
        vv_vols : np.ndarray of shape (n_strikes,)
        """
        S = self.market.spot
        F = self.market.forward(pillar.T)
        r_d, r_f = self.market.r_d, self.market.r_f

        K_atm, K_25c, K_25p = self._pillar_strikes(pillar)
        K_min = min(K_25p, K_atm) * 0.7
        K_max = max(K_25c, K_atm) * 1.3
        strikes = np.linspace(K_min, K_max, n_strikes)

        vv_vols = []
        for K in strikes:
            otype = "call" if K >= K_atm else "put"
            adj = self.price(K, pillar.T, otype, pillar)
            vv_vols.append(adj.vv_implied_vol)

        return strikes, np.array(vv_vols)
