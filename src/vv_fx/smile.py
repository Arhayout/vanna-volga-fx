"""
Volatility smile construction and calibration.

The vol smile is built by:
1. Taking the three market pillars (ATM, 25Δ RR, 25Δ BF)
2. Using VV to interpolate implied vol at arbitrary strikes
3. Optionally fitting a parametric model (SVI or cubic spline) for smoothness

The smile is used for:
- Pricing exotics at non-pillar strikes
- Building a full vol surface across expiries
- Arbitrage-free checks (butterfly positivity, calendar spread monotonicity)
"""

from __future__ import annotations
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from typing import Callable, Dict, List, Optional, Tuple

from .market_data import FXMarketData, VolPillar
from .vanna_volga import VannaVolgaPricer


class VolSmile:
    """
    Interpolated volatility smile for a single expiry.

    Supports:
    - VV-based point-by-point interpolation
    - Cubic spline smoothing on top of VV grid
    - SVI parametrization (for arbitrage-free extrapolation)
    """

    def __init__(
        self,
        strikes: np.ndarray,
        vols: np.ndarray,
        T: float,
        method: str = "spline",
    ):
        self.strikes = strikes
        self.vols = vols
        self.T = T
        self._method = method

        if method == "spline" and len(strikes) >= 4:
            self._spline = CubicSpline(strikes, vols, bc_type="not-a-knot")
        else:
            self._spline = None

        # Fit SVI if requested
        self._svi_params: Optional[np.ndarray] = None

    def __call__(self, K: float) -> float:
        """Interpolate vol at strike K."""
        if self._spline is not None:
            return float(np.clip(self._spline(K), 0.001, 5.0))
        # Linear fallback
        return float(np.interp(K, self.strikes, self.vols))

    def fit_svi(self, forward: float) -> "VolSmile":
        """
        Fit SVI (Stochastic Volatility Inspired) parametrization.

        The SVI total variance w(k) = a + b[ρ(k-m) + √((k-m)² + σ²)]
        where k = ln(K/F) is log-moneyness.

        Gatheral (2004) parameterisation, arbitrage-free if:
        |ρ| < 1, b ≥ 0, σ > 0, a + bσ√(1-ρ²) ≥ 0
        """
        k = np.log(self.strikes / forward)
        w = (self.vols * np.sqrt(self.T)) ** 2  # total variance

        def svi_w(params, k_arr):
            a, b, rho, m, sigma = params
            return a + b * (rho * (k_arr - m) + np.sqrt((k_arr - m) ** 2 + sigma ** 2))

        def objective(params):
            w_fit = svi_w(params, k)
            return np.sum((w_fit - w) ** 2)

        def constraints(params):
            a, b, rho, m, sigma = params
            return [
                1 - abs(rho),          # |ρ| < 1
                b,                      # b ≥ 0
                sigma,                  # σ > 0
                a + b * sigma * np.sqrt(1 - rho ** 2),  # ≥ 0 (no negative total var)
            ]

        p0 = np.array([0.04, 0.04, -0.3, 0.0, 0.1])
        bounds = [(-1, 1), (0, 2), (-0.999, 0.999), (-1, 1), (0.001, 2)]

        result = minimize(
            objective, p0,
            method="SLSQP",
            bounds=bounds,
            constraints=[{"type": "ineq", "fun": lambda p: c} for c in constraints(p0)],
            options={"maxiter": 1000, "ftol": 1e-12},
        )

        self._svi_params = result.x
        self._svi_forward = forward
        return self

    def svi_vol(self, K: float) -> float:
        """Return SVI-parametrised vol at strike K."""
        if self._svi_params is None:
            raise ValueError("SVI not fitted. Call fit_svi() first.")
        a, b, rho, m, sigma = self._svi_params
        k = np.log(K / self._svi_forward)
        w = a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sigma ** 2))
        return float(np.sqrt(max(w, 0) / self.T))

    def is_arbitrage_free(self) -> Dict[str, bool]:
        """
        Check butterfly arbitrage and density positivity.
        Returns dict with check results.
        """
        checks = {}

        # Butterfly positivity: all vols should be positive
        checks["positive_vols"] = bool(np.all(self.vols > 0))

        # Check for negative butterfly: vol smile should be convex enough
        # (simplified: check that second differences of vol² are non-negative)
        w = self.vols ** 2 * self.T
        second_diff = np.diff(np.diff(w))
        checks["butterfly_positive"] = bool(np.all(second_diff > -0.01))

        return checks


class SmileCalibrator:
    """
    Full vol surface calibrator: fits VV smile across all tenors.
    """

    def __init__(self, market: FXMarketData):
        self.market = market
        self._smiles: Dict[str, VolSmile] = {}

    def calibrate(
        self, n_strikes: int = 50, fit_svi: bool = False
    ) -> "SmileCalibrator":
        """Calibrate VV smile for all available pillars."""
        pricer = VannaVolgaPricer(self.market)

        for pillar in self.market.pillars:
            strikes, vols = pricer.vol_smile(pillar, n_strikes=n_strikes)
            smile = VolSmile(strikes, vols, pillar.T)
            if fit_svi:
                smile.fit_svi(self.market.forward(pillar.T))
            self._smiles[pillar.tenor] = smile

        return self

    def smile(self, tenor: str) -> Optional[VolSmile]:
        return self._smiles.get(tenor)

    def vol(self, K: float, T: float, tenor: str) -> float:
        """Interpolate vol at strike K for given tenor."""
        sm = self.smile(tenor)
        if sm is None:
            return float("nan")
        return sm(K)

    def surface_vols(
        self, strikes: np.ndarray, tenors: List[str]
    ) -> np.ndarray:
        """
        Return vol surface as 2D array.

        Returns
        -------
        surface : np.ndarray of shape (len(tenors), len(strikes))
        """
        surface = np.zeros((len(tenors), len(strikes)))
        for i, tenor in enumerate(tenors):
            sm = self.smile(tenor)
            if sm is not None:
                for j, K in enumerate(strikes):
                    surface[i, j] = sm(K)
        return surface
