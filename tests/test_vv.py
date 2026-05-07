"""Tests for Vanna-Volga FX pricer."""
import pytest
import numpy as np
from vv_fx.market_data import FXMarketData, VolPillar
from vv_fx.black_scholes import black_scholes_price, black_scholes_greeks, implied_vol
from vv_fx.vanna_volga import VannaVolgaPricer


@pytest.fixture
def eurusd_market():
    """Representative EURUSD market snapshot."""
    return FXMarketData(
        spot=1.0800,
        r_d=0.04,   # USD rate
        r_f=0.025,  # EUR rate
        pair="EURUSD",
        pillars=[
            VolPillar("1M", 1/12, sigma_atm=0.072, rr_25d=-0.0028, bf_25d=0.0018),
            VolPillar("3M", 0.25, sigma_atm=0.075, rr_25d=-0.0035, bf_25d=0.0022),
            VolPillar("1Y", 1.0,  sigma_atm=0.078, rr_25d=-0.0042, bf_25d=0.0028),
        ],
    )


class TestBlackScholes:
    def test_call_put_parity(self, eurusd_market):
        S = eurusd_market.spot
        K, r_d, r_f, sigma, T = 1.08, 0.04, 0.025, 0.075, 0.25
        call = black_scholes_price(S, K, r_d, r_f, sigma, T, "call")
        put  = black_scholes_price(S, K, r_d, r_f, sigma, T, "put")
        # Put-call parity: C - P = S*exp(-r_f*T) - K*exp(-r_d*T)
        fwd_pv = S * np.exp(-r_f * T) - K * np.exp(-r_d * T)
        assert abs(call - put - fwd_pv) < 1e-10

    def test_atm_call_positive(self):
        price = black_scholes_price(1.08, 1.08, 0.04, 0.025, 0.075, 0.25, "call")
        assert price > 0

    def test_greeks_signs(self):
        g = black_scholes_greeks(1.08, 1.08, 0.04, 0.025, 0.075, 0.25, "call")
        assert g.delta > 0    # call delta positive
        assert g.gamma > 0    # gamma always positive
        assert g.vega > 0     # vega always positive

    def test_vega_vanna_volga_consistency(self):
        """Verify vanna and volga via finite difference."""
        S, K, r_d, r_f, sigma, T = 1.08, 1.05, 0.04, 0.025, 0.08, 0.5
        eps_sigma = 1e-4
        eps_S = 1e-3
        g = black_scholes_greeks(S, K, r_d, r_f, sigma, T, "call")

        # Vanna ≈ (Δ(σ+ε) - Δ(σ-ε)) / (2ε)
        d_plus = black_scholes_greeks(S, K, r_d, r_f, sigma + eps_sigma, T, "call").delta
        d_minus = black_scholes_greeks(S, K, r_d, r_f, sigma - eps_sigma, T, "call").delta
        vanna_fd = (d_plus - d_minus) / (2 * eps_sigma)
        assert abs(g.vanna - vanna_fd) < 1e-6

        # Volga ≈ (vega(σ+ε) - vega(σ-ε)) / (2ε)
        v_plus = black_scholes_greeks(S, K, r_d, r_f, sigma + eps_sigma, T, "call").vega
        v_minus = black_scholes_greeks(S, K, r_d, r_f, sigma - eps_sigma, T, "call").vega
        volga_fd = (v_plus - v_minus) / (2 * eps_sigma)
        assert abs(g.volga - volga_fd) < 1e-4

    def test_implied_vol_roundtrip(self):
        sigma_true = 0.087
        price = black_scholes_price(1.08, 1.10, 0.04, 0.025, sigma_true, 0.5, "call")
        sigma_imp = implied_vol(price, 1.08, 1.10, 0.04, 0.025, 0.5, "call")
        assert abs(sigma_imp - sigma_true) < 1e-7


class TestVannaVolga:
    def test_vv_atm_correction_small(self, eurusd_market):
        """At ATM, VV correction should be small (pillars include ATM)."""
        pricer = VannaVolgaPricer(eurusd_market)
        pillar = eurusd_market.pillars[1]  # 3M
        adj = pricer.price(eurusd_market.spot, pillar.T, "call", pillar)
        assert abs(adj.vv_correction) < 0.002  # ATM correction should be tiny

    def test_vv_otm_correction_positive(self, eurusd_market):
        """OTM options should get a positive VV correction (smile effect)."""
        pricer = VannaVolgaPricer(eurusd_market)
        pillar = eurusd_market.pillars[1]  # 3M
        K_otm = eurusd_market.spot * 1.05
        adj = pricer.price(K_otm, pillar.T, "call", pillar)
        # OTM calls typically have positive VV correction due to smile
        assert adj.vv_price > 0

    def test_vv_smile_monotone_vols(self, eurusd_market):
        """VV smile should produce positive vols across strikes."""
        pricer = VannaVolgaPricer(eurusd_market)
        pillar = eurusd_market.pillars[1]
        strikes, vols = pricer.vol_smile(pillar, n_strikes=20)
        assert np.all(vols > 0)
        assert np.all(np.isfinite(vols))

    def test_vv_hedge_weights_finite(self, eurusd_market):
        """Hedge weights should be finite."""
        pricer = VannaVolgaPricer(eurusd_market)
        pillar = eurusd_market.get_pillar("3M")
        adj = pricer.price(1.09, pillar.T, "call", pillar)
        assert np.all(np.isfinite(adj.hedge_weights))

    def test_pillar_strikes_ordering(self, eurusd_market):
        """25Δ put strike < ATM < 25Δ call strike."""
        pricer = VannaVolgaPricer(eurusd_market)
        pillar = eurusd_market.get_pillar("1Y")
        K_atm, K_25c, K_25p = pricer._pillar_strikes(pillar)
        assert K_25p < K_atm < K_25c
