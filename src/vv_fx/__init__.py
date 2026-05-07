"""
vanna-volga-fx
~~~~~~~~~~~~~~
Production-grade Vanna-Volga FX options pricer and vol smile builder.

Implements the Vanna-Volga (VV) method for constructing the implied volatility
smile in FX markets, calibrating to the standard market pillars (ATM, 25Δ RR,
25Δ BF) and pricing exotic FX options with VV adjustments.

Based on:
- Castagna & Mercurio (2007): "The Vanna-Volga Method for Implied Volatilities"
- Castagna (2010): "FX Options and Smile Risk"
- Wystup (2006): "FX Options and Structured Products"
"""

from .market_data import FXMarketData, VolPillar
from .black_scholes import black_scholes_price, black_scholes_greeks, BSGreeks
from .vanna_volga import VannaVolgaPricer, VVAdjustment
from .smile import VolSmile, SmileCalibrator
from .exotic import BarrierOption, DigitalOption, DoubleBarrierOption

__all__ = [
    "FXMarketData",
    "VolPillar",
    "black_scholes_price",
    "black_scholes_greeks",
    "BSGreeks",
    "VannaVolgaPricer",
    "VVAdjustment",
    "VolSmile",
    "SmileCalibrator",
    "BarrierOption",
    "DigitalOption",
    "DoubleBarrierOption",
]
