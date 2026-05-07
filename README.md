# vanna-volga-fx

Production-grade Vanna-Volga (VV) FX options pricer. Builds the implied volatility smile from standard interbank market quotes and prices vanilla and exotic FX options with full smile adjustments.

Built during an internship at **Exiom Partners** (FX structured products desk).

## Theory

### Why Vanna-Volga?

The Black-Scholes model assumes constant volatility. In FX markets, implied volatility varies with strike — the *smile*. The market quotes this smile via three standardized instruments:

| Quote | Definition |
|---|---|
| ATM | At-the-money delta-neutral straddle vol |
| 25Δ RR | Risk reversal: σ(25Δ call) − σ(25Δ put) |
| 25Δ BF | Butterfly: [σ(25Δ call) + σ(25Δ put)]/2 − σ(ATM) |

The VV method prices any option by hedging its **vega**, **vanna** (∂²V/∂S∂σ), and **volga** (∂²V/∂σ²) exposure with the three liquid pillars.

### Pricing Formula

For an exotic option X, solve the 3×3 hedge system:

```
[ν₁   ν₂   ν₃  ] [x₁]   [ν_X  ]
[∂ν₁  ∂ν₂  ∂ν₃ ] [x₂] = [∂ν_X ]     ν = vega
[νd₁  νd₂  νd₃ ] [x₃]   [νd_X ]     ∂ν = vanna, νd = volga
```

The VV price is:

```
P_VV(X) = P_BS(X) + Σᵢ xᵢ · [P_mkt(Kᵢ) − P_BS(Kᵢ)]
```

The correction is the cost of replicating X's vol sensitivity using liquid instruments.

### Key Greeks

```
Vanna = ∂²V/∂S∂σ = −exp(−r_f·T)·φ(d₁)·d₂/σ
Volga = ∂²V/∂σ²  =  S·exp(−r_f·T)·φ(d₁)·√T·d₁·d₂/σ
```

These second-order Greeks determine how much a position suffers/benefits from vol and spot moves simultaneously (vanna) and from vol-of-vol (volga).

## Install

```bash
pip install -e ".[dev]"
```

## Usage

```python
from vv_fx import FXMarketData, VolPillar, VannaVolgaPricer, SmileCalibrator

# Market snapshot (interbank quotes)
market = FXMarketData(
    spot=1.0800,
    r_d=0.04,   # USD
    r_f=0.025,  # EUR
    pair="EURUSD",
    pillars=[
        VolPillar("1M", 1/12, sigma_atm=0.072, rr_25d=-0.0028, bf_25d=0.0018),
        VolPillar("3M", 0.25, sigma_atm=0.075, rr_25d=-0.0035, bf_25d=0.0022),
        VolPillar("1Y", 1.0,  sigma_atm=0.078, rr_25d=-0.0042, bf_25d=0.0028),
    ],
)

# Price vanilla with VV smile adjustment
pricer = VannaVolgaPricer(market)
adj = pricer.price(K=1.10, T=0.25, option_type="call")
print(f"BS price:       {adj.bs_price:.6f}")
print(f"VV correction: {adj.vv_correction:+.6f}")
print(f"VV price:       {adj.vv_price:.6f}")
print(f"VV impl. vol:   {adj.vv_implied_vol:.4%}")

# Build full smile
strikes, vols = pricer.vol_smile(market.get_pillar("3M"), n_strikes=50)

# Price barrier option
from vv_fx import BarrierOption
barrier = BarrierOption(K=1.10, H=1.05, T=0.25, option_type="call", barrier_type="down-out")
result = barrier.price(market)
print(f"Barrier VV price: {result['vv_price']:.6f}")

# Calibrate full surface with SVI
cal = SmileCalibrator(market).calibrate(fit_svi=True)
```

## Products

| Product | Method |
|---|---|
| Vanilla call/put | VV hedge system (exact) |
| Barrier (single) | BS analytic + VV survival-prob weighting |
| Double barrier | Ikeda-Kunitomo series + VV correction |
| Digital / binary | Call spread + VV |

## Architecture

```
src/vv_fx/
├── market_data.py      # VolPillar, FXMarketData, delta↔strike inversion
├── black_scholes.py    # Garman-Kohlhagen pricing + all Greeks (vanna, volga)
├── vanna_volga.py      # Core VV hedge system solver
├── smile.py            # VolSmile, SVI calibration, arbitrage checks
└── exotic.py           # Barrier, digital, double-barrier
```

## Arbitrage Checks

```python
smile = cal.smile("3M")
checks = smile.is_arbitrage_free()
# {"positive_vols": True, "butterfly_positive": True}
```

## References

- Castagna & Mercurio (2007). *The Vanna-Volga Method for Implied Volatilities*. Risk
- Castagna (2010). *FX Options and Smile Risk*. Wiley
- Wystup (2006). *FX Options and Structured Products*. Wiley
- Garman & Kohlhagen (1983). *Foreign currency option values*. JIE
