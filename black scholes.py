import math
import matplotlib.pyplot as plt
import numpy as np
from cranknicolson import cn_bs_call

from scipy.linalg import solve_banded
from scipy.stats import norm
from dataclasses import dataclass, field

'''come up with examples of inputs to showcase capabilities of this code'''

class Config:
    '''All inputs here'''
    # Market / contract
    S: float = 80.0        # Current spot price
    K: float  = 80.0       # Strike price
    T: float  = 3.0         # Time to maturity (yrs)
    r: float  = 0.05        # Risk-free rate (annualised, continuous)
    sigma: float = 0.40     # Stock volatility (annualised)

    # Finite-difference grid
    M: int = 500            # Spatial steps (S-axis)
    N: int = 500            # Time steps (tau-axis)
    Sbig: float = 4.0       # Large enough so BC doesn't distort solution

    # Sensitivity sweep ranges
    sigma_range: tuple[float, float] = (0.05, 0.80)
    strike_range: tuple[float, float] = (60.0, 140.0)
    maturity_range: tuple[float, float] = (0.05, 2.00)
    n_sweep: int = 18       # Points in each sensitivity sweep
    
# Analytic Black-Scholes solution formulas
def bs_call_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
    '''Analytic Black-Scholes call price'''
    S, K, T, r, sigma = float(S), float(K), float(T), float(r), float(sigma)
    if T <= 0:
        return max(S - K, 0.0)
    if sigma <= 0:
        return max(S - K * math.exp(-r * T), 0.0)
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)

def bs_put_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
    '''Analytic Black-Scholes put price'''
    return bs_call_price(S, K, T, r, sigma) - S + K * math.exp(-r * T)

def Wplot(
    x_vals: np.ndarray,
    xlabel: str,
    title: str,
    cfg: Config,
    param_name: str,
               ) -> None:
    fd_prices, an_prices = [], []
    base = dict(S=cfg.S, K=cfg.K, T=cfg.T, r=cfg.r, sigma=cfg.sigma)
 
    for x in x_vals:
        params = {**base, param_name: x}
        p_fd, _, _ = cn_bs_call(
            **params, Sbig=cfg.Sbig, M=cfg.M, N=cfg.N
        )
        fd_prices.append(p_fd)
        an_prices.append(bs_call_price(**params))
    _, ax = plt.subplots()
    ax.plot(x_vals, fd_prices, marker="o", label="FD (Crank-Nicolson)")
    ax.plot(x_vals, an_prices, marker="x", linestyle="--", label="Analytic BS")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Call price")
    ax.legend()
    plt.tight_layout()
    plt.show()
    
def compare_single_case(cfg: Config) -> None:
    '''price of one stock, show solution'''
    fd_price, S_grid, V_grid = cn_bs_call(
        cfg.S, cfg.K, cfg.T, cfg.r, cfg.sigma,
        Sbig=cfg.Sbig, M=cfg.M, N=cfg.N,
    )
    an_price = bs_call_price(cfg.S, cfg.K, cfg.T, cfg.r, cfg.sigma)
    print("Call price comparison")
    print(f"  Finite-difference (Crank-Nicolson): {fd_price:.6f}")
    print(f"  Analytic Black-Scholes:            {an_price:.6f}")
    print(f"  Abs error:              {abs(fd_price - an_price):.2e}")

    _, ax = plt.subplots()
    ax.plot(S_grid, V_grid, label="Finite Differences (Crank-Nicolson)")
    ax.axhline(0, color="k", linewidth=0.5)
    ax.set_title("Call price vs underlying at t = 0 (tau = T)")
    ax.set_xlabel("S")
    ax.set_ylabel("V(S, 0)")
    ax.legend()
    plt.tight_layout()
    plt.show()

def sigma_sens(cfg: Config) -> None:
    sigmas = np.linspace(*cfg.sigma_range, cfg.n_sweep)
    Wplot(sigmas, "σ (volatility)", "Call price vs volatility", cfg, "sigma")

def strike_sens(cfg: Config) -> None:
    strikes = np.linspace(*cfg.strike_range, cfg.n_sweep)
    Wplot(strikes, "K (strike)", "Call price vs strike", cfg, "K")

def maturity_sens(cfg: Config) -> None:
    maturities = np.linspace(*cfg.maturity_range, cfg.n_sweep)
    Wplot(maturities, "T (maturity, years)", "Call price vs maturity", cfg, "T")

if __name__ == "__main__":
    c = Config()
 
    compare_single_case(c)
    sigma_sens(c)
    strike_sens(c)
    maturity_sens(c)
