import numpy as np
import math
from scipy.linalg import solve_banded

# Crank-Nicolson finite-difference solver
def cn_bs_call(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    Sbig: float = 4.0,
    M: int = 500,
    N: int = 500,
                ) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Prices a European call via the Crank-Nicolson scheme using BS PDE.
 
    PDE in forward-time tau = T - t:
        V_tau = 0.5 * sigma^2 * S^2 * V_SS + r * S * V_S - r * V
 
    Boundary Conditions:
        V(0, tau) = 0
        V(Smax, tau) = Smax - K * exp(-r * tau)
    """
    S, K, T, r, sigma = float(S), float(K), float(T), float(r), float(sigma)
 
    if T <= 0:
        payoff = max(S - K, 0.0)
        return payoff, np.array([S]), np.array([payoff])
 
    Smax = max(Sbig * K, 2.0 * S)
    dS = Smax / M
    dtau = T / N
 
    S_grid = np.linspace(0.0, Smax, M + 1)
    V = np.maximum(S_grid - K, 0.0)          #initial condition
 
    Si = S_grid[1:M]
    A = 0.5 * sigma ** 2 * Si ** 2
    B = r * Si

    # Second-order central differences
    alpha = A / dS ** 2 - B / (2.0 * dS)
    beta  = -2.0 * A / dS ** 2 - r
    gamma = A / dS ** 2 + B / (2.0 * dS)

    # Crank-Nicolson weights:  (I - 0.5dtau L) V^{n+1} = (I + 0.5dtau L) V^{n}
    # LHS sub/main/super diagonals
    lhs_lo   = -0.5 * dtau * alpha
    lhs_diag =  1.0 - 0.5 * dtau * beta
    lhs_hi   = -0.5 * dtau * gamma

    # RHS sub/main/super diagonals
    rhs_lo   =  0.5 * dtau * alpha
    rhs_diag =  1.0 + 0.5 * dtau * beta
    rhs_hi   =  0.5 * dtau * gamma

    # LHS in banded form
    ab = np.empty((3, M - 1), dtype=float)
    ab[0, 1:] = lhs_hi[:-1]
    ab[1, :]  = lhs_diag
    ab[2, :-1]= lhs_lo[1:]

    # RHS matrix
    i_in  = slice(1, M)
    i_lo  = slice(0, M - 1)
    i_hi  = slice(2, M + 1)

    # Time stepping in tau
    for n in range(N):
        tau_prev = n * dtau
        tau_next = (n + 1) * dtau

        bc_left_prev  = 0.0
        bc_left_next  = 0.0
        bc_right_prev = Smax - K * math.exp(-r * tau_prev)
        bc_right_next = Smax - K * math.exp(-r * tau_next)

        rhs = (rhs_lo * V[i_lo] + rhs_diag * V[i_in] + rhs_hi * V[i_hi])
        rhs[0]  -= lhs_lo[0]  * bc_left_next   - rhs_lo[0]  * bc_left_prev
        rhs[-1] -= lhs_hi[-1] * bc_right_next  - rhs_hi[-1] * bc_right_prev
        
        V[i_in] = solve_banded((1, 1), ab, rhs)
        V[0] = bc_left_next
        V[M] = bc_right_next
 
    price = float(np.interp(S, S_grid, V))
    return price, S_grid, V
