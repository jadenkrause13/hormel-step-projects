import numpy as np
from scipy.integrate import solve_ivp

def bvp_ode(t, u):
    """
    Converts y'' = 4y into a first-order system:
    u[0] = y, u[1] = y'
    """
    return [u[1], 4.0 * u[0]]

def boundary_discrepancy(s, rtol=1e-8, atol=1e-10):
    """
    Integrates the IVP from t=0 to t=1 with y(0)=1, y'(0)=s,
    and returns F(s) = y(1; s) - 3.
    """
    sol = solve_ivp(
        bvp_ode,
        t_span=(0.0, 1.0),
        y0=[1.0, s],
        rtol=rtol,
        atol=atol
    )
    return sol.y[0, -1] - 3.0

def custom_bisect(func, a, b, tol=1e-10, max_iter=100):
    """
    Finds a root of func(s) = 0 on [a, b] using the bisection method.
    """
    fa, fb = func(a), func(b)
    if fa * fb >= 0:
        raise ValueError("func(a) and func(b) must have opposite signs.")
    
    for _ in range(max_iter):
        c = 0.5 * (a + b)
        fc = func(c)
        if abs(fc) < tol or 0.5 * (b - a) < tol:
            return c
        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
            
    return 0.5 * (a + b)

def exact_solution(t):
    """
    Analytical solution to y'' = 4y, y(0) = 1, y(1) = 3.
    """
    c1 = (3.0 - np.exp(-2.0)) / (np.exp(2.0) - np.exp(-2.0))
    c2 = 1.0 - c1
    return c1 * np.exp(2.0 * t) + c2 * np.exp(-2.0 * t)

def exact_initial_slope():
    """
    Exact initial slope y'(0) for the analytical solution.
    """
    c1 = (3.0 - np.exp(-2.0)) / (np.exp(2.0) - np.exp(-2.0))
    c2 = 1.0 - c1
    return 2.0 * (c1 - c2)
