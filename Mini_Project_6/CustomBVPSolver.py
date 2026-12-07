import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_bvp
import sympy as sp


def get_dynamic_ode():
  print("--- DEFINE YOUR ODE: y'' = f(x, y, dy) ---")
  print("Use 'x' for independent variable, 'y' for y(x), and 'dy' for y'(x).")
  print("Examples: -sin(y), -2*dy - 5*y + cos(x), exp(y)")

  expr_str = input("Enter y'' = ")

  # Define symbolic variables and parse the string safely
  x_sym, y_sym, dy_sym = sp.symbols("x y dy")
  expr = sp.sympify(expr_str)

  # Convert symbolic expression into a fast NumPy-compatible function
  f_num = sp.lambdify((x_sym, y_sym, dy_sym), expr, modules="numpy")

  def ode_system(x, y):
    # Ensure output matches array shape even if user enters a constant (e.g., y'' = -9.8)
    d2y = np.broadcast_to(f_num(x, y[0], y[1]), x.shape)
    return np.vstack((y[1], d2y))

  return ode_system, expr_str


def interactive_bvp_solver():
  ode_system, eq_str = get_dynamic_ode()

  print("\n--- DEFINE BOUNDARY CONDITIONS & GUESSES ---")
  x_start = float(input("Start of domain (x_start): "))
  x_end = float(input("End of domain (x_end): "))
  y_left = float(input(f"Boundary value at x={x_start} -> y({x_start}) = "))
  y_right = float(input(f"Boundary value at x={x_end} -> y({x_end}) = "))

  guess_y = float(input("Initial guess for curve height y(x) [e.g., 0.0]: "))
  guess_dy = float(input("Initial guess for curve slope y'(x) [e.g., 0.0]: "))

  def boundary_conditions(ya, yb):
    return np.array([ya[0] - y_left, yb[0] - y_right])

  x_mesh = np.linspace(x_start, x_end, 100)
  y_guess = np.zeros((2, x_mesh.size))
  y_guess[0] = guess_y
  y_guess[1] = guess_dy

  sol = solve_bvp(ode_system, boundary_conditions, x_mesh, y_guess)

  if not sol.success:
    print(f"\n[!] Solver failed to converge: {sol.message}")
    return

  print("\n[+] Solution converged! Plotting results...")
  x_plot = np.linspace(x_start, x_end, 250)
  y_plot = sol.sol(x_plot)[0]

  plt.figure(figsize=(8, 5))
  plt.plot(x_plot, y_plot, label=f"y'' = {eq_str}", linewidth=2)
  plt.scatter(
      [x_start, x_end], [y_left, y_right], color="red", zorder=5, label="BCs"
  )
  plt.title("Interactive BVP Solution (Collocation)")
  plt.xlabel("x")
  plt.ylabel("y(x)")
  plt.grid(True)
  plt.legend()
  plt.show()


if __name__ == "__main__":
  interactive_bvp_solver()
