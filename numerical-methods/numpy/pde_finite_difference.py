"""

          (Laplace and Poisson equations via Gauss-Seidel; 1D heat equation via
           Bendre-Schmidt and Crank-Nicolson methods).
"""

import numpy as np
import sys


def poisson_gauss_seidel(n=20, source=-2.0, tol=1e-6, max_iter=1000):
    """

    Solve u_xx + u_yy = source on [0,1]x[0,1] with boundary conditions for
    u(x,y) = x(1-x): u = 0 on x=0,1 and u = x(1-x) on y=0,1.
    """

    u = np.zeros((n + 1, n + 1))
    h = 1.0 / n
    x = np.linspace(0, 1, n + 1)  # x varies along columns
    u[0, :] = x * (1 - x)  # bottom boundary y = 0
    u[-1, :] = x * (1 - x)  # top boundary y = 1

    for k in range(1, max_iter + 1):
        u_old = u.copy()
        for i in range(1, n):
            for j in range(1, n):
                u[i, j] = 0.25 * (
                    u[i + 1, j] + u[i - 1, j] + u[i, j + 1] + u[i, j - 1] - h**2 * source
                )
        if np.max(np.abs(u - u_old)) < tol:
            break
    return u, k


def heat_bendre_schmidt(alpha=0.01, L=1.0, dx=0.05, dt=0.1, steps=10):
    """Explicit FTCS (Bendre-Schmidt) for u_t = alpha*u_xx with zero boundary temps."""
    r = alpha * dt / dx**2
    if r > 0.5:
        raise ValueError(f"Explicit scheme unstable: r = {r:.3f} > 0.5")
    x = np.linspace(0, L, int(round(L / dx)) + 1)
    u = np.sin(np.pi * x / L)  # initial condition
    u[0] = u[-1] = 0.0
    for _ in range(steps):
        u_new = u.copy()
        u_new[1:-1] = r * u[:-2] + (1 - 2 * r) * u[1:-1] + r * u[2:]
        u = u_new
    return x, u, r


def heat_crank_nicolson(alpha=0.01, L=1.0, dx=0.05, dt=0.1, steps=10):
    """Implicit Crank-Nicolson for u_t = alpha*u_xx with zero boundary temps."""
    r = alpha * dt / dx**2
    x = np.linspace(0, L, int(round(L / dx)) + 1)
    u = np.sin(np.pi * x / L)
    u[0] = u[-1] = 0.0
    m = len(x) - 2  # interior unknowns
    lower = -r / 2 * np.ones(m - 1)
    diag = (1 + r) * np.ones(m)
    upper = -r / 2 * np.ones(m - 1)
    A = np.diag(diag) + np.diag(lower, -1) + np.diag(upper, 1)

    for _ in range(steps):
        rhs = (1 - r) * u[1:-1] + r / 2 * (u[:-2] + u[2:])
        u[1:-1] = np.linalg.solve(A, rhs)
    return x, u, r


if __name__ == "__main__":
    u_poisson, iterations = poisson_gauss_seidel()
    x_grid = np.linspace(0, 1, u_poisson.shape[1])
    exact_poisson = x_grid * (1 - x_grid)
    print(f"Poisson equation (Gauss-Seidel): converged in {iterations} iterations")
    print(f"  max |u_numerical - x(1-x)| = {np.max(np.abs(u_poisson - exact_poisson[np.newaxis, :])):.3e}")

    alpha, L, dx, dt, steps = 0.01, 1.0, 0.05, 0.1, 10
    t = steps * dt
    exact_heat = np.exp(-alpha * (np.pi / L) ** 2 * t) * np.sin(np.pi * np.linspace(0, L, int(L / dx) + 1) / L)
    x, u_bs, r = heat_bendre_schmidt(alpha, L, dx, dt, steps)
    _, u_cn, _ = heat_crank_nicolson(alpha, L, dx, dt, steps)
    print(f"\n1D heat equation at t = {t:.2f} (r = {r:.3f}):")
    print(f"  Bendre-Schmidt max error : {np.max(np.abs(u_bs - exact_heat)):.3e}")
    print(f"  Crank-Nicolson max error : {np.max(np.abs(u_cn - exact_heat)):.3e}")
    print(f"  Peak temperature: exact = {exact_heat.max():.6f}, BS = {u_bs.max():.6f}, CN = {u_cn.max():.6f}")

    if "--plot" in sys.argv:
        import matplotlib.pyplot as plt
        plt.plot(x, exact_heat, label="Exact")
        plt.plot(x, u_bs, "o", markersize=4, label="Bendre-Schmidt")
        plt.plot(x, u_cn, "s", markersize=4, label="Crank-Nicolson")
        plt.xlabel("x")
        plt.ylabel("temperature u")
        plt.title("1D heat equation")
        plt.legend()
        plt.grid(True)
        plt.show()
