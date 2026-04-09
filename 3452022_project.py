#!/usr/bin/env python3
"""Scientific Computing I project implementation.

This script implements:
- Task 1: root-finding methods and convergence data export
- Task 2: Euler method for cooling model at multiple step sizes
- Task 3: Naive Gaussian elimination with verification
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Tuple

import numpy as np


TOL = 1e-6
MAX_ITER = 100



# Task 1: Root finding methods


def f(x: float) -> float:
    return x**3 - 3 * x**2 + x - 1


def f_prime(x: float) -> float:
    return 3 * x**2 - 6 * x + 1


def g_fixed_point(x: float) -> float:
    # Relaxed fixed-point mapping x_{n+1} = x_n - lambda * f(x_n)
    return x - 0.1 * f(x)

# I'm using this data class to bundle the results of each method together for easier handling and export.

@dataclass
class MethodResult:
    name: str
    root: float
    iterations: int
    fx_values: List[float]


def bisection_method(a: float, b: float, tol: float = TOL, max_iter: int = MAX_ITER) -> MethodResult:
    fa = f(a)
    fb = f(b)
    if fa * fb > 0:
        raise ValueError("Bisection requires a bracket [a, b] with opposite signs.")

    fx_values: List[float] = []
    c = a
    for _ in range(max_iter):
        c = 0.5 * (a + b)
        fc = f(c)
        fx_values.append(fc)

        if abs(fc) < tol or abs(b - a) < tol:
            break

        if fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc

    return MethodResult("Bisection", c, len(fx_values), fx_values)


def secant_method(x0: float, x1: float, tol: float = TOL, max_iter: int = MAX_ITER) -> MethodResult:
    fx_values: List[float] = []

    for _ in range(max_iter):
        f0 = f(x0)
        f1 = f(x1)

        denom = f1 - f0
        if abs(denom) < 1e-14:
            break

        x2 = x1 - f1 * (x1 - x0) / denom
        f2 = f(x2)
        fx_values.append(f2)

        if abs(f2) < tol or abs(x2 - x1) < tol:
            x1 = x2
            break

        x0, x1 = x1, x2

    return MethodResult("Secant", x1, len(fx_values), fx_values)


def newton_method(x0: float, tol: float = TOL, max_iter: int = MAX_ITER) -> MethodResult:
    fx_values: List[float] = []
    x = x0

    for _ in range(max_iter):
        fx = f(x)
        dfx = f_prime(x)

        if abs(dfx) < 1e-14:
            break

        x_new = x - fx / dfx
        fx_new = f(x_new)
        fx_values.append(fx_new)

        if abs(fx_new) < tol or abs(x_new - x) < tol:
            x = x_new
            break

        x = x_new

    return MethodResult("Newton", x, len(fx_values), fx_values)


def fixed_point_iteration(x0: float, tol: float = TOL, max_iter: int = MAX_ITER) -> MethodResult:
    fx_values: List[float] = []
    x = x0

    for _ in range(max_iter):
        x_new = g_fixed_point(x)
        fx_new = f(x_new)
        fx_values.append(fx_new)

        if abs(fx_new) < tol or abs(x_new - x) < tol:
            x = x_new
            break

        x = x_new

    return MethodResult("FixedPoint", x, len(fx_values), fx_values)


def write_task1_data(results: List[MethodResult], path: str = "data.dat") -> None:
    max_len = max(len(r.fx_values) for r in results)

    with open(path, "w", encoding="utf-8") as file:
        file.write("# iteration fx_Bisection fx_Secant fx_Newton fx_FixedPoint\n")

        for i in range(max_len):
            row = [str(i)]
            for result in results:
                if i < len(result.fx_values):
                    row.append(f"{result.fx_values[i]:.12e}")
                else:
                    row.append("NaN")
            file.write(" ".join(row) + "\n")



# Task 2: Euler method

def cooling_rhs(_t: float, theta: float) -> float:
    return -2.2067e-12 * (theta**4 - 81e8)


def euler_method(step_size: float, t_end: float = 480.0, theta0: float = 1200.0) -> Tuple[List[float], List[float]]:
    n_steps = int(round(t_end / step_size))
    t = 0.0
    theta = theta0

    times = [t]
    temperatures = [theta]

    for _ in range(n_steps):
        theta = theta + cooling_rhs(t, theta) * step_size
        t = t + step_size
        times.append(t)
        temperatures.append(theta)

    return times, temperatures


def write_task2_data(path: str = "task2_summary.dat") -> List[Tuple[int, float, float, float]]:
    step_sizes = [480, 240, 120, 60, 30]
    # Derived from the provided table values and errors.
    exact_theta_480 = 647.576

    rows: List[Tuple[int, float, float, float]] = []
    for h in step_sizes:
        _, temps = euler_method(step_size=float(h), t_end=480.0, theta0=1200.0)
        theta_480 = temps[-1]
        abs_error = abs(exact_theta_480 - theta_480)
        rows.append((h, theta_480, exact_theta_480, abs_error))

    with open(path, "w", encoding="utf-8") as file:
        file.write("# step_size theta_480 exact_theta_480 abs_error\n")
        for h, theta_480, exact_theta, abs_error in rows:
            file.write(f"{h} {theta_480:.6f} {exact_theta:.6f} {abs_error:.6f}\n")

    return rows



# Task 3: Naive Gaussian elimination


def naive_gaussian_elimination(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_work = a.astype(float).copy()
    b_work = b.astype(float).copy()
    n = len(b_work)

    # Forward elimination (no pivoting).
    for k in range(n - 1):
        pivot = a_work[k, k]
        if abs(pivot) < 1e-14:
            raise ValueError("Zero pivot encountered in naive Gaussian elimination.")

        for i in range(k + 1, n):
            factor = a_work[i, k] / pivot
            a_work[i, k:] = a_work[i, k:] - factor * a_work[k, k:]
            b_work[i] = b_work[i] - factor * b_work[k]

    # Back substitution.
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        rhs = b_work[i] - np.dot(a_work[i, i + 1 :], x[i + 1 :])
        x[i] = rhs / a_work[i, i]

    return x


def run_task1() -> None:
    bisection = bisection_method(a=2.0, b=3.0)
    secant = secant_method(x0=2.0, x1=3.0)
    newton = newton_method(x0=3.0)
    fixed = fixed_point_iteration(x0=2.5)

    results = [bisection, secant, newton, fixed]
    write_task1_data(results)

    print("Task 1 roots and iteration counts:")
    for result in results:
        print(f"  {result.name:10s} root={result.root:.10f}, iterations={result.iterations}")


def run_task2() -> None:
    rows = write_task2_data()

    print("\nTask 2 Euler results at t=480:")
    print("  step_size  theta_480    exact_theta_480  abs_error")
    for h, theta_480, exact_theta, abs_error in rows:
        print(f"  {h:8d}  {theta_480:10.4f}  {exact_theta:15.4f}  {abs_error:9.4f}")


def run_task3() -> None:
    a = np.array(
        [
            [17.0, 14.0, 23.0],
            [-7.54, -3.54, 2.7],
            [6.0, 1.0, 3.0],
        ],
        dtype=float,
    )
    b = np.array([24.5, 2.352, 14.0], dtype=float)

    x_naive = naive_gaussian_elimination(a, b)
    x_numpy = np.linalg.solve(a, b)

    print("\nTask 3 linear system solution:")
    print(f"  Naive Gaussian elimination: {x_naive}")
    print(f"  NumPy linalg.solve:         {x_numpy}")


def main() -> None:
    run_task1()
    run_task2()
    run_task3()


if __name__ == "__main__":
    main()
