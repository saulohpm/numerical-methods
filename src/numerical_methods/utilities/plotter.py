from typing import Callable
import matplotlib.pyplot as plt
import numpy as np

def plot_function(f: Callable, x: np.ndarray):
    """
    Plot a single function.

    Parameters
    ----------
    f : callable
        Function to plot. Must accept an array-like x and return an
        array-like y.
    x : array_like
        Array of x-values over which f is evaluated and plotted.

    Returns
    -------
    None
        Displays the plot; does not return a value.
    """

    y = f(x)

    plt.figure(figsize=(14, 6))

    plt.plot(x, y, color = 'blue', label = "f(x)")

    plt.title("Function Plot")
    plt.xlabel("x")
    plt.ylabel("y")

    plt.legend()
    plt.grid(True, alpha=0.75)
    plt.show()


def plot_integral(f: Callable, x: np.ndarray, a: float, b: float):
    """
    Plot a function, shading the area under the curve between a and b.

    Parameters
    ----------
    f : callable
        Function to plot. Must accept an array-like x and return an
        array-like y.
    x : array_like
        Array of x-values over which f is evaluated and plotted.
    a : float
        Lower bound used to shade the area under the curve.
    b : float
        Upper bound used to shade the area under the curve.

    Returns
    -------
    None
        Displays the plot; does not return a value.
    """

    y = f(x)

    plt.figure(figsize=(14, 6))

    plt.plot(x, y, color = 'blue', label = f"∫f(x)dx")
    plt.fill_between(x, y, alpha = 0.3)

    plt.title("Definite Integral")
    plt.xlabel("x")
    plt.ylabel(f"∫f(x)dx")
    plt.xlim(a, b)
    y_max = np.max(y)
    margem = y_max * 0.1 if y_max != 0 else 1.0
    plt.ylim(0, y_max + margem)

    plt.legend()
    plt.grid(True, alpha=0.75)
    plt.show()


def plot_comparison(f: Callable, f2: Callable, x: np.ndarray, a: float = None, b: float = None):
    """
    Plot two functions on the same axes, e.g. a function and its
    Fourier approximation.

    Parameters
    ----------
    f : callable
        First function to plot. Must accept an array-like x and return an
        array-like y.
    f2 : callable
        Second function to overlay on the same plot. Must accept an
        array-like x and return an array-like y.
    x : array_like
        Array of x-values over which both functions are evaluated and plotted.
    a : float, optional
        Lower limit of the x-axis (default None).
    b : float, optional
        Upper limit of the x-axis (default None).

    Returns
    -------
    None
        Displays the plot; does not return a value.

    Raises
    ------
    ValueError
        If only one of `a` and `b` is provided.
    """

    if (a is None) != (b is None):
        raise ValueError("Provide 'a' and 'b' together, or neither.")

    y = f(x)
    y2 = f2(x) if callable(f2) else f2

    plt.figure(figsize=(14, 6))

    plt.title("Interactions using two functions")
    plt.plot(x, y, label = "f1")
    plt.plot(x, y2, label = "f2")
    plt.xlim(a, b)

    y_lo = min(np.min(y), np.min(y2))
    y_hi = max(np.max(y), np.max(y2))
    margem = (y_hi - y_lo) * 0.1 if y_hi != y_lo else 1.0
    plt.ylim(y_lo - margem, y_hi + margem)

    plt.legend()
    plt.grid(True, alpha=0.75)
    plt.show()