"""Reproduce the LSC example. Requires numpy, scipy, matplotlib.
Run: python lsc_simulation.py
"""
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize
import matplotlib.pyplot as plt

edges = np.arange(2., 182., 2.)
centers = (edges[:-1] + edges[1:]) / 2
split = 20.
truth = np.array([4., 12.])
time = 120.
background = np.full(centers.size, 0.3)  # expected counts per bin
replicates = 500


def response(endpoint, daughter_z, q):
    """Approximate allowed beta distribution convolved with Gaussian response."""
    energy = (np.arange(4000) + 0.5) * endpoint / 4000
    total_energy = energy + 511.
    momentum = np.sqrt(energy * (energy + 1022.))  # pc in keV
    x = 2 * np.pi * daughter_z / 137.036 * total_energy / momentum
    fermi = x / (-np.expm1(-x))
    weights = momentum * total_energy * (endpoint - energy)**2 * fermi
    weights /= weights.sum()
    mean = q * energy
    sigma = 0.8 * np.sqrt(mean)  # keV equivalent
    cumulative = ndtr((edges[:, None] - mean) / sigma)
    return np.diff(cumulative, axis=0) @ weights


def template(q):
    return np.column_stack((response(18.6, 2, q), response(156., 7, q)))


def fit(counts, rate_matrix, expected_background):
    def objective(activity):
        mean = rate_matrix @ activity + expected_background
        cost = np.sum(mean - counts * np.log(mean))
        gradient = rate_matrix.T @ (1 - counts / mean)
        return cost, gradient

    result = minimize(objective, [5., 10.], jac=True,
                      bounds=[(0., None)] * 2, method="L-BFGS-B",
                      options={"ftol": 1e-13, "gtol": 1e-8})
    if not result.success and np.linalg.norm(result.jac) > 1e-4:
        raise RuntimeError(result.message)
    return result.x


def main():
    rng = np.random.default_rng(42)
    aggregate = np.stack((centers < split, centers >= split)).astype(float)
    nominal = template(1.)
    print("Window matrix [3H, 14C]:\n", aggregate @ nominal)
    for q in (1., 0.75):
        actual = template(q)
        mean = time * (actual @ truth) + background
        samples = rng.poisson(mean, size=(replicates, centers.size))
        for name, window in (("windows", aggregate), ("full", np.eye(centers.size))):
            specs = window @ nominal
            bg = window @ background
            estimates = np.stack([fit(window @ y, time * specs, bg) for y in samples])
            err = estimates - truth
            print(f"{q=} {name}: bias {err.mean(0).round(3)}, "
                  f"RMSE {np.sqrt((err**2).mean(0)).round(3)} Bq")
    fig, ax = plt.subplots(figsize=(8, 4))
    contributions = time * nominal * truth
    for series, color, label in zip(
        (contributions[:, 0], contributions[:, 1], contributions.sum(1)+background),
        ("#038079", "#ad512a", "#24344e"), ("³H", "¹⁴C", "Сумма с фоном")
    ):
        ax.plot(centers, series, color=color, label=label, linewidth=2)
    ax.axvline(split, ls="--", color="#64748b")
    ax.set(xlabel="Амплитуда в энергетическом эквиваленте, кэВ",
           ylabel="Ожидаемое число импульсов за 120 с")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig("lsc_spectrum.png", dpi=180)


if __name__ == "__main__":
    main()
