"""Numbers for the appendix worked examples (illustrative, reduced descriptor set).

Implements the Pruned GBDT online-ridge patient layer on a toy menu with four
named descriptors. Before each decision the patient coefficients are refit from
the factual prefix, theta = (F'F + lambda I)^-1 F' r, where r are population
logit residuals of the logged foods. Values are illustrative, not benchmark data.
"""

import numpy as np

DESCRIPTORS = ["fiber", "excess fructose", "sorbitol", "lactose"]
# Standardized, menu-centered descriptor values (illustrative).
FOODS = {
    "Apple": [0.6, 1.2, 1.0, -0.3],
    "Pear": [0.9, 1.4, 1.3, -0.3],
    "Mango": [0.3, 1.1, -0.3, -0.3],
    "Yogurt": [-0.7, -0.6, -0.4, 2.2],
    "White rice": [-0.5, -0.6, -0.4, -0.3],
    "Grilled chicken": [-0.8, -0.6, -0.4, -0.3],
}
F = np.array(list(FOODS.values()))
NAMES = list(FOODS)
# Population logits z_pop for the GI and MH heads at the current decision.
Z_POP = {
    "GI": np.array([-0.35, -0.30, -0.25, -0.40, -0.10, -0.05]),
    "MH": np.array([-0.30, -0.28, -0.20, -0.15, -0.05, -0.10]),
}
LAMBDA = 10.0  # online-ridge penalty selected in 43 of 45 development cohorts
R = 0.06  # pooled residual variance of the population fit (logit scale)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def predict(z_pop, theta):
    # Online ridge is a point estimate; only R enters the probability correction.
    return sigmoid((z_pop + F @ theta) / np.sqrt(1.0 + np.pi * R / 8.0))


def ridge(rows, residuals):
    if not rows:
        return np.zeros(F.shape[1])
    X, r = np.array(rows), np.array(residuals)
    return np.linalg.solve(X.T @ X + LAMBDA * np.eye(F.shape[1]), X.T @ r)


def table(theta, label):
    print(f"\n{label}")
    pg, pm = predict(Z_POP["GI"], theta["GI"]), predict(Z_POP["MH"], theta["MH"])
    burden = 0.5 * (pg + pm)
    for k, n in enumerate(NAMES):
        print(f"{n:16s} corrGI={F[k]@theta['GI']:+.3f} pGI={pg[k]:.3f} "
              f"corrMH={F[k]@theta['MH']:+.3f} pMH={pm[k]:.3f} B={burden[k]:.3f}")
    print("recommend:", NAMES[int(np.argmin(burden))])


def scenario_one_decision():
    print("=== Scenario 1: one decision, step by step ===")
    theta = {q: np.zeros(4) for q in Z_POP}
    table(theta, "t: no history")
    a = NAMES.index("Apple")
    s_next = {"GI": 0.58, "MH": 0.44}
    b = F[a]
    print(f"b'b={b @ b:.3f}  b'b+lambda={b @ b + LAMBDA:.3f}")
    for q in Z_POP:
        y = np.log(s_next[q] / (1 - s_next[q]))
        r = y - Z_POP[q][a]
        theta[q] = ridge([b], [r])
        print(f"{q}: y={y:.3f} zpop={Z_POP[q][a]:.3f} r={r:.3f} theta={np.round(theta[q], 3)}")
    table(theta, "t+1: after refit (same population logits for clarity)")


def scenario_two_patients(steps=12, seed=7):
    print("\n=== Scenario 2: two patients, same menu ===")
    rng = np.random.default_rng(seed)
    logged = rng.integers(0, len(NAMES), size=steps)
    truth = {
        "Patient A (fructose-sensitive)": np.array([0.0, 0.9, 0.3, 0.0]),
        "Patient B (lactose-sensitive)": np.array([0.0, 0.0, 0.0, 1.0]),
    }
    noise = rng.normal(0.0, 0.2, size=steps)
    print("logged foods:", [NAMES[i] for i in logged])
    for label, delta in truth.items():
        rows, res = [], []
        oracle = sigmoid(Z_POP["GI"] + F @ delta)
        print(f"\n{label}: oracle GI best = {NAMES[int(np.argmin(oracle))]}, "
              f"oracle GI = {np.round(oracle, 3)}")
        for t, a in enumerate(logged):
            theta = ridge(rows, res)
            p = predict(Z_POP["GI"], theta)
            if t in (0, 1, 3, 7, 11):
                print(f"  t={t:2d} rec={NAMES[int(np.argmin(p))]:15s} theta={np.round(theta, 2)}")
            y = Z_POP["GI"][a] + F[a] @ delta + noise[t]
            rows.append(F[a]); res.append(y - Z_POP["GI"][a])
        theta = ridge(rows, res)
        p = predict(Z_POP["GI"], theta)
        print(f"  end theta={np.round(theta, 2)} pGI={np.round(p, 3)} rec={NAMES[int(np.argmin(p))]}")


def scenario_tradeoff():
    print("\n=== Scenario 3: GI/MH trade-off ===")
    foods = {"Food X": (0.30, 0.62), "Food Y": (0.45, 0.40), "Food Z": (0.55, 0.35)}
    for n, (g, m) in foods.items():
        print(f"{n}: GI={g:.2f} MH={m:.2f} B={(g + m) / 2:.3f}")


if __name__ == "__main__":
    scenario_one_decision()
    scenario_two_patients()
    scenario_tradeoff()
