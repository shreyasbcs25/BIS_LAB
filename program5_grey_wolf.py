import numpy as np

# ---------- Turning operation data ----------
D, L, STOCK = 50.0, 200.0, 6.0          # bar diameter, length and total stock to remove (mm)
CM = 0.60                               # machine + operator rate ($/min)
CT = 4.00                               # cost of one cutting edge ($)
TC = 1.5                                # tool-change time (min)
TL = 23.33                              # non-productive time per part: load, set-up, inspect (min)
C_TAYLOR, N, A, B = 152.37, 0.25, 0.20, 0.15    # extended Taylor tool-life constants
KC, P_MAX = 2000.0, 7.5                 # specific cutting force (N/mm2), spindle power limit (kW)

#            v (m/min)   f (mm/rev)   d (mm)
LOWER = np.array([30.0,    0.05,       0.5])
UPPER = np.array([200.0,   0.14,       3.0])      # f <= 0.14 keeps surface roughness within limit


def unit_cost(x):
    """Cost of machining one part ($) - this is the fitness to minimise."""
    v, f, d = x
    t_mach = np.pi * D * L * (STOCK / d) / (1000 * v * f)           # machining time (min)
    tool_life = (C_TAYLOR / (v * f ** A * d ** B)) ** (1 / N)       # Taylor tool life (min)
    cost = CM * (TL + t_mach) + (CM * TC + CT) * t_mach / tool_life
    power = KC * f * d * v / 60000.0                                # cutting power (kW)
    if power > P_MAX:                                               # constraint penalty
        cost += 1e3 * (power - P_MAX)
    return cost


def grey_wolf_optimizer(obj, lb, ub, num_wolves=30, max_iter=200):
    dim = len(lb)
    X = np.random.uniform(lb, ub, (num_wolves, dim))
    alpha_pos, beta_pos, delta_pos = np.zeros(dim), np.zeros(dim), np.zeros(dim)
    alpha_score = beta_score = delta_score = np.inf

    for t in range(max_iter):
        for i in range(num_wolves):
            X[i] = np.clip(X[i], lb, ub)
            fit = obj(X[i])
            if fit < alpha_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = alpha_score, alpha_pos.copy()
                alpha_score, alpha_pos = fit, X[i].copy()
            elif fit < beta_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = fit, X[i].copy()
            elif fit < delta_score:
                delta_score, delta_pos = fit, X[i].copy()

        a = 2 - t * (2 / max_iter)                        # a decreases linearly 2 -> 0
        for i in range(num_wolves):
            for j in range(dim):
                new = []
                for leader in (alpha_pos, beta_pos, delta_pos):
                    A_ = 2 * a * np.random.rand() - a
                    C_ = 2 * np.random.rand()
                    D_ = abs(C_ * leader[j] - X[i, j])
                    new.append(leader[j] - A_ * D_)
                X[i, j] = sum(new) / 3.0
    return alpha_pos, alpha_score


np.random.seed(7)
best, min_cost = grey_wolf_optimizer(unit_cost, LOWER, UPPER)
print("Industrial Optimization - Machining Parameter Selection using GWO")
print(f"Optimal Cutting Speed (v): {best[0]:.2f} m/min")
print(f"Optimal Feed Rate (f): {best[1]:.2f} mm/rev")
print(f"Optimal Depth of Cut (d): {best[2]:.2f} mm")
print(f"Minimum Unit Cost ($): ${min_cost:.2f}")
