import math
import numpy as np

# ---------- Job-shop data: (machine, duration) of each operation, in job order ----------
JOBS = {
    0: [(2, 1), (1, 4), (0, 2)],     # Job 0 : M2 -> M1 -> M0
    1: [(2, 4), (1, 2)],             # Job 1 : M2 -> M1
    2: [(1, 4), (2, 1), (0, 2)],     # Job 2 : M1 -> M2 -> M0
}
NUM_MACHINES = 3
BASE = [j for j, ops in JOBS.items() for _ in ops]      # [0,0,0,1,1,2,2,2]
DIM = len(BASE)


def decode(keys):
    """Random-key vector -> operation sequence (job id repeated once per operation)."""
    return [BASE[i] for i in np.argsort(keys, kind="stable")]


def makespan(keys):
    """Fitness: completion time of the last operation for the decoded sequence."""
    next_op = {j: 0 for j in JOBS}
    job_ready = {j: 0 for j in JOBS}
    machine_ready = [0] * NUM_MACHINES
    for j in decode(keys):
        m, d = JOBS[j][next_op[j]]
        next_op[j] += 1
        start = max(job_ready[j], machine_ready[m])
        job_ready[j] = machine_ready[m] = start + d
    return max(job_ready.values())


def levy_step(beta=1.5):
    """Mantegna's algorithm for a Levy-distributed step."""
    sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
             / (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = np.random.normal(0, sigma, DIM)
    v = np.random.normal(0, 1, DIM)
    return u / np.abs(v) ** (1 / beta)


def cuckoo_search(n_nests=15, pa=0.25, max_iter=100, alpha=0.01):
    nests = np.random.rand(n_nests, DIM)
    fit = np.array([makespan(x) for x in nests])
    best = nests[np.argmin(fit)].copy()
    best_fit = fit.min()

    for _ in range(max_iter):
        for i in range(n_nests):
            x_new = np.clip(nests[i] + alpha * levy_step() * (nests[i] - best), 0, 1)
            f_new = makespan(x_new)
            j = np.random.randint(n_nests)
            if f_new < fit[j]:
                nests[j], fit[j] = x_new, f_new
        worst = np.argsort(fit)[-int(pa * n_nests):]
        for i in worst:
            r1, r2 = np.random.randint(n_nests, size=2)
            nests[i] = np.clip(nests[i] + np.random.rand() * (nests[r1] - nests[r2]), 0, 1)
            fit[i] = makespan(nests[i])
        k = np.argmin(fit)
        if fit[k] < best_fit:
            best_fit, best = fit[k], nests[k].copy()
    return decode(best), int(best_fit)


np.random.seed(36)
sequence, best_makespan = cuckoo_search()
print("Industrial Optimization - Job Shop Scheduling using Cuckoo Search")
print(f"Optimal Makespan found: {best_makespan} time units")
print(f"Feasible operation sequence: {sequence}")
