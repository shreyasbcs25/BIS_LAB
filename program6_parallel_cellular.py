import numpy as np
from concurrent.futures import ThreadPoolExecutor
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------- Data: Wisconsin breast-cancer dataset (1 = malignant, 0 = benign) ----------
data = load_breast_cancer()
X, y = data.data, 1 - data.target
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)
scaler = StandardScaler().fit(X_tr)
add_bias = lambda A: np.hstack([scaler.transform(A), np.ones((len(A), 1))])
X_tr, X_te = add_bias(X_tr), add_bias(X_te)

# ---------- Parameters ----------
GRID_ROWS, GRID_COLS = 4, 4        # 16 cells, each cell = one candidate classifier
MAX_ITER = 150
ALPHA = 0.5                        # learning rate towards the best neighbour
MUT_RATE, MUT_SCALE = 0.2, 0.1     # mutation probability and Gaussian noise scale
LAMBDA = 1.0                       # L2 regularisation strength
DIM = X_tr.shape[1]                # 30 weights + 1 bias
rng = np.random.default_rng(9464)


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -60, 60)))


def fitness(w):
    """Regularised log-loss of the cell's logistic classifier on the training set."""
    p = sigmoid(X_tr @ w)
    loss = -np.mean(y_tr * np.log(p + 1e-12) + (1 - y_tr) * np.log(1 - p + 1e-12))
    return loss + LAMBDA * np.mean(w[:-1] ** 2)


grid = rng.normal(0, 0.1, (GRID_ROWS, GRID_COLS, DIM))
fit_grid = np.array([[fitness(grid[i, j]) for j in range(GRID_COLS)] for i in range(GRID_ROWS)])
cells = [(i, j) for i in range(GRID_ROWS) for j in range(GRID_COLS)]


def update_cell(args):
    (i, j), r, noise = args
    # Von Neumann neighbourhood with wrap-around (up, down, left, right)
    nbrs = [((i - 1) % GRID_ROWS, j), ((i + 1) % GRID_ROWS, j),
            (i, (j - 1) % GRID_COLS), (i, (j + 1) % GRID_COLS)]
    local_best = min(nbrs, key=lambda c: fit_grid[c])           # neighbour with lowest loss
    cand = grid[i, j] + ALPHA * r * (grid[local_best] - grid[i, j]) + noise
    f = fitness(cand)
    return (i, j, cand, f) if f < fit_grid[i, j] else (i, j, grid[i, j], fit_grid[i, j])


for _ in range(MAX_ITER):
    r = rng.random((GRID_ROWS, GRID_COLS, DIM))
    noise = rng.normal(0, MUT_SCALE, (GRID_ROWS, GRID_COLS, DIM)) * (rng.random((GRID_ROWS, GRID_COLS, 1)) < MUT_RATE)
    tasks = [(c, r[c], noise[c]) for c in cells]
    with ThreadPoolExecutor(max_workers=4) as pool:             # all cells update in parallel
        results = list(pool.map(update_cell, tasks))
    new_grid, new_fit = grid.copy(), fit_grid.copy()            # synchronous update
    for i, j, w, f in results:
        new_grid[i, j], new_fit[i, j] = w, f
    grid, fit_grid = new_grid, new_fit

best_cell = np.unravel_index(np.argmin(fit_grid), fit_grid.shape)
w_best = grid[best_cell]
accuracy = np.mean((sigmoid(X_te @ w_best) > 0.5) == y_te)

idx = 91                                                         # one test patient
risk = sigmoid(X_te[idx] @ w_best)
print("Optimal Parallel Cellular Classifier - Breast Cancer Diagnosis")
print(f"Best cell: {best_cell}")
print(f"Test Accuracy: {accuracy:.4f}")
print(f"Sample Prediction: {'Malignant' if risk > 0.5 else 'Benign'} (Risk: {risk:.4f})")
print(f"Actual: {'Malignant' if y_te[idx] == 1 else 'Benign'}")
