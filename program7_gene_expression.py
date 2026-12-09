import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

# ---------- Data: radius (r), texture (t), concavity (c) scaled to [0, 1]; 1 = malignant ----------
data = load_breast_cancer()
names = list(data.feature_names)
cols = [names.index(n) for n in ("mean radius", "mean texture", "mean concavity")]
X, y = data.data[:, cols], 1 - data.target
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=616)
lo, hi = X_tr.min(0), X_tr.max(0)
X_tr = (X_tr - lo) / (hi - lo)

# ---------- Gene Expression Algorithm parameters ----------
OPERATORS = ["+", "-", "*", "/"]
TERMINALS = ["r", "t", "c", "0.5", "2.0"]
HEAD_LEN = 5
TAIL_LEN = HEAD_LEN + 1                      # t = h(n-1)+1 with n = 2 arguments
GENE_LEN = HEAD_LEN + TAIL_LEN
POP_SIZE, GENERATIONS = 50, 30
CROSSOVER_RATE, MUTATION_RATE = 0.8, 0.1
rng = np.random.default_rng(1014)


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -60, 60)))


def express(gene):
    """Karva (breadth-first) decoding of a linear gene into an expression tree."""
    root = [gene[0], []]
    queue, pos, qi = [root], 1, 0
    while qi < len(queue):
        node = queue[qi]
        qi += 1
        if node[0] in OPERATORS:
            for _ in range(2):
                child = [gene[pos], []]
                pos += 1
                node[1].append(child)
                queue.append(child)
    return root


def evaluate(node, env):
    s = node[0]
    if s in OPERATORS:
        a, b = evaluate(node[1][0], env), evaluate(node[1][1], env)
        if s == "+": return a + b
        if s == "-": return a - b
        if s == "*": return a * b
        return a / np.where(np.abs(b) < 1e-6, 1e-6, b)           # protected division
    return env[s] if s in env else np.full_like(env["r"], float(s))


def to_string(node):
    if node[0] in OPERATORS:
        return f"({to_string(node[1][0])} {node[0]} {to_string(node[1][1])})"
    return node[0]


def fitness(gene):
    """1 / (1 + MSE) between predicted malignancy risk and the true label (1 = exact)."""
    env = {"r": X_tr[:, 0], "t": X_tr[:, 1], "c": X_tr[:, 2]}
    risk = sigmoid(evaluate(express(gene), env))
    return 1 / (1 + np.mean((risk - y_tr) ** 2))


def random_gene():
    return list(rng.choice(OPERATORS + TERMINALS, HEAD_LEN)) + list(rng.choice(TERMINALS, TAIL_LEN))


population = [random_gene() for _ in range(POP_SIZE)]
best_gene, best_fit = None, -1.0
for _ in range(GENERATIONS):
    fits = [fitness(g) for g in population]
    k = int(np.argmax(fits))
    if fits[k] > best_fit:
        best_fit, best_gene = fits[k], population[k][:]
    new_pop = [best_gene[:]]                                      # elitism
    while len(new_pop) < POP_SIZE:
        a, b = rng.choice(POP_SIZE, 2, replace=False)
        p1 = population[a] if fits[a] > fits[b] else population[b]
        a, b = rng.choice(POP_SIZE, 2, replace=False)
        p2 = population[a] if fits[a] > fits[b] else population[b]
        if rng.random() < CROSSOVER_RATE:                         # one-point crossover
            cut = int(rng.integers(1, GENE_LEN))
            c1, c2 = list(p1[:cut]) + list(p2[cut:]), list(p2[:cut]) + list(p1[cut:])
        else:
            c1, c2 = list(p1), list(p2)
        for child in (c1, c2):
            for i in range(GENE_LEN):                             # structure-preserving mutation
                if rng.random() < MUTATION_RATE:
                    child[i] = rng.choice(OPERATORS + TERMINALS) if i < HEAD_LEN else rng.choice(TERMINALS)
            if len(new_pop) < POP_SIZE:
                new_pop.append(child)
    population = new_pop

best_tree = express(best_gene)
tumor = {"r": np.array([0.57]), "t": np.array([0.12]), "c": np.array([0.73])}
risk = float(sigmoid(evaluate(best_tree, tumor))[0])

print("Breast Cancer - Gene Expression Algorithm")
print(f"Discovered Karva Sequence: {[str(g) for g in best_gene]}")
print(f"Expressed Cancer Formula: sigmoid({to_string(best_tree)})")
print(f"Fitness Score (1 = Exact): {best_fit:.6f}")
print("Test Tumor Input: (r = 0.57, t = 0.12, c = 0.73)")
print(f"Predicted Malignancy Risk: {risk:.4f} ({'Malignant' if risk > 0.5 else 'Benign'})")
print("Actual: 1.0000 (Malignant)")
