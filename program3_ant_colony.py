import random
import matplotlib.pyplot as plt

graph = {
    0: {1: 4.0, 2: 5.0},
    1: {3: 6.0, 4: 3.0},
    2: {1: 1.0, 4: 6.0, 5: 9.5},
    3: {6: 2.0},
    4: {3: 2.2, 5: 9.0, 6: 6.0},
    5: {6: 5.0},
    6: {}
}

num_nodes = 7
source = 0
destination = 6
num_ants = 10
max_iterations = 100
alpha = 1
beta = 2
rho = 0.5
Q = 100

pheromone = [[1.0 for _ in range(num_nodes)] for _ in range(num_nodes)]
best_path = None
best_cost = float('inf')

for _ in range(max_iterations):
    all_paths = []
    for _ in range(num_ants):
        current = source
        path = [current]
        visited = {current}
        cost = 0.0
        while current != destination:
            neighbors = [n for n in graph[current] if n not in visited]
            if not neighbors:
                break
            probabilities = []
            for nxt in neighbors:
                tau = pheromone[current][nxt]
                eta = 1.0 / graph[current][nxt]
                probabilities.append((tau ** alpha) * (eta ** beta))
            total = sum(probabilities)
            probabilities = [p / total for p in probabilities]
            next_node = random.choices(neighbors, weights=probabilities, k=1)[0]
            cost += graph[current][next_node]
            path.append(next_node)
            visited.add(next_node)
            current = next_node
        if current == destination:
            all_paths.append((path, cost))
            if cost < best_cost:
                best_cost = cost
                best_path = path.copy()
    for i in range(num_nodes):
        for j in range(num_nodes):
            pheromone[i][j] = (1 - rho) * pheromone[i][j]
    for path, cost in all_paths:
        for k in range(len(path) - 1):
            u, v = path[k], path[k + 1]
            pheromone[u][v] += Q / cost

print("Output Application: ACO Packet Routing Optimization")
print("Optimal Routing Path Found:")
print(" -> ".join(map(str, best_path)))
print(f"Total Link Cost (Delay + Congestion): {best_cost:.2f}")

pos = {0: (0, 2), 1: (2, 3.5), 2: (2, 0.5), 4: (4, 2), 3: (6, 3.5), 5: (6, 0.5), 6: (8, 2)}
optimal_edges = set(zip(best_path[:-1], best_path[1:]))
plt.figure(figsize=(10, 6))
for u in graph:
    for v, w in graph[u].items():
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        is_opt = (u, v) in optimal_edges
        color = "crimson" if is_opt else "gray"
        lw = 2.5 if is_opt else 1.2
        plt.annotate("", xy=(x2, y2), xytext=(x1, y1),
                     arrowprops=dict(arrowstyle="->", color=color, lw=lw, shrinkA=16, shrinkB=16))
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        if (u, v) == (4, 6):
            my += 0.18
        plt.text(mx, my, str(w), color=color, fontsize=10, fontweight="bold", ha="center", va="center")
for node, (x, y) in pos.items():
    node_color = "limegreen" if node == source else ("dodgerblue" if node == destination else "gold")
    plt.scatter(x, y, s=600, color=node_color, edgecolors="black", zorder=5)
    plt.text(x, y, str(node), fontsize=12, fontweight="bold", ha="center", va="center", zorder=6)
plt.title("ACO Packet Routing Optimization Graph")
plt.axis("off")
plt.tight_layout()
plt.show()
