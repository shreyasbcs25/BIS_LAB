import random

# ---------- Problem data ----------
elevator_floors = [0, 10]            # elevator 1 waits at floor 0, elevator 2 at floor 10
call_floors = [8, 1, 9, 2, 10]       # floors from which 5 people call a lift
SECONDS_PER_FLOOR = 2.5              # travel time per floor (s)
NUM_ELEVATORS = len(elevator_floors)
NUM_CALLS = len(call_floors)


def decode(position):
    """Continuous particle position -> elevator id (1..NUM_ELEVATORS) for every call."""
    return [min(NUM_ELEVATORS, max(1, int(round(x)))) for x in position]


def total_waiting_time(position):
    """Fitness: total waiting time of all passengers (minimise)."""
    total = 0.0
    for call, lift in zip(call_floors, decode(position)):
        total += abs(elevator_floors[lift - 1] - call) * SECONDS_PER_FLOOR
    return total


def pso_elevator_scheduling():
    num_particles, max_iter = 20, 100
    w, c1, c2 = 0.7, 1.5, 1.5

    pos = [[random.uniform(1, NUM_ELEVATORS) for _ in range(NUM_CALLS)] for _ in range(num_particles)]
    vel = [[random.uniform(-1, 1) for _ in range(NUM_CALLS)] for _ in range(num_particles)]
    pbest = [p[:] for p in pos]
    pbest_fit = [total_waiting_time(p) for p in pos]
    g = pbest_fit.index(min(pbest_fit))
    gbest, gbest_fit = pbest[g][:], pbest_fit[g]

    for _ in range(max_iter):
        for i in range(num_particles):
            for d in range(NUM_CALLS):
                r1, r2 = random.random(), random.random()
                vel[i][d] = (w * vel[i][d]
                             + c1 * r1 * (pbest[i][d] - pos[i][d])
                             + c2 * r2 * (gbest[d] - pos[i][d]))
                pos[i][d] = max(1, min(NUM_ELEVATORS, pos[i][d] + vel[i][d]))
            fit = total_waiting_time(pos[i])
            if fit < pbest_fit[i]:
                pbest_fit[i], pbest[i] = fit, pos[i][:]
                if fit < gbest_fit:
                    gbest_fit, gbest = fit, pos[i][:]
    return decode(gbest), gbest_fit


random.seed(7)
assignment, total_wait = pso_elevator_scheduling()
print("Best Elevator Assignment for each call:")
print(assignment)
print(f"Total System Waiting Time: {total_wait:.1f} Seconds")
print(f"Average Waiting time per person: {total_wait / NUM_CALLS:.1f} Seconds")
