import random

courses = ["Math", "Physics", "History", "English"]
teachers = {"Math": "Dr. Smith", "Physics": "Dr. Smith",
            "History": "Prof. Jones", "English": "Dr. Davis"}
slots = ["A", "B", "C"]
rooms = ["101", "102"]

available_slots = {"Dr. Smith": ["A", "C"], "Prof. Jones": ["B"], "Dr. Davis": ["C"]}
preferred_slot = {"Math": "A", "Physics": "C", "History": "B", "English": "C"}
required_room = {"Math": "102", "Physics": "102", "History": "102", "English": "101"}


def fitness(ch):
    score = 100
    for i, c in enumerate(courses):
        slot, room = slots[ch[2 * i]], rooms[ch[2 * i + 1]]
        if slot not in available_slots[teachers[c]]:
            score -= 20
        if slot != preferred_slot[c]:
            score -= 10
        if room != required_room[c]:
            score -= 10
    for i in range(len(courses)):
        for j in range(i + 1, len(courses)):
            si, sj = ch[2 * i], ch[2 * j]
            if si == sj:
                if teachers[courses[i]] == teachers[courses[j]]:
                    score -= 30
                if ch[2 * i + 1] == ch[2 * j + 1]:
                    score -= 30
    return score


def random_chromosome():
    ch = []
    for _ in courses:
        ch += [random.randrange(len(slots)), random.randrange(len(rooms))]
    return ch


def select_parent(pop, k=3):
    return max(random.sample(pop, k), key=fitness)


def genetic_algorithm():
    pop_size, generations = 30, 100
    crossover_rate, mutation_rate = 0.8, 0.1
    n = 2 * len(courses)
    population = [random_chromosome() for _ in range(pop_size)]
    best = max(population, key=fitness)
    for _ in range(generations):
        gen_best = max(population, key=fitness)
        if fitness(gen_best) > fitness(best):
            best = gen_best[:]
        new_pop = [best[:]]
        while len(new_pop) < pop_size:
            p1, p2 = select_parent(population), select_parent(population)
            if random.random() < crossover_rate:
                pt = random.randint(1, n - 1)
                c1, c2 = p1[:pt] + p2[pt:], p2[:pt] + p1[pt:]
            else:
                c1, c2 = p1[:], p2[:]
            for child in (c1, c2):
                for g in range(n):
                    if random.random() < mutation_rate:
                        child[g] = random.randrange(len(slots) if g % 2 == 0 else len(rooms))
                if len(new_pop) < pop_size:
                    new_pop.append(child)
        population = new_pop
    return best, fitness(best)


best, score = genetic_algorithm()
print(f"Final Schedule (Fitness Score: {score}):")
for i, c in enumerate(courses):
    print(f"- {c} taught by {teachers[c]} -> Slot {slots[best[2*i]]} in Room {rooms[best[2*i+1]]}")
