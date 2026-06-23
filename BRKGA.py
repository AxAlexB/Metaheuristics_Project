import heuristic
import numpy as np
import random
from instance import load_instance
from instance import Instance
from solution import Solution
from math import inf


def decode(genome, inst):
    n, B = inst.num_customers, inst.num_vehicles
    keys = genome[:n]
    breakpoints = sorted(max(0, min(int(round(x)), n)) for x in genome[n:n + B])
    splits = [0] + breakpoints + [n]

    order = sorted(range(n), key=lambda i: keys[i])
    customers = [i + 1 for i in order]

    sol = Solution(inst)
    for v in range(B):
        for c in customers[splits[v]:splits[v + 1]]:
            end = len(sol.routes[v])
            #if sol.try_insert(v, end, c) is not None:
            sol.insert(v, end, c)
    return sol

def rand_crossover(parent1, parent2, thres = 0.3):
  child = parent1.copy()
  for i in range(len(child)-1):
    if random.random() < thres:
      child[i] = parent2[i]
  return child

def brkga(inst: Instance, pop_size = 10, ga_generations = 100, percent_elites = 0.3, num_mutants = 0.5) -> Solution:
  population = []
  for i in range(pop_size):
    start = heuristic.solution_to_genome(inst, heuristic.greedy_construction(inst, random.Random()))
    #print(start)
    #start = np.append([random.random() for i in range(inst.num_customers)], np.sort([random.randint(0,inst.num_customers) for i in range(inst.num_vehicles)]))
    population.append(start)

  best_sol = None
  best_fit = [-1000]
  display_fit = [0]

  for x in range(ga_generations):
    cur_gen_fit = []
    #print(f"----------{x}----------")
    for ind in population:
      sol = Solution(inst)
      sol = decode(ind, inst)
      fit = sol.penalized_objective()
      cur_gen_fit.append((fit,ind))
      if fit > best_fit[-1]:
        best_fit.append(fit)
        best_sol = sol
        display_fit.append(fit)
      else:
        display_fit.append(best_fit[-1])
      #print(fit,sol._assigned)
    cur_gen_fit.sort(key=lambda x: x[0],reverse=True)

    #if cur_gen_fit[0][0] > best_fit:
    #  best_fit = cur_gen_fit[0][0]
    #  best_sol = cur_gen_fit[0][1]

    next_gen = []
    num_elite = int(pop_size * percent_elites)
    for i in range(num_elite):
      next_gen.append(cur_gen_fit[i][1])

    while len(next_gen) < pop_size * (1- num_mutants):
      rand = random.randint(0,num_elite)
      parent1 = cur_gen_fit[rand][1]
      parent2 = cur_gen_fit[random.randint(0,pop_size-1)][1]
      child = rand_crossover(parent1,parent2)
      next_gen.append(child)

    while len(next_gen) < pop_size:
      start = heuristic.solution_to_genome(inst, heuristic.greedy_construction(inst, random.Random()))
      next_gen.append(start)

    population = next_gen

  return best_sol, best_fit, display_fit