"""Einstiegspunkt fuer DEINE Heuristik + Bausteine fuer einen BRKGA.

    >>> HIER kommt deine eigentliche Arbeit hin. <<<

Diese Datei enthaelt:
  * eine (optional randomisierte) Konstruktionsheuristik  -> greedy_construction
  * das Genom-Format eines Biased Random Key GA + Encoder/Decoder
  * solve(): wird von main.py aufgerufen

Den eigentlichen GA (Population, Crossover/Mating, Evolution, Elitismus) baut ihr
selbst -- die Encode/Decode-Funktionen hier sind das problemspezifische Geruest.

------------------------------------------------------------------------------
Genom-Format (Laenge n + B):

    [ k_1, k_2, ..., k_n,  bp_1, ..., bp_B ]
      \-- Schluessel --/   \-- Breakpoints --/

  * k_c in [0,1): Zufallsschluessel von Kunde c. genome[c-1] gehoert zu Kunde c
    (Knoten 0 = Depot hat keinen Schluessel). Die Kunden werden AUFSTEIGEND nach
    Schluessel sortiert -> der kleinste Schluessel ist Kunde "Nr. 1" der
    Besuchsreihenfolge (wird zuerst eingeplant).
  * bp_v (ganzzahlig, nicht fallend, in [0, n]): kumulative Kundenzahl. Fahrzeug v
    bedient die sortierten Kunden order[bp_{v-1} : bp_v] (mit bp_0 = 0); Kunden
    hinter bp_B bleiben unbedient. Beispiel n Kunden, 2 Fahrzeuge: [...,4,5] ->
    Fahrzeug 1 bekommt die ersten 4, Fahrzeug 2 den 5., der Rest bleibt offen.
------------------------------------------------------------------------------

Bausteine aus solution.py: Solution(inst), sol.unvisited(), sol.best_insertion(c),
sol.try_insert(v, pos, c), sol.insert(v, pos, c), sol.remove(c), sol.route_eval(v),
sol.objective(), sol.penalized_objective(weights), sol.is_feasible().
"""

from __future__ import annotations

import random
from typing import List, Optional

from instance import Instance
from solution import Solution


# ------------------------------------------------------------------------- #
# Konstruktion
# ------------------------------------------------------------------------- #
def construct_from_order(inst: Instance, order: List[int]) -> Solution:
    """Baut eine Loesung, indem die Kunden in 'order' nacheinander an ihrer
    guenstigsten machbaren Stelle (ueber alle Fahrzeuge) eingefuegt werden.

    Das ist der gemeinsame Kern: 'order' ist eine Prioritaetsreihenfolge der
    Kunden -- egal ob sie aus Profit-Sortierung, Zufall oder einem Genom stammt.
    """
    sol = Solution(inst)
    for c in order:
        placement = sol.best_insertion(c)
        if placement is not None:
            vehicle, position, _delta = placement
            sol.insert(vehicle, position, c)
    return sol


def greedy_construction(inst: Instance,
                        rng: Optional[random.Random] = None) -> Solution:
    """Greedy-Konstruktion -- mit optionaler Zufallskomponente.

    rng is None : deterministisch, Kunden nach Profit absteigend (Baseline).
    rng gesetzt : profit-verzerrte Zufallsreihenfolge (GRASP-artig) -- hoher
                  Profit kommt tendenziell frueher dran, aber mit Streuung, damit
                  unterschiedliche (gute) Startloesungen entstehen. Ideal, um eine
                  diverse BRKGA-Startpopulation zu erzeugen.
    """
    if rng is None:
        order = sorted(inst.customers(),
                       key=lambda c: (inst.profits[c], -inst.service_times[c]),
                       reverse=True)
    else:
        # Schluessel ~ U(0,1) / (Profit+1): hoher Profit -> kleinerer Schluessel
        # -> tendenziell frueher, aber zufaellig gestreut.
        order = sorted(inst.customers(),
                       key=lambda c: rng.random() / (inst.profits[c] + 1))
    return construct_from_order(inst, order)


# ------------------------------------------------------------------------- #
# BRKGA: Genom <-> Loesung
# ------------------------------------------------------------------------- #
def order_from_keys(inst: Instance, keys: List[float]) -> List[int]:
    """Kundenreihenfolge aus den Schluesseln: aufsteigend (kleinster zuerst)."""
    return sorted(inst.customers(), key=lambda c: keys[c - 1])


def solution_to_genome(inst: Instance, sol: Solution,
                       rng: Optional[random.Random] = None) -> List[float]:
    """Kodiert eine Loesung als BRKGA-Genom [Schluessel(n) , Breakpoints(B)].

    Die Schluessel werden so vergeben, dass das aufsteigende Sortieren genau die
    Besuchsreihenfolge (Fahrzeug 0, dann Fahrzeug 1, ... , dann unbediente Kunden)
    reproduziert: der zuerst besuchte Kunde erhaelt den kleinsten Schluessel.
    Die Breakpoints sind die kumulierten Tourlaengen.

    Es werden n zufaellige, aufsteigend sortierte Schluessel verwendet -- die
    Reihenfolge ist also exakt kodiert, die konkreten Werte aber zufaellig (genau
    das, was man fuer eine BRKGA-Startpopulation will). Decodiert man das Genom
    wieder, kommt dieselbe Loesung heraus (Round-Trip).
    """
    rng = rng or random

    ordered: List[int] = []
    breakpoints: List[int] = []
    cum = 0
    for v in inst.vehicles():
        ordered.extend(sol.routes[v])
        cum += len(sol.routes[v])
        breakpoints.append(cum)
    ordered.extend(sol.unvisited())          # unbediente Kunden ans Ende

    # n aufsteigend sortierte Zufallsschluessel; der k-te geht an ordered[k].
    sorted_keys = sorted(rng.random() for _ in range(inst.num_customers))
    keys = [0.0] * inst.num_customers
    for k, c in enumerate(ordered):
        keys[c - 1] = sorted_keys[k]

    return keys + breakpoints                # Breakpoints als ganze Zahlen ans Ende


def genome_to_solution(inst: Instance, genome: List[float]) -> Solution:
    """Decoder: macht aus einem Genom eine zulaessige Loesung.

    Erwartet Laenge n + B. Pro Fahrzeug werden die zugewiesenen Kunden in
    Schluesselreihenfolge ans Tourende angehaengt; ein Kunde wird uebersprungen
    (bleibt unbedient), wenn er Skills, Zeitfenster oder Schicht verletzen wuerde.
    So ist das Ergebnis immer zulaessig -- auch fuer voellig zufaellige Genome.
    """
    n, B = inst.num_customers, inst.num_vehicles
    keys = genome[:n]
    raw_bp = genome[n:n + B]
    breakpoints = [int(round(x)) for x in raw_bp]

    order = order_from_keys(inst, keys)
    sol = Solution(inst)

    prev = 0
    for v in inst.vehicles():
        # robust gegen unsortierte / zu grosse Werte (z.B. nach Crossover)
        bp = max(prev, min(breakpoints[v], n))
        for c in order[prev:bp]:
            end = len(sol.routes[v])
            if sol.try_insert(v, end, c) is not None:
                sol.insert(v, end, c)
        prev = bp
    return sol


def random_genome(inst: Instance, rng: random.Random) -> List[float]:
    """Ein zufaelliges Genom -- z.B. fuer die BRKGA-Startpopulation."""
    keys = [rng.random() for _ in range(inst.num_customers)]
    breakpoints = sorted(rng.randint(0, inst.num_customers)
                         for _ in range(inst.num_vehicles))
    return keys + breakpoints


# ------------------------------------------------------------------------- #
# Einstiegspunkt fuer main.py
# ------------------------------------------------------------------------- #
def solve(inst: Instance) -> Solution:
    """Wird von main.py aufgerufen und gibt die zu schreibende Loesung zurueck.

    TODO: Hier euren BRKGA implementieren (Population aus random_genome, bewerten
    via genome_to_solution + Solution.objective, Crossover/Elitismus, Evolution).
    Vorerst die deterministische Greedy-Baseline, damit die Pipeline durchlaeuft.
    """
    return greedy_construction(inst)
