"""Einstiegspunkt fuer DEINE Heuristik.

    >>> HIER kommt deine eigentliche Arbeit hin. <<<

solve(inst) ist die Funktion, die main.py aufruft. Aktuell ruft sie nur die
einfache Beispiel-Konstruktion greedy_construction() auf -- ersetze bzw.
erweitere das durch deine Metaheuristik (z.B. GRASP, ALNS, Tabu Search,
Simulated Annealing, ...).

Die fertigen Bausteine aus solution.py, die du dafuer brauchst:
  * Solution(inst)                          -> leere Loesung
  * sol.unvisited()                         -> noch freie Kunden
  * sol.best_insertion(c)                   -> (vehicle, pos, delta) oder None
  * sol.try_insert(v, pos, c)               -> delta oder None (Machbarkeit)
  * sol.insert(v, pos, c) / sol.remove(c)   -> Tour veraendern
  * sol.route_eval(v)                       -> Zeiten/Profit/Machbarkeit einer Tour
  * sol.objective()                         -> aktueller Gesamtprofit
  * sol.is_feasible()                       -> Gesamtpruefung (fuer Debugging)
"""

from __future__ import annotations

from instance import Instance
from solution import Solution


def greedy_construction(inst: Instance) -> Solution:
    """EINFACHE BEISPIEL-Heuristik -- nur zur Demonstration der Bausteine.

    Strategie: Kunden nach Profit absteigend durchgehen und jeweils an der
    guenstigsten machbaren Stelle (kleinste Reisedauer-Mehrkosten) einfuegen.
    Das ist nur ein Startpunkt/Baseline; deine eigentliche Heuristik sollte
    deutlich mehr koennen (Diversifikation, lokale Suche, Akzeptanzkriterien...).
    """
    sol = Solution(inst)

    # Kunden nach Profit absteigend sortieren (bei Gleichstand: kuerzere Servicezeit zuerst).
    order = sorted(inst.customers(),
                   key=lambda c: (inst.profits[c], -inst.service_times[c]),
                   reverse=True)

    for c in order:
        placement = sol.best_insertion(c)
        if placement is not None:
            vehicle, position, _delta = placement
            sol.insert(vehicle, position, c)

    return sol


def solve(inst: Instance) -> Solution:
    """Wird von main.py aufgerufen und gibt die zu schreibende Loesung zurueck.

    TODO: Hier deine Heuristik implementieren. Vorerst delegiert die Funktion an
    die Greedy-Baseline, damit die Pipeline (laden -> loesen -> schreiben ->
    pruefen) von Anfang an durchlaeuft.
    """
    return greedy_construction(inst)
