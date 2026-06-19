"""Loesungsrepraesentation, Feasibility-Pruefung und Insertion-Bausteine.

Eine Loesung ist eine Zuordnung von Kunden zu Fahrer-Touren. Pro Fahrzeug wird
nur die *innere* Besuchsreihenfolge der Kunden gespeichert (ohne die Depot-Enden);
der Depot 0 am Anfang und Ende wird erst beim Schreiben/Auswerten ergaenzt.

Die Funktion evaluate_route() bildet die Zeit- und Machbarkeitslogik aus
checker.py exakt nach -- sie ist das Herzstueck, mit dem die Heuristik jede Tour
bewertet. Wer die Heuristik schreibt, braucht im Wesentlichen nur:

    sol = Solution(inst)
    delta = sol.try_insert(vehicle, position, customer)   # Machbarkeit + Mehrkosten
    if delta is not None:
        sol.insert(vehicle, position, customer)
    ...
    sol.write("solutions/meine_loesung.txt")               # vom checker.py pruefbar
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from instance import DEPOT, Instance


# ------------------------------------------------------------------------- #
# Bewertung einer einzelnen Tour
# ------------------------------------------------------------------------- #
@dataclass
class RouteEval:
    """Ergebnis der Auswertung einer Tour (ohne Depot-Enden uebergeben).

    feasible      : erfuellt die Tour Skills, Zeitfenster und Schicht?
    travel        : reine Reisedauer inkl. der beiden Depot-Strecken
    profit        : gesammelter Profit der Tour
    arrival       : Ankunftszeit an jedem Kunden (len == Anzahl Kunden der Tour)
    return_time   : Zeitpunkt der Rueckkehr zum Depot
    reason        : Klartext-Begruendung bei Infeasibility (sonst "ok")
    """

    feasible: bool
    travel: int
    profit: int
    arrival: List[int]
    return_time: int
    reason: str = "ok"


def evaluate_route(inst: Instance, vehicle: int, route: List[int]) -> RouteEval:
    """Wertet eine Tour (Liste von Kundenindizes, ohne Depot) fuer ein Fahrzeug aus.

    Zeitmodell (exakt wie im checker.py):
      * Der Fahrer verlaesst den Depot zum Schichtbeginn start_b.
      * Ankunft bei Kunde c = aktuelle Zeit + Reisedauer.
      * Ankunft darf das due l_c NICHT ueberschreiten (sonst infeasible).
      * Bei zu frueher Ankunft (< ready e_c) wird bis e_c gewartet.
      * Abfahrt von c = max(Ankunft, e_c) + Servicezeit s_c.
      * Nach dem letzten Kunden zurueck zum Depot; Rueckkehr <= end_b.

    Hinweis: Es wird nur am Kunden gewartet, nie am Depot. Spaeter loszufahren als
    start_b bringt nie etwas (man koennte stattdessen am Kunden warten), daher ist
    Abfahrt zum Schichtbeginn ohne Beschraenkung der Allgemeinheit optimal.
    """
    start, end = inst.veh_shift[vehicle]
    skills = inst.veh_skills[vehicle]

    travel = 0
    time = start
    profit = 0
    prev = DEPOT
    arrival: List[int] = []

    for c in route:
        if not inst.cust_skills[c].issubset(skills):
            return RouteEval(False, travel, profit, arrival, time,
                             f"Fahrzeug {vehicle + 1} fehlen Skills fuer Kunde {c}")
        d = inst.dist(prev, c)
        travel += d
        arr = time + d
        ready, due = inst.time_windows[c]
        if arr > due:
            return RouteEval(False, travel, profit, arrival, arr,
                             f"Ankunft bei Kunde {c} um {arr} > due {due}")
        arrival.append(arr)
        time = max(arr, ready) + inst.service_times[c]
        profit += inst.profits[c]
        prev = c

    d = inst.dist(prev, DEPOT)
    travel += d
    time += d
    if time > end:
        return RouteEval(False, travel, profit, arrival, time,
                         f"Rueckkehr zum Depot um {time} > Schichtende {end}")
    return RouteEval(True, travel, profit, arrival, time, "ok")


# ------------------------------------------------------------------------- #
# Loesung
# ------------------------------------------------------------------------- #
class Solution:
    """Eine (Teil-)Loesung: pro Fahrzeug die innere Kundenreihenfolge."""

    def __init__(self, inst: Instance):
        self.inst = inst
        # routes[v] = Liste der Kundenindizes (ohne Depot-Enden), in Besuchsreihenfolge
        self.routes: Dict[int, List[int]] = {v: [] for v in inst.vehicles()}
        # Schneller Lookup, welches Fahrzeug einen Kunden bedient (None = unbesucht)
        self._assigned: Dict[int, int] = {}

    # ----- Status ------------------------------------------------------- #
    def is_visited(self, customer: int) -> bool:
        return customer in self._assigned

    def vehicle_of(self, customer: int) -> Optional[int]:
        return self._assigned.get(customer)

    @property
    def visited(self) -> Set[int]:
        return set(self._assigned.keys())

    def unvisited(self) -> List[int]:
        """Noch nicht besuchte Kunden (in Indexreihenfolge)."""
        return [c for c in self.inst.customers() if c not in self._assigned]

    def objective(self) -> int:
        """Zielfunktion: Summe der Profite aller besuchten Kunden."""
        return sum(self.inst.profits[c] for c in self._assigned)

    # ----- Tourbewertung ------------------------------------------------ #
    def route_eval(self, vehicle: int) -> RouteEval:
        return evaluate_route(self.inst, vehicle, self.routes[vehicle])

    def is_feasible(self) -> Tuple[bool, List[str]]:
        """Prueft die gesamte Loesung (jede Tour einzeln + Doppelbesuche)."""
        errors: List[str] = []
        seen: Set[int] = set()
        for v in self.inst.vehicles():
            for c in self.routes[v]:
                if c in seen:
                    errors.append(f"Kunde {c} mehrfach besucht")
                seen.add(c)
            ev = self.route_eval(v)
            if not ev.feasible:
                errors.append(f"Fahrzeug {v + 1} infeasible: {ev.reason}")
        return (len(errors) == 0), errors

    # ----- Insertion-Bausteine ------------------------------------------ #
    def try_insert(self, vehicle: int, position: int,
                   customer: int) -> Optional[int]:
        """Prueft das Einfuegen von customer an position in die Tour von vehicle.

        position ist der Einfuegeindex in der inneren Kundenliste (0..len).
        Rueckgabe: Mehrkosten an Reisedauer (>= 0), falls machbar, sonst None.
        Beruecksichtigt Skills, Zeitfenster und Schichtende.

        Hinweis zur Effizienz: Diese Variante bewertet die Kandidatentour komplett
        neu (O(Tourlaenge)). Fuer grosse Instanzen lohnt sich ein inkrementeller
        Check (Vorwaerts-Ankunftszeiten + Rueckwaerts-Slack/"max shift"); die
        Korrektheitsreferenz dafuer ist evaluate_route().
        """
        if customer in self._assigned:
            return None
        if not self.inst.can_serve(vehicle, customer):
            return None
        route = self.routes[vehicle]
        base = evaluate_route(self.inst, vehicle, route).travel
        candidate = route[:position] + [customer] + route[position:]
        ev = evaluate_route(self.inst, vehicle, candidate)
        if not ev.feasible:
            return None
        return ev.travel - base

    def best_insertion(self, customer: int) -> Optional[Tuple[int, int, int]]:
        """Guenstigste machbare Einfuegestelle fuer customer ueber alle Fahrzeuge.

        Rueckgabe (vehicle, position, delta_travel) oder None, falls nirgends
        machbar. Nutzt die vorberechnete Skill-Kompatibilitaet der Instanz.
        """
        best: Optional[Tuple[int, int, int]] = None
        for v in self.inst.compatible_vehicles[customer]:
            route = self.routes[v]
            for pos in range(len(route) + 1):
                delta = self.try_insert(v, pos, customer)
                if delta is not None and (best is None or delta < best[2]):
                    best = (v, pos, delta)
        return best

    def insert(self, vehicle: int, position: int, customer: int) -> None:
        """Fuegt customer fest in die Tour ein (ohne erneute Machbarkeitspruefung)."""
        assert customer not in self._assigned, f"Kunde {customer} ist bereits zugeordnet"
        self.routes[vehicle].insert(position, customer)
        self._assigned[customer] = vehicle

    def remove(self, customer: int) -> None:
        """Entfernt customer aus seiner Tour (No-op, falls unbesucht)."""
        v = self._assigned.pop(customer, None)
        if v is not None:
            self.routes[v].remove(customer)

    # ----- Ein-/Ausgabe ------------------------------------------------- #
    def write(self, path: str, result: str = "Feasible") -> None:
        """Schreibt die Loesung im vom checker.py erwarteten Format.

            ###RESULT: Feasible
            ###OBJECTIVE: <profit>
            ###VEHICLE1: 0 <kunden...> 0
            ###VEHICLE2: 0 <kunden...> 0

        Leere Touren werden weggelassen. Fahrzeug-IDs sind 1-basiert (wie in der
        Instanzdatei). Mit result="Timeout" kann eine Nicht-Loesung markiert werden.
        """
        lines = [f"###RESULT: {result}", f"###OBJECTIVE: {self.objective()}"]
        for v in self.inst.vehicles():
            route = self.routes[v]
            if not route:
                continue
            nodes = [DEPOT, *route, DEPOT]
            body = " ".join(str(x) for x in nodes)
            lines.append(f"###VEHICLE{v + 1}: {body}")
        Path(path).write_text("\n".join(lines) + "\n")

    def __repr__(self) -> str:
        return (f"Solution(objective={self.objective()}, "
                f"visited={len(self._assigned)}/{self.inst.num_customers})")
