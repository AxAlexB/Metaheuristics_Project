"""Datenmodell und Loader fuer das Prize-Collecting Skill-VRP mit Zeitfenstern.

Das Problem ist ein Team Orienteering Problem with Time Windows (TOPTW), erweitert
um Skill-Constraints zwischen heterogenen Fahrern (Kurieren) und Kunden:

  * Es gibt einen Depot-Knoten 0 (Apotheke) und C Kunden.
  * Jeder Kunde hat Profit, Servicezeit, Zeitfenster [ready, due] und eine Menge
    benoetigter Skills R_c.
  * Jeder Fahrer hat eine Schicht [start, end] und eine Menge Skills Q_b.
  * Ein Fahrer darf einen Kunden nur bedienen, wenn R_c Teilmenge von Q_b ist.
  * Ziel: Teilmenge der Kunden so auf die Fahrer-Touren verteilen, dass der
    gesammelte Profit maximiert wird (Besuch ist optional).

Distanzen sind gerundete euklidische Distanzen (int(round(...))), symmetrisch und
fuer alle Fahrer identisch -- exakt wie im checker.py, damit erzeugte Loesungen
bit-genau validierbar sind.

Das Instanzformat ist TSPLIB-aehnlich; siehe load_instance().
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

# Der Depot (Apotheke) ist immer Knoten 0.
DEPOT = 0


@dataclass
class Instance:
    """Eine eingelesene Probleminstanz.

    Knoten sind 0..num_customers, wobei 0 der Depot ist. Alle knotenbezogenen
    Listen (coords, time_windows, ...) sind ueber den Knotenindex indiziert,
    Index 0 ist der Depot. Fahrzeuge sind 0-indiziert (0..num_vehicles-1);
    in Datei und Loesungsformat sind sie dagegen 1-indiziert.
    """

    name: str
    num_customers: int                       # C  (ohne Depot)
    num_vehicles: int                        # B
    num_skills: int                          # S

    # Pro Knoten (Index 0 = Depot)
    coords: List[Tuple[float, float]]        # (x, y)
    time_windows: List[Tuple[int, int]]      # (ready=e_c, due=l_c)
    service_times: List[int]                 # s_c
    profits: List[int]                       # p_c
    cust_skills: List[Set[int]]              # R_c

    # Pro Fahrzeug (0-indiziert)
    veh_shift: List[Tuple[int, int]]         # (start_b, end_b)
    veh_skills: List[Set[int]]               # Q_b

    # Vorberechnet
    dist_matrix: List[List[int]]             # gerundete euklidische Distanzen
    # compatible_vehicles[c] = Liste der Fahrzeuge, die Kunde c skill-seitig bedienen duerfen
    compatible_vehicles: List[List[int]] = field(default_factory=list)

    # --------------------------------------------------------------------- #
    # Bequeme Zugriffe
    # --------------------------------------------------------------------- #
    @property
    def num_nodes(self) -> int:
        return self.num_customers + 1

    def customers(self):
        """Iterator ueber die Kundenindizes 1..C."""
        return range(1, self.num_customers + 1)

    def vehicles(self):
        """Iterator ueber die Fahrzeugindizes 0..B-1."""
        return range(self.num_vehicles)

    def dist(self, i: int, j: int) -> int:
        """Gerundete euklidische Reisedauer zwischen Knoten i und j."""
        return self.dist_matrix[i][j]

    def can_serve(self, vehicle: int, customer: int) -> bool:
        """True, wenn Fahrzeug alle von Kunde benoetigten Skills besitzt (R_c Teilmenge Q_b)."""
        return self.cust_skills[customer].issubset(self.veh_skills[vehicle])

    def plot(self, routes=None, show_ids: bool = False, ax=None):
        """Visualisiert die Instanz und optional die Touren einer Loesung.

        Kunden werden als Punkte gezeichnet -- Groesse proportional zum Profit,
        Farbe nach Anzahl benoetigter Skills. Der Depot (Knoten 0) ist ein roter
        Stern.

        routes   : optional eine Loesung ODER ein Mapping {Fahrzeug: [Kunden...]}.
                   Ihr koennt direkt 'sol' oder 'sol.routes' uebergeben; dann werden
                   die Touren 0 -> ... -> 0 je Fahrzeug als Linienzug eingezeichnet.
        show_ids : Kundennummern annotieren (bei grossen Instanzen unuebersichtlich).
        ax       : optional eine bestehende matplotlib-Achse.

        Gibt die Achse zurueck. Benoetigt matplotlib (in Colab vorhanden).
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Zum Plotten wird matplotlib benoetigt "
                              "(in Colab vorhanden, sonst: pip install matplotlib)") from exc

        if ax is None:
            _, ax = plt.subplots(figsize=(7, 7))

        cust = list(self.customers())
        xs = [self.coords[c][0] for c in cust]
        ys = [self.coords[c][1] for c in cust]
        profits = [self.profits[c] for c in cust]
        nskills = [len(self.cust_skills[c]) for c in cust]
        max_p = max(profits) if profits else 1
        sizes = [20 + 80 * (p / max_p) for p in profits]

        sc = ax.scatter(xs, ys, s=sizes, c=nskills, cmap="viridis", alpha=0.85,
                        edgecolors="black", linewidths=0.3, zorder=2)
        cbar = ax.figure.colorbar(sc, ax=ax, shrink=0.8)
        cbar.set_label("benoetigte Skills pro Kunde")

        # Depot
        dx, dy = self.coords[DEPOT]
        ax.scatter([dx], [dy], marker="*", s=400, c="red", edgecolors="black",
                   linewidths=0.6, zorder=4, label="Depot")

        if show_ids:
            for c, x, y in zip(cust, xs, ys):
                ax.annotate(str(c), (x, y), fontsize=6, zorder=3)

        # optionale Touren
        if routes is not None:
            route_map = routes.routes if hasattr(routes, "routes") else routes
            cmap = plt.get_cmap("tab10")
            label_routes = self.num_vehicles <= 12  # bei vielen Fahrzeugen Legende sparen
            for v, seq in route_map.items():
                if not seq:
                    continue
                path = [DEPOT, *seq, DEPOT]
                px = [self.coords[i][0] for i in path]
                py = [self.coords[i][1] for i in path]
                ax.plot(px, py, "-", color=cmap(v % 10), linewidth=1.2, alpha=0.9,
                        zorder=1, label=f"Fahrzeug {v + 1}" if label_routes else None)

        ax.set_title(self.name)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(loc="best", fontsize=8)
        return ax

    def __repr__(self) -> str:
        return (f"Instance({self.name!r}, C={self.num_customers}, "
                f"B={self.num_vehicles}, S={self.num_skills})")


# ------------------------------------------------------------------------- #
# Parser
# ------------------------------------------------------------------------- #
def _parse_sections(path: str) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    """Zerlegt eine TSPLIB-aehnliche Datei in Header (key: value) und SECTIONs.

    Identische Logik wie im checker.py, damit Parsing garantiert konsistent ist.
    """
    header: Dict[str, str] = {}
    sections: Dict[str, List[str]] = {}
    current = None
    with open(path) as f:
        text = f.read()
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if ":" in line and not line.endswith("SECTION"):
            key, val = line.split(":", 1)
            header[key.strip().upper()] = val.strip()
            current = None
        elif line.endswith("SECTION"):
            current = line.upper()
            sections[current] = []
        elif line.upper() == "EOF":
            current = None
        elif current is not None:
            sections[current].append(line)
    return header, sections


def load_instance(path: str) -> Instance:
    """Liest eine Instanzdatei aus dem data/dataset-Ordner ein.

    Dateiformat (Beispiel skillvrp_n50_v2_s3_k0.0_1.txt):

        NAME : skillvrp_n50_v2_s3_k0.0_1
        TYPE : SKILLVRP
        DIMENSION : 51            # = C + 1 (inkl. Depot)
        VEHICLES : 2             # = B
        NUM_SKILLS : 3          # = S
        EDGE_WEIGHT_TYPE : EUC_2D
        NODE_SECTION
        # id  x  y  ready  due  service  profit  k  skill_1 .. skill_k
        0  50 50   0 480  0  0  0                 # Depot: kein Profit/Service/Skill
        1  53 64 159 301 17 15  2 1 2            # Kunde 1 braucht Skills {1,2}
        ...
        VEHICLE_SECTION
        # id(1-basiert)  start  end  k  skill_1 .. skill_k
        1 47 392 3 1 2 3                          # Fahrer 1: Schicht [47,392], Skills {1,2,3}
        2 31 479 2 2 3
        DEPOT_SECTION
        0
        EOF

    Hinweis zu den Zahlen im Dateinamen: n = Anzahl Kunden, v = Anzahl Fahrzeuge,
    s = Anzahl Skills, k = mittlere Skill-Anzahl pro Kunde. Massgeblich ist aber
    immer der Header in der Datei, nicht der Name.
    """
    header, sections = _parse_sections(path)

    name = header.get("NAME", "instance")
    dim = int(header["DIMENSION"])
    num_customers = dim - 1
    num_vehicles = int(header["VEHICLES"])
    num_skills = int(header["NUM_SKILLS"])

    coords: List[Tuple[float, float]] = [(0.0, 0.0)] * dim
    time_windows: List[Tuple[int, int]] = [(0, 0)] * dim
    service_times: List[int] = [0] * dim
    profits: List[int] = [0] * dim
    cust_skills: List[Set[int]] = [set() for _ in range(dim)]

    for line in sections["NODE_SECTION"]:
        p = line.split()
        idx = int(p[0])
        coords[idx] = (float(p[1]), float(p[2]))
        time_windows[idx] = (int(p[3]), int(p[4]))
        service_times[idx] = int(p[5])
        profits[idx] = int(p[6])
        k = int(p[7])
        cust_skills[idx] = set(int(s) for s in p[8:8 + k])

    veh_shift: List[Tuple[int, int]] = [(0, 0)] * num_vehicles
    veh_skills: List[Set[int]] = [set() for _ in range(num_vehicles)]
    for line in sections["VEHICLE_SECTION"]:
        p = line.split()
        vid = int(p[0]) - 1                 # Datei ist 1-basiert -> 0-basiert
        veh_shift[vid] = (int(p[1]), int(p[2]))
        k = int(p[3])
        veh_skills[vid] = set(int(s) for s in p[4:4 + k])

    dist_matrix = _build_distance_matrix(coords)

    # Skill-Kompatibilitaet vorberechnen: pro Kunde die zulaessigen Fahrzeuge.
    compatible_vehicles: List[List[int]] = [[] for _ in range(dim)]
    for c in range(1, dim):
        compatible_vehicles[c] = [
            v for v in range(num_vehicles)
            if cust_skills[c].issubset(veh_skills[v])
        ]

    return Instance(
        name=name,
        num_customers=num_customers,
        num_vehicles=num_vehicles,
        num_skills=num_skills,
        coords=coords,
        time_windows=time_windows,
        service_times=service_times,
        profits=profits,
        cust_skills=cust_skills,
        veh_shift=veh_shift,
        veh_skills=veh_skills,
        dist_matrix=dist_matrix,
        compatible_vehicles=compatible_vehicles,
    )


def _build_distance_matrix(coords: List[Tuple[float, float]]) -> List[List[int]]:
    """Volle Distanzmatrix mit gerundeten euklidischen Distanzen.

    Es wird dieselbe Rundung wie im checker.py verwendet (Pythons round(),
    banker's rounding), damit die Reisedauern exakt uebereinstimmen. Symmetrie
    wird ausgenutzt, um die Matrix nur halb zu berechnen.
    """
    n = len(coords)
    dist: List[List[int]] = [[0] * n for _ in range(n)]
    for i in range(n):
        xi, yi = coords[i]
        row_i = dist[i]
        for j in range(i + 1, n):
            xj, yj = coords[j]
            d = int(round(math.hypot(xi - xj, yi - yj)))
            row_i[j] = d
            dist[j][i] = d
    return dist
