"""Model planszy i obliczanie odległości do usług."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, TypeAlias
from collections import deque

if TYPE_CHECKING:
    from evotorch import Problem


class ModuleType(Enum):
    EMPTY = 0       # Wolne pole: przejście lub plac.
    LIVING = 1      # Moduł mieszkalny.
    KITCHEN = 2
    SANITARY = 3
    COMMON = 4


class BodyDirection(Enum):
    RIGHT = 0
    DOWN = 1


class DoorSide(Enum):
    RIGHT = (0, 1)
    DOWN = (1, 0)
    LEFT = (0, -1)
    TOP = (-1, 0)


@dataclass(frozen=True)
class Door:
    side: DoorSide
    on_body: bool = False  # False: drzwi na głowie; True: na drugiej połowie.


@dataclass(eq=False)
class Cell:
    """Puste pole ma typ EMPTY i kierunek None. Każdy kontener ma kierunek
    RIGHT albo DOWN i zajmuje dwa pola wskazujące na ten sam obiekt Cell.
    Każda usługa ma jedne drzwi na zewnętrznej krawędzi wybranej połowy.
    Mieszkanie i EMPTY mają door=None.
    """

    module_type: ModuleType
    body_direction: BodyDirection | None = None
    door: Door | None = None


Grid: TypeAlias = list[list[Cell]]
# Na każdej pozycji osobna lista [kuchnia, sanitariaty, wspólna].
DistanceGrid: TypeAlias = list[list[list[int]]]


@dataclass
class SimulationConfig:
    """Wymiary działki w komórkach siatki. Jeden kontener zajmuje dwie komórki."""

    rows: int
    cols: int


class LayoutIndividual:
    """Głowa (r, c) zajmuje również (r, c+1) przy RIGHT albo (r+1, c) przy DOWN.

    Obie pozycje zawierają referencję do tego samego obiektu Cell:
    dla RIGHT zachodzi grid[r][c] is grid[r][c+1], a dla DOWN
    grid[r][c] is grid[r+1][c]. Głowa to lewa lub górna pozycja tej pary.
    """

    grid: Grid
    fitness: float

    def __init__(self, grid: Grid) -> None:
        raise NotImplementedError
    def clone(self) -> "LayoutIndividual":
        """Kopiuje każdy kontener raz. Oba pola kopii wskazują na ten sam nowy obiekt."""
        raise NotImplementedError


class FitnessEvaluator:
    """Ocenia liczbę mieszkań, przejścia, odległości i dostępność usług."""

    config: SimulationConfig

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config

    def evaluate(self, individual: LayoutIndividual) -> float:
        """Sumuje koszty poszczególnych mieszkań i zwraca wynik do minimalizacji."""
        raise NotImplementedError

    def _count_modules(self, grid: Grid) -> dict[ModuleType, int]:
        """Zlicza każdy obiekt kontenera raz, według tożsamości; pomija EMPTY."""
        raise NotImplementedError

    def _service_entrance(self, grid: Grid, head: tuple[int, int]) -> tuple[int, int] | None:
        """Zwraca jedno wolne pole przed drzwiami usługi lub None, gdy wejście jest zablokowane."""
        row, col = head
        module = grid[row][col]
        door = module.door
        if door is None or module.body_direction is None:
            return None
        if door.on_body:
            if module.body_direction == BodyDirection.RIGHT:
                col += 1
            else:
                row += 1
        dr, dc = door.side.value
        r, c = row + dr, col + dc
        if not (0 <= r < self.config.rows and 0 <= c < self.config.cols):
            return None
        # Na styku połówek sąsiadem jest ten sam kontener. Tylko EMPTY daje przejście.
        if grid[r][c].module_type != ModuleType.EMPTY:
            return None
        return r, c

    def _is_fully_accessible_bfs(self, grid: Grid) -> bool:
        """Sprawdza, czy jeden spójny obszar EMPTY daje dojście do każdego modułu.
        Obszar musi dosięgać ustalonych wejść wszystkich usług oraz co najmniej
        jednego pustego pola przy dowolnej połowie każdego mieszkania.
        """
        raise NotImplementedError

    SERVICES = (ModuleType.KITCHEN, ModuleType.SANITARY, ModuleType.COMMON)
    DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1))
    def _build_distance_grid(self, grid: Grid) -> DistanceGrid:
        """Buduje mapę dla ocenianego układu. Każdy z trzech wieloźródłowych BFS
        startuje z odległością 0 na pustych polach przed ustalonymi drzwiami
        usług danego typu i rozchodzi się po EMPTY w czterech kierunkach. Zapisuje jeden krok
        więcej u kolejnego sąsiada. -1 oznacza brak dojścia do danej usługi.
        Na polach zajętych wszystkie trzy wartości pozostają równe -1.
        Drzwi prowadzące poza planszę lub na zajęte pole nie są źródłem BFS.
        """

        distances: DistanceGrid = [
            [[-1, -1, -1] for _ in range(self.config.cols)]
            for _ in range(self.config.rows)
        ]
        queues: dict[ModuleType, deque[tuple[int, int]]] = {
            service: deque() for service in self.SERVICES
        }

        seen: set[Cell] = set()
        for i in range(self.config.rows):
            for j in range(self.config.cols):
                module = grid[i][j]
                service = module.module_type
                if service not in queues or module in seen:
                    continue
                # Przy RIGHT i DOWN pierwsza napotkana połowa jest głową.
                seen.add(module)
                index = self.SERVICES.index(service)
                entrance = self._service_entrance(grid, (i, j))
                if entrance is None:
                    continue
                r, c = entrance
                if distances[r][c][index] == -1:
                    distances[r][c][index] = 0
                    queues[service].append((r, c))

        for service, queue in queues.items():
            self._bfs(grid, queue, service, distances)

        return distances

    def _bfs(self, grid: Grid, queue: deque[tuple[int, int]], service: ModuleType, distances: DistanceGrid) -> None:
        index = self.SERVICES.index(service)
        level = 0
        while queue:
            for _ in range(len(queue)):
                i, j = queue.popleft()

                for di, dj in self.DIRECTIONS:
                    r, c = i + di, j + dj

                    if not (0 <= r < self.config.rows and 0 <= c < self.config.cols):
                        continue
                    if grid[r][c].module_type != ModuleType.EMPTY:
                        continue
                    if distances[r][c][index] != -1:
                        continue

                    distances[r][c][index] = level + 1
                    queue.append((r, c))
            level += 1

    def _calculate_avg_distance_to_amenities(self, grid: Grid, distances: DistanceGrid) -> float:
        """Dla każdego mieszkania odczytuje z mapy minimum odległości >= 0
        osobno dla każdej usługi, spośród pól dostępu przy obu połowach modułu.
        Uśrednia trzy liczby na mieszkanie po sprawdzeniu dostępności usług.
        """
        raise NotImplementedError

    def _calculate_infrastructure_penalties(self, grid: Grid) -> float:
        """Zasady naliczania kar pozostają do ustalenia."""
        raise NotImplementedError


class GeneticOperators:
    """Generuje plansze oraz krzyżuje i mutuje całe kontenery 1×2."""

    config: SimulationConfig

    def __init__(self, config: SimulationConfig) -> None:
        raise NotImplementedError
    def generate_random_individual(self) -> LayoutIndividual:
        """Przy tworzeniu każdej usługi wybiera jedno wejście na obwodzie modułu."""
        raise NotImplementedError
    def crossover_2d_block(
        self, parent_a: LayoutIndividual, parent_b: LayoutIndividual
    ) -> tuple[LayoutIndividual, LayoutIndividual]:
        """Wymienia całe moduły wewnątrz prostokąta. Cięcie przecinające moduł
        któregokolwiek rodzica pozostawia obie kopie bez zmian.
        """
        raise NotImplementedError

    def mutate(self, individual: LayoutIndividual, mutation_rate: float) -> None:
        """Z podanym prawdopodobieństwem wykonuje jedną mutację na potomku."""
        raise NotImplementedError

    def _mutate_move_module(self, grid: Grid) -> None:
        """Przenosi obie referencje, jeśli nowy obrys mieści się i nie koliduje z innym modułem."""
        raise NotImplementedError

    def _mutate_change_type(self, grid: Grid) -> None:
        """Zmienia typ na wspólnym obiekcie. Dodanie wpisuje jeden nowy moduł
        w oba pola, a usunięcie zastępuje oba wpisy wolnymi polami EMPTY.
        Przy zmianie na usługę ustawia wejście, przy zmianie na mieszkanie usuwa je.
        """
        raise NotImplementedError

    def _mutate_rotate_module(self, grid: Grid) -> None:
        """Obraca moduł wokół głowy: RIGHT → DOWN w prawo lub DOWN → RIGHT w lewo.
        Nowa druga komórka musi być EMPTY i leżeć na planszy;
        przenosimy na nią referencję do obiektu głowy, a zwolnione pole staje się EMPTY.
        Kierunek drzwi obraca się razem z modułem; drzwi pozostają na tej samej połowie.
        """
        raise NotImplementedError

class GeneticSolver:
    """Łączy ocenę plansz i własne operatory z GeneticAlgorithm biblioteki EvoTorch."""

    evaluator: FitnessEvaluator
    operators: GeneticOperators

    def __init__(self, evaluator: FitnessEvaluator, operators: GeneticOperators) -> None:
        raise NotImplementedError
    def _build_problem(self) -> Problem:
        """Tworzy Problem("min") z kosztem zwracanym bezpośrednio przez evaluate().
        Osobnik EvoTorch (dtype=object) przechowuje
        listę głów (wiersz, kolumna, typ, kierunek, dane drzwi), z której odtwarzamy
        planszę do evaluate(). Dla każdej głowy tworzymy jeden Cell i wpisujemy go w oba pola.
        """
        raise NotImplementedError

    def run(
        self,
        generations: int,
        population_size: int,
        mutation_rate: float,
        tournament_size: int = 3,
        elitist: bool = True,
    ) -> LayoutIndividual:
        """Uruchamia GeneticAlgorithm z własnym krzyżowaniem i mutacją. Operator
        CrossOver EvoTorch wybiera rodziców w turnieju o rozmiarze tournament_size.
        Przy elitist=True kolejne pokolenie tworzą najlepsi z rodziców i dzieci.
        Zwraca najlepszy znaleziony układ.
        """
        raise NotImplementedError


class LayoutVisualizer:
    """Rysuje moduły, wolne przejścia i pojedyncze ustalone wejście każdej usługi."""

    def render(self, individual: LayoutIndividual, output_file: str | None = None) -> None:
        """Wyświetla plan lub zapisuje go do pliku, gdy podano ścieżkę."""
        raise NotImplementedError
