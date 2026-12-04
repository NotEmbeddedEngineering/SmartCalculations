from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import ClassVar, TypeAlias

import torch
from evotorch import Problem, Solution, SolutionBatch
from evotorch.operators import CrossOver, Operator


class ModuleType(Enum):
    EMPTY = 0
    LIVING = 1
    KITCHEN = 2
    SANITARY = 3
    COMMON = 4


class BodyDirection(Enum):
    RIGHT = 0
    DOWN = 1


class DoorSide(Enum):
    """Kod drzwi to dwukrotność indeksu strony w enumie plus numer połowy (0 lub 1)."""

    RIGHT = (0, 1)
    DOWN = (1, 0)
    LEFT = (0, -1)
    TOP = (-1, 0)


@dataclass(frozen=True)
class Door:
    side: DoorSide
    on_body: bool = False


@dataclass(eq=False)
class Cell:
    module_type: ModuleType
    body_direction: BodyDirection | None = None
    door: Door | None = None


@dataclass
class SimulationConfig:
    """Wymiary planszy, wagi dojścia i ustawienia kar."""

    rows: int
    cols: int
    kitchen_weight: float = 1.0
    sanitary_weight: float = 1.0
    common_weight: float = 1.0
    min_empty_ratio: float = 0.25
    inaccessible_living_penalty: float = 1000.0  # Za każde mieszkanie bez dojścia.
    missing_empty_cell_penalty: float = 1.0  # Za każde brakujące wolne pole.


# Genome to lista wpisów odczytanych z tensora EvoTorch.
# Jeden wpis opisuje cały kontener jako [typ, wiersz, kolumna, orientacja, kod drzwi].
# Wiersz i kolumna wskazują lewą lub górną połowę kontenera. Wpis EMPTY jest pomijany.
Genome: TypeAlias = list[list[int]]

# IdGrid to plansza indeksowana przez [wiersz][kolumna].
# -1 oznacza wolne pole. Obie połówki kontenera mają indeks jego wpisu w Genome.
IdGrid: TypeAlias = list[list[int]]
DistanceGrid: TypeAlias = list[list[list[int]]]


class LayoutIndividual:
    grid: list[list[Cell]]
    fitness: float

    def __init__(self, grid: list[list[Cell]], fitness: float = float("inf")) -> None:
        self.grid = grid
        self.fitness = fitness

def decode_to_id_grid(flat_values: torch.Tensor, config: SimulationConfig) -> tuple[Genome, IdGrid]:
    """Czyta tensor EvoTorch po pięć liczb na wpis i zwraca genom oraz planszę ID.

    Puste pola na planszy mają wartość -1. Obie połówki kontenera dostają numer jego
    wiersza w genomie. Błędne dane kontenera, wyjście poza planszę lub
    nałożenie na inny kontener powodują ValueError.
    """
    genome: Genome = flat_values.view(-1, 5).tolist()
    id_grid: IdGrid = [[-1] * config.cols for _ in range(config.rows)]

    for cid, (mod_type, row, col, direction, door_code) in enumerate(genome):
        module_type = ModuleType(mod_type)
        if module_type == ModuleType.EMPTY:
            continue

        if BodyDirection(direction) is BodyDirection.RIGHT:
            body_row, body_col = row, col + 1
        else:
            body_row, body_col = row + 1, col

        # Walidacja, później po zaimplementowaniu można wywalić Raise'y
        if not (0 <= row <= body_row < config.rows and 0 <= col <= body_col < config.cols):
            raise ValueError(f"Kontener {cid} wychodzi poza planszę.")
        if id_grid[row][col] != -1 or id_grid[body_row][body_col] != -1:
            raise ValueError(f"Kontener {cid} nakłada się na inny kontener.")
        if module_type != ModuleType.LIVING and not 0 <= door_code < 2 * len(DoorSide):
            raise ValueError(f"Kontener {cid} ma niepoprawny kod drzwi: {door_code}.")

        id_grid[row][col] = id_grid[body_row][body_col] = cid

    return genome, id_grid


def decode_to_layout(flat_values: torch.Tensor, config: SimulationConfig) -> LayoutIndividual:
    """Zwraca planszę do narysowania. Obie połówki wskazują na ten sam Cell.

    Korzysta z tych samych kontroli co decode_to_id_grid.
    """
    genome, _ = decode_to_id_grid(flat_values, config)
    grid = [[Cell(ModuleType.EMPTY) for _ in range(config.cols)] for _ in range(config.rows)]

    for mod_type_val, r, c, dir_val, door_code in genome:
        if mod_type_val == ModuleType.EMPTY.value:
            continue

        mod_type = ModuleType(mod_type_val)
        direction = BodyDirection(dir_val)
        door = None

        if mod_type in (ModuleType.KITCHEN, ModuleType.SANITARY, ModuleType.COMMON):
            door = Door(side=tuple(DoorSide)[door_code // 2], on_body=bool(door_code % 2))

        cell = Cell(module_type=mod_type, body_direction=direction, door=door)
        grid[r][c] = cell
        if direction == BodyDirection.RIGHT:
            grid[r][c + 1] = cell
        else:
            grid[r + 1][c] = cell

    return LayoutIndividual(grid=grid)


class FitnessEvaluator:
    """Wieloźródłowy BFS i ocena układu na czystych intach."""

    SERVICE_TO_INDEX: ClassVar[dict[int, int]] = {
        ModuleType.KITCHEN.value: 0,
        ModuleType.SANITARY.value: 1,
        ModuleType.COMMON.value: 2,
    }
    DIRECTIONS: ClassVar[tuple[tuple[int, int], ...]] = ((1, 0), (-1, 0), (0, 1), (0, -1))

    config: SimulationConfig

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config

    def _empty_cell_in_front_of_door(
            self, id_grid: IdGrid, row: int, col: int, direction: int, door_code: int) -> tuple[int, int] | None:
        """Zwraca wolne pole przed drzwiami. Poza planszą lub przy zajętym polu zwraca None."""
        if door_code % 2 == 1:  # Drzwi na drugiej połowie kontenera.
            if direction == BodyDirection.RIGHT.value:
                col += 1
            else:
                row += 1

        dr, dc = tuple(DoorSide)[door_code // 2].value
        row += dr
        col += dc

        if not (0 <= row < self.config.rows and 0 <= col < self.config.cols):
            return None
        if id_grid[row][col] == -1:
            return row, col
        return None

    def _build_distance_grid(self, genome: Genome, id_grid: IdGrid) -> DistanceGrid:
        """Liczy dojście do najbliższej kuchni, sanitariatów i przestrzeni wspólnej.

        Dla każdego typu zaczyna od wszystkich wolnych pól przed drzwiami
        i przypisuje im odległość 0. Zajęte pola oraz pola bez dojścia mają -1.
        """
        distances: DistanceGrid = [
            [[-1, -1, -1] for _ in range(self.config.cols)] for _ in range(self.config.rows)
        ]
        queues: list[deque[tuple[int, int]]] = [deque(), deque(), deque()]

        for mod_type, r, c, direction, door_code in genome:
            index = self.SERVICE_TO_INDEX.get(mod_type)
            if index is None:
                continue

            entrance = self._empty_cell_in_front_of_door(id_grid, r, c, direction, door_code)
            if entrance is None:
                continue

            er, ec = entrance
            if distances[er][ec][index] == -1:
                distances[er][ec][index] = 0
                queues[index].append((er, ec))

        for index in range(3):
            self._bfs(id_grid, queues[index], index, distances)

        return distances

    def _bfs(self, id_grid: IdGrid, queue: deque[tuple[int, int]], service_index: int, distances: DistanceGrid) -> None:
        """Rozchodzi się po wolnych polach, po jednej warstwie na raz.

        Kolejka na starcie zawiera pola z odległością 0 dla wybranej usługi.
        Odległość zapisujemy przy dodaniu pola do kolejki, więc wystarczy jedna wizyta.
        """
        level = 0
        while queue:
            for _ in range(len(queue)):
                i, j = queue.popleft()

                for di, dj in self.DIRECTIONS:
                    r, c = i + di, j + dj

                    if not (0 <= r < self.config.rows and 0 <= c < self.config.cols):
                        continue
                    if id_grid[r][c] != -1:
                        continue
                    if distances[r][c][service_index] != -1:
                        continue

                    distances[r][c][service_index] = level + 1
                    queue.append((r, c))
            level += 1

    def _calculate_avg_distance_to_amenities(
            self, genome: Genome, id_grid: IdGrid, distances: DistanceGrid) -> tuple[float | None, int]:
        """Dobiera położenie drzwi każdego mieszkania na podstawie mapy BFS.

        Z genome odczytuje położenie mieszkań, a w id_grid szuka pustych pól
        przy obu połówkach każdego mieszkania. Dla każdego pola
        z dojściem do wszystkich trzech usług liczy średnią ważoną odległości.
        Kuchnia, sanitariaty i przestrzeń wspólna mają osobne dodatnie wagi.
        Przy równych wagach wynik jest taki sam jak przy zwykłej średniej.
        Drzwi wychodzą na pole z najniższą średnią ważoną.
        Zwraca średni dystans i liczbę mieszkań bez dojścia do kompletu usług.
        Średni dystans to None, jeśli któreś mieszkanie nie ma takiego dojścia
        albo na planszy nie ma mieszkań.
        """
        raise NotImplementedError

    def evaluate(self, flat_values: torch.Tensor) -> tuple[int, float, float]:
        """Zwraca liczbę mieszkań, średni dystans i sumę kar.

        Liczy wszystkie mieszkania. Do kar za infrastrukturę dolicza
        inaccessible_living_penalty za każde mieszkanie bez kompletu dojść.
        Gdy średni dystans to None, jako dystans podaje liczbę pól planszy.
        """
        raise NotImplementedError

    def evaluate_batch(self, genomes: torch.Tensor) -> torch.Tensor:
        """Ocenia paczkę układów operacjami PyTorch na urządzeniu tensora.

        Wejście ma kształt (liczba_osobników, max_containers, 5).
        Wynik ma kształt (liczba_osobników, 3). Kolumny to liczba mieszkań,
        średni dystans i suma kar, jak w evaluate.
        """
        raise NotImplementedError

    def _calculate_infrastructure_penalties(self, genome: Genome, id_grid: IdGrid) -> float:
        """Liczy kary za niedobór usług i brak wolnych pól.

        Każde pole o wartości -1 w id_grid liczy się do wolnej powierzchni.
        Wymagane minimum to ceil(rows * cols * min_empty_ratio). Za każde
        brakujące pole dolicza missing_empty_cell_penalty.
        """
        raise NotImplementedError


class ContainerLayoutProblem(Problem):
    """Definicja problemu wielokryterialnego (NSGA-II) dla EvoTorch."""

    config: SimulationConfig
    evaluator: FitnessEvaluator
    max_containers: int

    def __init__(self, config: SimulationConfig, evaluator: FitnessEvaluator) -> None:
        self.config = config
        self.evaluator = evaluator
        self.max_containers = (config.rows * config.cols) // 2

        super().__init__(
            objective_sense=["max", "min", "min"],  # [mieszkania, dystans, kary]
            solution_length=self.max_containers * 5,
            dtype=torch.int64,
            num_actors="max",
        )

    def _fill(self, values: torch.Tensor) -> None:
        """Generuje startową populację losowych, bezkolizyjnych układów kontenerów."""
        raise NotImplementedError

    def _evaluate(self, solution: Solution) -> None:
        """Wywołuje evaluator.evaluate(solution.values) i zapisuje wynik przez solution.set_evals(...)."""
        raise NotImplementedError

    def _evaluate_batch(self, batch: SolutionBatch) -> None:
        """Ocenia paczkę układów. Na tensorach CUDA można liczyć je równolegle na GPU.

        Zmienia kształt batch.values na (len(batch), max_containers, 5),
        przekazuje genomy do evaluator.evaluate_batch i zapisuje wyniki
        przez batch.set_evals.
        """

        genomes = batch.values.reshape(len(batch), self.max_containers, 5)
        scores = self.evaluator.evaluate_batch(genomes)
        batch.set_evals(scores)


class Block2DCrossOver(CrossOver):
    """Natywny operator krzyżowania blokowego 2D wpięty w EvoTorch."""

    config: SimulationConfig

    def __init__(
        self, problem: ContainerLayoutProblem, config: SimulationConfig, tournament_size: int = 3) -> None:
        super().__init__(problem, tournament_size=tournament_size)
        self.config = config

    def _do_cross_over(self, parents1: torch.Tensor, parents2: torch.Tensor) -> SolutionBatch:
        """Ma połączyć rodziców z odpowiadających sobie wierszy obu tensorów.

        Dla każdej pary losuje prostokąt. Każde dziecko bierze kontenery
        spoza prostokąta od jednego rodzica, a te wewnątrz od drugiego.
        Jeśli granica przecina kontener u któregoś rodzica, dzieci dostają
        kopie układów rodziców. Wynik to jeden SolutionBatch ze wszystkimi dziećmi.
        """
        raise NotImplementedError


class ContainerMutation(Operator):
    """Natywny operator mutacji (przesunięcie, obrót, zmiana typu) na tensorze populacji."""

    config: SimulationConfig
    mutation_rate: float

    def __init__(
        self, problem: ContainerLayoutProblem, config: SimulationConfig, mutation_rate: float) -> None:
        super().__init__(problem)
        self.config = config
        self.mutation_rate = mutation_rate

    def _do(self, batch: SolutionBatch) -> None:
        """Modyfikuje batch.access_values() w miejscu dla wylosowanych osobników."""
        raise NotImplementedError


class GeneticSolver:
    """Konfiguruje i uruchamia GeneticAlgorithm (NSGA-II) z EvoTorch."""

    config: SimulationConfig
    evaluator: FitnessEvaluator

    def __init__(self, config: SimulationConfig, evaluator: FitnessEvaluator) -> None:
        self.config = config
        self.evaluator = evaluator

    def run(
        self,
        generations: int,
        population_size: int,
        mutation_rate: float,
        tournament_size: int = 3,
    ) -> list[LayoutIndividual]:
        """Zwraca front Pareto spośród poprawnych układów z końcowej populacji.

        Układ musi mieć przynajmniej jedno mieszkanie, dojście do kompletu usług
        dla każdego mieszkania i wymaganą liczbę wolnych pól. Układy z karami
        mogą brać udział w ewolucji. Pierwszy wynik ma najwięcej mieszkań,
        a przy remisie najkrótszy średni dystans. Brak poprawnych układów daje pustą listę.

        Dodać Logger
        """
        raise NotImplementedError


class LayoutVisualizer:
    """Rysuje moduły, wolne przejścia i pojedyncze ustalone wejście każdej usługi."""

    def render(self, individual: LayoutIndividual, output_file: str | None = None) -> None:
        """Wyświetla plan lub zapisuje go do pliku, gdy podano ścieżkę."""
        raise NotImplementedError
