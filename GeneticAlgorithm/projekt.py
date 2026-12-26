from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import ClassVar, TypeAlias

import matplotlib.pyplot as plt
import torch
from evotorch import Problem, Solution, SolutionBatch
from evotorch.operators import CrossOver, Operator
from matplotlib.patches import Patch, Rectangle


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
    living_count: int
    avg_distance: float
    penalty: float

    def __init__(
        self,
        grid: list[list[Cell]],
        living_count: int = 0,
        avg_distance: float = float("inf"),
        penalty: float = 0.0,
    ) -> None:
        self.grid = grid
        self.living_count = living_count
        self.avg_distance = avg_distance
        self.penalty = penalty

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
        """Zwraca liczbę dostępnych mieszkań, średni dystans i sumę kar.

        W pierwszym celu liczy tylko mieszkania z kompletem dojść do wszystkich
        trzech usług, żeby odcięte mieszkania nie nabijały wyniku na froncie Pareto.
        Do kar za infrastrukturę dolicza inaccessible_living_penalty za każde
        mieszkanie bez kompletu dojść. Gdy średni dystans to None, jako dystans
        podaje liczbę pól planszy.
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

    def __init__(
        self,
        config: SimulationConfig,
        evaluator: FitnessEvaluator,
        num_actors: int | str = 0,
    ) -> None:
        self.config = config
        self.evaluator = evaluator
        self.max_containers = (config.rows * config.cols) // 2

        super().__init__(
            objective_sense=["max", "min", "min"],  # [mieszkania, dystans, kary]
            solution_length=self.max_containers * 5,
            dtype=torch.int64,
            num_actors=num_actors,
        )

    def _fill(self, values: torch.Tensor) -> None:
        """Generuje startową populację losowych, bezkolizyjnych układów kontenerów."""
        raise NotImplementedError

    def _evaluate(self, solution: Solution) -> None:
        """Wywołuje evaluator.evaluate(solution.values) i zapisuje wynik przez solution.set_evals(...)."""
        solution.set_evals(self.evaluator.evaluate(solution.values))


class Block2DCrossOver(CrossOver):
    """Natywny operator krzyżowania blokowego 2D wpięty w EvoTorch."""

    config: SimulationConfig

    def __init__(
        self, problem: ContainerLayoutProblem, config: SimulationConfig, tournament_size: int = 3) -> None:
        super().__init__(problem, tournament_size=tournament_size)
        self.config = config

    def _do_cross_over(self, parents1: torch.Tensor, parents2: torch.Tensor) -> SolutionBatch:
        """Łączy pary rodziców z odpowiadających sobie wierszy parents1 i parents2.

        Wejście ma kształt (num_pairs, max_containers * 5). Dla każdej pary:
        1. Losuje prostokąt [r1..r2] x [c1..c2] w granicach planszy.
        2. Dla każdego aktywnego kontenera (pomijając EMPTY) sprawdza obie połówki
           (głowę i ciało): obie w prostokącie -> wewnątrz, obie poza -> poza,
           po przeciwnych stronach granicy -> kontener przecięty, pomijany.
        3. Tworzy dwoje dzieci:
           - dziecko 1: poza prostokątem z parents1[i] + wewnątrz z parents2[i],
           - dziecko 2: poza prostokątem z parents2[i] + wewnątrz z parents1[i].
        4. Pakuje kontenery do wierszy długości max_containers * 5 z paddingiem
           zerowym (EMPTY) i zwraca SolutionBatch z 2 * len(parents1) dziećmi
           (np. przez self._make_children_batch(child_values)).

        Każde dziecko jest z definicji bezkolizyjne i musi przejść decode_to_id_grid.
        """
        raise NotImplementedError


class ContainerMutation(Operator):
    """Natywny operator mutacji układów kontenerów na tensorze populacji."""

    config: SimulationConfig
    mutation_rate: float

    def __init__(
        self, problem: ContainerLayoutProblem, config: SimulationConfig, mutation_rate: float) -> None:
        super().__init__(problem)
        self.config = config
        self.mutation_rate = mutation_rate

    def _do(self, batch: SolutionBatch) -> None:
        """Modyfikuje batch.access_values() w miejscu dla wylosowanych osobników.

        Dla każdego osobnika z prawdopodobieństwem mutation_rate odtwarza zajętość
        planszy i wykonuje losowo wybrany poprawny ruch mutacji:
        - przesunięcie kontenera na dwa wolne pola (po zwolnieniu starych pól),
        - obrót kontenera (RIGHT <-> DOWN), jeśli nowe pole ciała jest wolne,
        - zmiana typu modułu (przy zmianie na usługę: ustawienie door_code 0..7),
        - zmiana door_code (0..7) dla modułu usługowego,
        - dodanie nowego kontenera na dwóch wolnych sąsiednich polach (w wolny slot EMPTY),
        - usunięcie kontenera (wyzerowanie wpisu na EMPTY).

        Jeśli wylosowany ruch nie ma poprawnego wariantu (kolizja lub wyjście poza
        planszę), ruch jest pomijany bez psucia układu. Po wywołaniu każdy osobnik
        w batch musi nadal przejść decode_to_id_grid bez ValueError.
        """

        """
        Fajny polimorfizm tu może wjechać!
        """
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
        max_penalty: float = 0.0,
    ) -> list[LayoutIndividual]:
        """Zwraca front Pareto spośród poprawnych układów z końcowej populacji.

        Układ końcowy musi mieć przynajmniej jedno mieszkanie, dojście do kompletu
        usług dla każdego mieszkania (brak odciętych mieszkań) oraz karę
        infrastrukturalną nie większą niż max_penalty (domyślnie 0.0).
        Układy z karami mogą brać udział w ewolucji. Pierwszy wynik ma najwięcej
        mieszkań, a przy remisie najkrótszy średni dystans. Brak poprawnych
        układów daje pustą listę.

        Dodać Logger
        """
        raise NotImplementedError


class LayoutVisualizer:
    """Rysuje moduły, wolne przejścia i wejścia usług."""

    STYLES: ClassVar[dict[ModuleType, tuple[str, str, str]]] = {
        ModuleType.LIVING: ("#CFE2FF", "M", "Mieszkanie"),
        ModuleType.KITCHEN: ("#FFE5B4", "K", "Kuchnia"),
        ModuleType.SANITARY: ("#C7F0DB", "S", "Sanitariaty"),
        ModuleType.COMMON: ("#E2D4F8", "W", "Wspólna"),
    }

    def _draw_door(
        self,
        ax: plt.Axes,
        row: int,
        col: int,
        direction: BodyDirection | None,
        door: Door,
        fill_color: str,
        margin: float,
    ) -> None:
        """Rysuje otwór w ścianie i skrzydło drzwi uchylone o 45° do wnętrza."""
        if door.on_body:
            if direction is BodyDirection.RIGHT:
                col += 1
            else:
                row += 1
        side_row, side_col = door.side.value
        wall_x = col + 0.5 + (0.5 - margin) * side_col
        wall_y = row + 0.5 + (0.5 - margin) * side_row
        along_x, along_y = -side_row, side_col
        hinge_x, hinge_y = wall_x - 0.2 * along_x, wall_y - 0.2 * along_y

        ax.plot((hinge_x, wall_x + 0.2 * along_x), (hinge_y, wall_y + 0.2 * along_y),
                color=fill_color, lw=2.6, solid_capstyle="butt", zorder=3)
        ax.plot((hinge_x, hinge_x + 0.28 * (along_x - side_col)),
                (hinge_y, hinge_y + 0.28 * (along_y - side_row)),
                color="#1E293B", lw=1.8, solid_capstyle="round", zorder=4)

    def render(self, individual: LayoutIndividual, output_file: str | None = None) -> None:
        """Wyświetla plan lub zapisuje go do pliku, gdy podano ścieżkę."""
        grid = individual.grid
        rows, cols = len(grid), len(grid[0])

        margin = 0.05
        fig, ax = plt.subplots(figsize=(cols * 0.75 + 1, rows * 0.75 + 1.5))
        ax.set(facecolor="#F8FAFC", xlim=(0, cols), ylim=(rows, 0), aspect="equal")
        ax.set_xticks(range(cols + 1))
        ax.set_yticks(range(rows + 1))
        ax.set_axisbelow(True)
        ax.grid(color="#E2E8F0", linewidth=0.8)
        ax.tick_params(labelbottom=False, labelleft=False, length=0)

        drawn_cells: set[int] = set()
        for row, row_cells in enumerate(grid):
            for col, cell in enumerate(row_cells):
                if cell.module_type is ModuleType.EMPTY or id(cell) in drawn_cells:
                    continue
                drawn_cells.add(id(cell))
                width = 2 if cell.body_direction is BodyDirection.RIGHT else 1
                height = 2 if cell.body_direction is BodyDirection.DOWN else 1
                fill_color, letter, _ = self.STYLES[cell.module_type]
                ax.add_patch(Rectangle(
                    (col + margin, row + margin), width - 2 * margin, height - 2 * margin,
                    facecolor=fill_color, edgecolor="#334155", linewidth=1.5, zorder=2,
                ))
                ax.text(col + width / 2, row + height / 2, letter,
                        ha="center", va="center", fontweight="bold", color="#1E293B", zorder=3)
                if cell.door is not None:
                    self._draw_door(ax, row, col, cell.body_direction, cell.door, fill_color,
                                    margin)

        ax.set_title(
            f"Mieszkania: {individual.living_count}"
            f"  |  Śr. dystans: {individual.avg_distance:.2f}"
            f"  |  Kara: {individual.penalty:.1f}",
            fontsize=10, pad=10,
        )
        legend = [
            Patch(facecolor=fill_color, edgecolor="#334155", label=f"{letter} – {name}")
            for fill_color, letter, name in self.STYLES.values()
        ]
        ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.04),
                  ncol=4, frameon=False, fontsize=8.5)

        if output_file is not None:
            fig.savefig(output_file, dpi=150, bbox_inches="tight")
        else:
            plt.show()
        plt.close(fig)
