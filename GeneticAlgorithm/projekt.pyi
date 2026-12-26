"""Kontenery, grupa 6. Deklaracje modelu, oceny i integracji z EvoTorch."""

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import ClassVar, TypeAlias

import torch
from evotorch import Problem, Solution, SolutionBatch
from evotorch.operators import CrossOver, Operator

class ModuleType(Enum):
    EMPTY = 0  # Wolne pole: przejście lub plac.
    LIVING = 1  # Moduł mieszkalny.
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
    on_body: bool = False  # False: drzwi na głowie. True: na drugiej połowie.

@dataclass(eq=False)
class Cell:
    """Kontener zajmuje dwa pola wskazujące na ten sam obiekt Cell."""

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

class LayoutIndividual:
    """Zdekodowana plansza do wizualizacji. Głowa to lewa lub górna połowa kontenera."""

    grid: list[list[Cell]]
    living_count: int
    avg_distance: float
    penalty: float

    def __init__(
        self,
        grid: list[list[Cell]],
        living_count: int = 0,
        avg_distance: float = ...,
        penalty: float = 0.0,
    ) -> None: ...

# Genome to lista wpisów odczytanych z tensora EvoTorch.
# Jeden wpis opisuje cały kontener jako [typ, wiersz, kolumna, orientacja, kod drzwi].
# Wiersz i kolumna wskazują lewą lub górną połowę kontenera. Wpis EMPTY jest pomijany.
Genome: TypeAlias = list[list[int]]

# IdGrid to plansza indeksowana przez [wiersz][kolumna].
# -1 oznacza wolne pole. Obie połówki kontenera mają indeks jego wpisu w Genome.
IdGrid: TypeAlias = list[list[int]]
# Na każdej pozycji: [kuchnia, sanitariaty, przestrzeń wspólna].
DistanceGrid: TypeAlias = list[list[list[int]]]


def decode_to_id_grid(flat_values: torch.Tensor, config: SimulationConfig) -> tuple[Genome, IdGrid]:
    """Czyta tensor EvoTorch po pięć liczb na wpis i zwraca genom oraz planszę ID.

    Puste pola na planszy mają wartość -1. Obie połówki kontenera dostają numer jego
    wiersza w genomie. Błędne dane kontenera, wyjście poza planszę lub
    nałożenie na inny kontener powodują ValueError.
    """

def decode_to_layout(flat_values: torch.Tensor, config: SimulationConfig) -> LayoutIndividual:
    """Zwraca planszę do narysowania. Obie połówki wskazują na ten sam Cell.

    Korzysta z tych samych kontroli co decode_to_id_grid.
    """

class FitnessEvaluator:
    """Ocenia układ za pomocą genomu i mapy zajętości."""

    SERVICE_TO_INDEX: ClassVar[dict[int, int]]
    DIRECTIONS: ClassVar[tuple[tuple[int, int], ...]]

    config: SimulationConfig

    def __init__(self, config: SimulationConfig) -> None: ...
    def _empty_cell_in_front_of_door(
        self, id_grid: IdGrid, row: int, col: int, direction: int, door_code: int
    ) -> tuple[int, int] | None:
        """Zwraca wolne pole przed drzwiami. Poza planszą lub przy zajętym polu zwraca None."""

    def _build_distance_grid(self, genome: Genome, id_grid: IdGrid) -> DistanceGrid:
        """Liczy dojście do najbliższej kuchni, sanitariatów i przestrzeni wspólnej.

        Dla każdego typu zaczyna od wszystkich wolnych pól przed drzwiami
        i przypisuje im odległość 0. Zajęte pola oraz pola bez dojścia mają -1.
        """

    def _bfs(self, id_grid: IdGrid, queue: deque[tuple[int, int]], service_index: int, distances: DistanceGrid) -> None:
        """Rozchodzi się po wolnych polach, po jednej warstwie na raz.

        Kolejka na starcie zawiera pola z odległością 0 dla wybranej usługi.
        Odległość zapisujemy przy dodaniu pola do kolejki, więc wystarczy jedna wizyta.
        """

    def _calculate_avg_distance_to_amenities(
        self, genome: Genome, id_grid: IdGrid, distances: DistanceGrid
    ) -> tuple[float | None, int]:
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

    def evaluate(self, flat_values: torch.Tensor) -> tuple[int, float, float]:
        """Zwraca liczbę dostępnych mieszkań, średni dystans i sumę kar.

        W pierwszym celu liczy tylko mieszkania z kompletem dojść do wszystkich
        trzech usług, żeby odcięte mieszkania nie nabijały wyniku na froncie Pareto.
        Do kar za infrastrukturę dolicza inaccessible_living_penalty za każde
        mieszkanie bez kompletu dojść. Gdy średni dystans to None, jako dystans
        podaje liczbę pól planszy.
        """

    def _calculate_infrastructure_penalties(self, genome: Genome, id_grid: IdGrid) -> float:
        """Liczy kary za niedobór usług i brak wolnych pól.

        Każde pole o wartości -1 w id_grid liczy się do wolnej powierzchni.
        Wymagane minimum to ceil(rows * cols * min_empty_ratio). Za każde
        brakujące pole dolicza missing_empty_cell_penalty.
        """

class ContainerLayoutProblem(Problem):
    """Definiuje całkowitoliczbowy genom i trzy cele dla EvoTorch."""

    config: SimulationConfig
    evaluator: FitnessEvaluator
    max_containers: int

    def __init__(
        self,
        config: SimulationConfig,
        evaluator: FitnessEvaluator,
        num_actors: int | str = 0,
    ) -> None: ...
    def _fill(self, values: torch.Tensor) -> None:
        """Wypełnia tensor populacji bezkolizyjnymi układami."""

    def _evaluate(self, solution: Solution) -> None:
        """Przekazuje wynik oceny do Solution.set_evals."""

class Block2DCrossOver(CrossOver):
    """Operator krzyżowania blokowego 2D."""

    config: SimulationConfig

    def __init__(
        self, problem: ContainerLayoutProblem, config: SimulationConfig, tournament_size: int = 3
    ) -> None: ...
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

class ContainerMutation(Operator):
    """Operator mutacji na tensorze populacji."""

    config: SimulationConfig
    mutation_rate: float

    def __init__(
        self, problem: ContainerLayoutProblem, config: SimulationConfig, mutation_rate: float
    ) -> None: ...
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

class GeneticSolver:
    """Uruchamia wielokryterialny GeneticAlgorithm z EvoTorch."""

    config: SimulationConfig
    evaluator: FitnessEvaluator

    def __init__(self, config: SimulationConfig, evaluator: FitnessEvaluator) -> None: ...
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
        """

class LayoutVisualizer:
    """Rysuje moduły, wolne przejścia i pojedyncze ustalone wejście każdej usługi."""

    def render(self, individual: LayoutIndividual, output_file: str | None = None) -> None:
        """Wyświetla plan lub zapisuje go do pliku, gdy podano ścieżkę."""
