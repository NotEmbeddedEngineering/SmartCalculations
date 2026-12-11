# Kontenery

Projekt optymalizacji rozmieszczenia modułów kontenerowych za pomocą algorytmu
genetycznego. Kod wykorzystuje EvoTorch i PyTorch.

## Środowisko

Po zainstalowaniu [uv](https://docs.astral.sh/uv/getting-started/installation/)
uruchom z katalogu głównego repozytorium polecenia:

```console
cd GeneticAlgorithm
uv sync --locked
```

Plik `.python-version` wskazuje Pythona 3.11, a `uv.lock` zapisuje wersje
zależności potrzebne do odtworzenia środowiska.

Sprawdzenie kodu Ruffem:

```console
uv run --locked ruff check .
```

## Uruchomienie z Ruffem

```console
uv run --locked poe kontenery
```

Zadanie wypisuje uwagi Ruffa przed uruchomieniem `projekt.py`. Uwagi o kodzie
nie blokują uruchomienia pliku.
