# Akustyczna Optymalizacja Pomieszczeń 2D (FDTD + RL)

## Opis projektu

Celem projektu jest przygotowanie i przetestowanie narzędzia wykorzystującego symulację akustyczną metodą **FDTD** w roli generatora nagrody podczas treningu agenta uczenia ze wzmocnieniem (**Reinforcement Learning**). Agent wchodzi w interakcję z symulatorem pomieszczenia 2D o niekorzystnej geometrii i dobiera rozmieszczenie ustrojów pochłaniających fale akustyczne, aby uzyskać docelową wyrazistość mowy **C50** w punktach odsłuchu przy użyciu jak najmniejszej liczby elementów.

## Struktura projektu

* `assets/rooms_2d/` – generowanie pomieszczeń 2D, rasteryzacja do siatki FDTD (`.npz`) oraz wizualizacja.
* `fdtd/` & `simulation/` – silnik symulacji akustycznej 2D (Taichi) oraz tryb headless.
* `agent/` – środowisko Gymnasium (`FoamEnv`), architektura sieci (`SlotPolicy`), skrypty do zbierania danych, trenowania i ewaluacji.
* pozostałe foldery i skrypty, są powiązane z projektem symulatora FDTD który został wykorzystany do opracowania agenta

## 1. Generowanie i wizualizacja pokoi 2D

1. **Wygenerowanie geometrii pokoi (JSON):**
   ```bash
   python assets/rooms_2d/room_2d_generator.py
   ```
2. **Rasteryzacja pokoi do siatki obliczeniowej (NPZ):**
   ```bash
   python assets/rooms_2d/room_2d_rasterizer.py
   ```
3. **Wizualizacja wygenerowanych pokoi (PNG):**
   ```bash
   python assets/rooms_2d/room_2d_visualizer.py
   ```

## 2. Symulator 2D (CLI)

Uruchomienie pojedynczej symulacji na zrasteryzowanym pliku NPZ:
```bash
python main.py run sciezka/do/pokoju.npz --2d
```
*(Opcjonalne flagi: `--output <katalog>`, `--no-plots`, `--quiet`)*

## 3. Trenowanie Agenta

Skrypty uruchamia się z głównego katalogu projektu:

### Trening bezpośredni (MaskablePPO)
```bash
python -m agent.train_ppo --steps 30000 --run moj_trening --shape any
```
* Model zapisuje się w `output/agent/moj_trening/ppo_foam_final.zip`.
* Wznowienie treningu: dodaj `--resume output/agent/moj_trening/ppo_foam_final.zip`.

### Pre-training przez Imitation Learning + PPO
```bash
# 1. Zebranie danych z algorytmu zachłannego
python -m agent.collect_greedy_data --rooms 90 --shape L-shape

# 2. Trening nadzorowany (imitacja)
python -m agent.train_imitation --epochs 300 --run imitation

# 3. Dotrenowanie przez PPO
python -m agent.train_ppo --resume output/agent/imitation/ppo_imitation.zip --steps 30000 --run ppo_after_imitation
```

### Przykład: Pre-training i kontynuacja etapami (harmonogram LR)
```bash
# np. po imitacji: 5120 kroków rozgrzewki aktora (mniejszy LR) i stały LR krytyka
python -m agent.train_ppo \
  --resume output/agent/imitation/ppo_imitation.zip \
  --steps 20480 \
  --warmup-steps 5120 --warmup-lr 1e-4 \
  --lr 3e-4 --critic-lr 1e-3 \
  --run ppo_etap1
```

## 4. Ewaluacja i Baseline'y

### Porównanie PPO vs Greedy vs Random
```bash
python -m agent.baselines.evaluate --model output/agent/moj_trening/ppo_foam_final.zip --rooms 10 --seed_start 10001 --max_foams 20 --greedy_step 3
```
*(Wyniki zapisują się w `output/evaluation/` w formatach `.json` i `.csv`)*
