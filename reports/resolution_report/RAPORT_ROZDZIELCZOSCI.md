# Raport Rozdzielczości Obrazu: Kamera Drona AI-Deck i Wycięte Gesty (Cropped)

Niniejszy raport dokumentuje rzeczywistą rozdzielczość danych wizyjnych w dwustopniowym potoku rozpoznawania gestów dłoni (**YOLO Nano + ResNet-34**) na dronie Crazyflie z modułem **AI-Deck** (na podstawie pełnego zbioru danych **5 130 klatek** / **5 123 wycinków dłoni** z `dane/data/`).

---

## 1. Podsumowanie rozdzielczości w potoku (Pipeline Summary)

| Etap przetwarzania | Rozdzielczość | Liczba pikseli | Uwagi techniczne |
|---|---|---:|---|
| **Klatka z kamery drona (główny zbiór)** | **320 × 240 px** (QVGA) | 76 800 px | 3 568 klatek (69.5%), sesje z 22.10 i 29.10; obraz monochromatyczny zapisany jako RGB |
| **Klatka z kamery drona (starszy format)** | **320 × 320 px** | 102 400 px | 1 562 klatek (30.5%), sesje z 15.10 (starsze zbiory `dataset/` mają 324×244 / 324×324 px) |
| **Wejście detektora YOLO Nano** | **`imgsz = 320`** | — | Detekcja dłoni na całej klatce (`dane/params.yaml`) |
| **Wycięta dłoń (Crop — mediana)** | **31 × 32 px** | **992 px²** | **1.13%** powierzchni klatki; zakres w całym zbiorze: **18–57 × 15–58 px** |
| **Wycięcie w locie (`gesture_detector_viewer.py`)** | `crop + 10%` marginesu | — | Dodawane po 10% `pad_x` / `pad_y` wokół bounding boxa (w `cnn_dataset` `padding = 0`) |
| **Wejście klasyfikatora ResNet-34** | **112 × 112 px** | 12 544 px | Przeskalowanie `transforms.Resize((112, 112))` (wariant bazowy używał `64 × 64 px`) |

> [!NOTE]
> Dłoń na obrazie z kamery drona zajmuje średnio zaledwie **1.29% powierzchni kadru** (mediana **1.13%**, zakres **0.43% – 4.01%**). Z odległości **2.5 m** pojedynczy gest ma rozmiar rzędu zaledwie **24 × 26 px** (~624 piksele).

---

## 2. Pełne klatki z kamery drona (320×240 px) z wykrytą dłonią

Poniższa plansza prezentuje oryginalne klatki z kamery AI-Deck dla wszystkich **8 klas gestów** wraz z ramką lokalizacji dłoni, powiększonym podglądem wycinka oraz dokładnym udziałem procentowym dłoni w kadrze:

![Pełne klatki z kamery drona AI-Deck z wykrytą dłonią](figures/01_drone_frames_with_hand_overview.png)

---

## 3. Wycięte gesty dłoni (Cropped): natywna rozdzielczość vs wejście ResNet-34

Poniższe zestawienie pokazuje te same 8 wyciętych gestów w trzech ujęciach:
1. **Skala względna na wspólnej siatce 64×64 px** — uwidacznia rzeczywiste różnice w wielkości wycinków (`28×42` vs `37×42 px`).
2. **Podgląd pikseli (Nearest-Neighbor)** — surowa informacja pikselowa, z której sieć musi rozróżnić układ palców.
3. **Wejście sieci ResNet-34 (`112×112 px`, Bilinear)** — obraz dokładnie w takiej postaci, w jakiej trafia do klasyfikatora.

![Wycięte gesty dłoni w rozdzielczości natywnej i po przeskalowaniu do 112x112](figures/02_cropped_gestures_native_vs_upscaled.png)

---

## 4. Porównanie skali pikselowej 1:1 (bez powiększania)

Poniższa grafika zestawienia **1:1** prezentuje pełną klatkę `320×240 px` obok wszystkich 8 wyciętych gestów w ich **rzeczywistej proporcji pikselowej**, aby zobrazować fizyczną wielkość obiektu względem całego kadru:

![Porównanie skali pikselowej 1:1 pełnej klatki i wycinków gestów](figures/04_pixel_scale_1to1_sheet.png)

---

## 5. Wpływ odległości (1.0 m – 2.5 m) na rozdzielczość wycinka

Wraz ze wzrostem dystansu operatora od drona powierzchnia dłoni spada ponad **dwukrotnie** (mediana pola spada z **1 462 px²** przy 1.0 m do **624 px²** przy 2.5 m):

![Wpływ odległości od kamery drona na rozdzielczość wycinka dłoni](figures/03_distance_vs_resolution_comparison.png)

### Statystyka rozdzielczości cropów według odległości (`N = 5 123`)

| Odległość | Liczba próbek | Szerokość W [px] (min / **med** / max) | Wysokość H [px] (min / **med** / max) | Mediana pola [px²] |
|---|---:|---:|---:|---:|
| **1.0 m** (`1metr`) | 924 | 25 / **37** / 57 | 24 / **41** / 58 | **1 462 px²** |
| **1.4 m** (`1_4metra`) | 991 | 20 / **34** / 54 | 20 / **35** / 56 | **1 216 px²** |
| **1.5 m** (`1_5metra`) | 955 | 23 / **32** / 43 | 15 / **34** / 46 | **1 089 px²** |
| **1.7 m** (`1_7metra`) | 314 | 23 / **32** / 47 | 24 / **35** / 47 | **1 122 px²** |
| **2.0 m** (`2metry`) | 314 | 20 / **29** / 43 | 22 / **32** / 45 | **924 px²** |
| **2.3 m** (`2_3metra`) | 668 | 19 / **26** / 36 | 18 / **28** / 38 | **702 px²** |
| **2.5 m** (`2_5metra`) | 957 | 18 / **24** / 32 | 20 / **26** / 35 | **624 px²** |

### Statystyka rozdzielczości cropów według klasy gestu (`N = 5 123`)

| Klasa gestu | Liczba próbek (train + val) | Szerokość W [px] (min / **med** / max) | Wysokość H [px] (min / **med** / max) |
|---|---:|---:|---:|
| `closehand` | 943 (752 + 191) | 19 / **29** / 50 | 15 / **29** / 44 |
| `dislike` | 513 (410 + 103) | 18 / **27** / 42 | 20 / **32** / 52 |
| `left` | 569 (457 + 112) | 20 / **32** / 51 | 19 / **32** / 53 |
| `ok` | 586 (469 + 117) | 19 / **29** / 47 | 22 / **33** / 51 |
| `openhand` | 869 (694 + 175) | 22 / **35** / 57 | 21 / **38** / 58 |
| `right` | 557 (446 + 111) | 21 / **32** / 53 | 22 / **34** / 56 |
| `shaka` | 603 (484 + 119) | 22 / **33** / 50 | 18 / **29** / 46 |
| `v` | 483 (386 + 97) | 19 / **28** / 45 | 23 / **37** / 58 |

---

## 6. Struktura wyeksportowanych plików

- `figures/` — gotowe plansze porównawcze (`.png`) do pracy dyplomowej / prezentacji
- `raw_frames/` — oryginalne klatki z kamery drona (`320×240 px` dla 8 gestów i 4 odległości + przykład `320×320 px`)
- `cropped_gestures/` — oryginalne wycięte gesty (`18–57 × 15–58 px`) bezpośrednio z `cnn_dataset`
