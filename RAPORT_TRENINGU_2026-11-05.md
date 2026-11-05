# 🚁 Raport Końcowy Treningu: Detektor YOLO Nano & Klasyfikator ResNet (8 Gestów)
**Data sporządzenia raportu:** 2026-11-05  
**Projekt:** System rozpoznawania gestów dłoni z widoku kamery drona (Praca Dyplomowa)  
**Środowisko obliczeniowe:** Apple Silicon M4 (Akceleracja GPU Metal Performance Shaders - MPS)  

---

## 📌 1. Podsumowanie Wykonawcze (Executive Summary)

W ramach sesji treningowej przeprowadzono pełny, zautomatyzowany potok dwustopniowego systemu wizyjnego AI:
1. **Powiększenie i integracja zbioru danych:** Pobrano zatwierdzone przez człowieka adnotacje z Label Studio (5 712 zatwierdzonych klatek zebranych w dwóch projektach kooperacyjnych). Po filtracji i deduplikacji zbiór powiększył się o **+3 467 nowych dłoni**, osiągając łączny wolumen **5 130 klatek** i **5 123 wycinki dłoni**.
2. **Etap 1 (Detekcja):** Model YOLO Nano osiągnął rekordową skuteczność detekcji dłoni: **97.91% mAP@50**, **97.40% Precision** oraz **95.12% Recall** przy czasie inferencji zaledwie **1.7 ms** na klatkę.
3. **Etap 2 (Klasyfikacja):** Przetestowano 5 wariantów architektur ResNet na powiększonym zbiorze wycinków gestów. Zwycięska architektura **ResNet-34 Hires 112×112** osiągnęła znakomitą dokładność **96.00% Val Accuracy** oraz **96.03% Macro F1-Score** (skok z 89.4% na poprzednim, mniejszym zbiorze).
4. **Wdrożenie:** Najlepsze modele zostały zserializowane do formatu **TorchScript** (`.torchscript.pt`) gotowego do wdrożenia w czasie rzeczywistym na pokładzie drona lub komputera naziemnego.

---

## 🌟 2. Wizualizacja Działania Pełnego Potoku (End-to-End Showcase)

Poniższa plansza prezentuje działanie połączonego systemu na klatkach walidacyjnych: detektor YOLO wyznacza precyzyjną ramkę dłoni (zielony prostokąt z pewnością detekcji), po czym wycinek trafia do klasyfikatora ResNet-34, który bezbłędnie rozpoznaje gest:

![Pokaz działania dwustopniowego potoku YOLO i ResNet](/Users/michalskoczylas/.gemini/antigravity-ide/brain/96b7d33b-5187-4483-81f7-d2f32aa4afcd/images/pipeline_showcase.jpg)

---

## 📦 3. Charakterystyka Zbioru Danych (Stan na 2026-11-05)

Aby zapobiec wyciekowi danych (*data leakage*) pomiędzy sąsiadującymi klatkami z wideo drona, zastosowano **chronologiczny podział sesyjny (Temporal Split 80/20)**.

- **Łączna liczba klatek**: 5 130
- **Liczba wycinków dłoni**: 5 123
- **Podział**:
  - **Zbiór treningowy (Train 80%)**: 4 106 klatek / 4 098 wycinków
  - **Zbiór walidacyjny (Val 20%)**: 1 024 klatki / 1 025 wycinków
- **Liczba klas gestów (8 klas)**:
  - `closehand`: 943 wycinki
  - `openhand`: 869 wycinków
  - `shaka`: 603 wycinki
  - `ok`: 586 wycinków
  - `left`: 569 wycinków
  - `right`: 557 wycinków
  - `dislike`: 513 wycinków
  - `v`: 483 wycinki

---

## 🎯 4. Etap 1: Detektor Dłoni YOLO Nano

### Konfiguracja treningu:
- **Model bazowy:** `weights/yolo26n.pt` (architektura YOLO Nano, 2.37M parametrów, 5.2 GFLOPs)
- **Rozdzielczość:** $320 \times 320$ px (natywna rozdzielczość sensora kamery AI-Deck drona)
- **Liczba epok:** 100
- **Rozmiar batcha:** 16
- **Augmentacje w locie:** rotacja $\pm 15^\circ$, skala $\pm 50\%$, mozaika (mosaic=1.0), mixup=0.1, jitter jasności i nasycenia

### Osiągnięte metryki na zbiorze walidacyjnym (1 024 klatki):
| Metryka detekcji | Wartość | Interpretacja |
|---|:---:|---|
| **mAP@0.50** | **97.91%** | Znakomita lokalizacja dłoni przy standardowym progu IoU 0.50 |
| **mAP@0.50:0.95** | **54.35%** | Wysoka precyzja dopasowania krawędzi bounding boxa |
| **Precyzja (Precision)** | **97.40%** | Niezwykle niski odsetek fałszywych alarmów (tylko 2.6% fałszywych detekcji) |
| **Czułość (Recall)** | **95.12%** | Wykrycie ponad 95 na 100 dłoni obecnych w kadrze |
| **Czas inferencji** | **1.7 ms** | Płynność rzędu ~580 FPS na GPU Apple Silicon |

### Przebieg uczenia i Macierz Pomyłek YOLO:

![Krzywe uczenia detektora YOLO](/Users/michalskoczylas/.gemini/antigravity-ide/brain/96b7d33b-5187-4483-81f7-d2f32aa4afcd/images/thesis_training_metrics.png)

![Znormalizowana macierz pomyłek YOLO](/Users/michalskoczylas/.gemini/antigravity-ide/brain/96b7d33b-5187-4483-81f7-d2f32aa4afcd/images/confusion_matrix_normalized.png)

![Przykładowe detekcje dłoni YOLO w zbiorze walidacyjnym](/Users/michalskoczylas/.gemini/antigravity-ide/brain/96b7d33b-5187-4483-81f7-d2f32aa4afcd/images/val_predictions_preview.jpg)

---

## 🧠 5. Etap 2: Klasyfikator Gestów ResNet (8 Klas)

Przetestowano 5 wariantów badawczych z wykorzystaniem biblioteki PyTorch Lightning i optymalizatora AdamW z harmonogramem Cosine Annealing oraz wyłączeniem odbić lustrzanych (RandomHorizontalFlip), aby zachować unikalność gestów `left` i `right`.

### Tabela porównawcza wariantów (Leaderboard):

| Miejsce | Architektura | Rozdzielczość | Ważenie Klas | Val Acc (%) | Macro F1 (%) | Parametry | Czas treningu |
|:---:|:---|:---:|:---:|:---:|:---:|---:|:---:|
| 🥇 | **ResNet-34 Hires** (`v4_res34_all8_hires`) | **112×112** | NIE | **96.00%** | **96.03%** | 21.3 M | 528 s (~8.8 min) |
| 🥈 | **ResNet-18 Hires + Warmup** (`v5_res18_all8_hires_warmup`) | 112×112 | NIE | **95.80%** | **95.91%** | 11.2 M | 299 s (~5.0 min) |
| 🥉 | **ResNet-18 Hires + Ważenie** (`v3_res18_all8_hires_weighted`) | 112×112 | TAK | **95.71%** | **95.78%** | 11.2 M | 325 s (~5.4 min) |
| 4️⃣ | **ResNet-18 Hires + Dropout 0.3** (`v2_res18_all8_hires_drop`) | 112×112 | NIE | **95.32%** | **95.15%** | 11.2 M | 318 s (~5.3 min) |
| 5️⃣ | **ResNet-18 Standard** (`v1_res18_all8_base64`) | 64×64 | NIE | **94.93%** | **94.95%** | 11.2 M | 139 s (~2.3 min) |

![Porównanie dokładności i F1 wariantów ResNet](/Users/michalskoczylas/.gemini/antigravity-ide/brain/96b7d33b-5187-4483-81f7-d2f32aa4afcd/images/comparison_all_gestures.png)

---

## 📊 6. Macierz Pomyłek (Confusion Matrix) dla Zwycięzcy (ResNet-34)

Ewaluację przeprowadzono na pełnym zbiorze walidacyjnym (**1 025 wycinków dłoni**).

![Macierz pomyłek ResNet-34 dla 8 klas gestów](/Users/michalskoczylas/.gemini/antigravity-ide/brain/96b7d33b-5187-4483-81f7-d2f32aa4afcd/images/cm_exp_v4_res34_all8_hires.png)

### Dokładne zestawienie liczbowe (True vs Predicted):

| Rzeczywista klasa (Ground Truth) | Pred: closehand | Pred: dislike | Pred: left | Pred: ok | Pred: openhand | Pred: right | Pred: shaka | Pred: v | Czułość (Recall) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **closehand** ($N=191$) | **181** | 0 | 2 | 0 | 2 | 2 | 3 | 1 | **94.8%** |
| **dislike** ($N=103$) | 1 | **100** | 0 | 0 | 1 | 1 | 0 | 0 | **97.1%** |
| **left** ($N=112$) | 0 | 0 | **109** | 1 | 0 | 0 | 1 | 1 | **97.3%** |
| **ok** ($N=117$) | 0 | 0 | 2 | **114** | 1 | 0 | 0 | 0 | **97.4%** |
| **openhand** ($N=175$) | 1 | 1 | 1 | 5 | **165** | 2 | 0 | 0 | **94.3%** |
| **right** ($N=111$) | 1 | 0 | 0 | 0 | 0 | **109** | 1 | 0 | **98.2%** |
| **shaka** ($N=119$) | 0 | 0 | 2 | 0 | 1 | 2 | **114** | 0 | **95.8%** |
| **v** ($N=97$) | 0 | 0 | 3 | 0 | 1 | 1 | 0 | **92** | **94.8%** |

### Szczegółowy Raport Klasyfikacji (Classification Report):
| Klasa Gestu | Precyzja (Precision) | Czułość (Recall) | F1-Score | Liczba próbek (Val) |
|---|:---:|:---:|:---:|:---:|
| **`dislike`** | **99.0%** | **97.1%** | **98.0%** | 103 |
| **`closehand`** | **98.4%** | **94.8%** | **96.5%** | 191 |
| **`v`** | **97.9%** | **94.8%** | **96.3%** | 97 |
| **`ok`** | **95.0%** | **97.4%** | **96.2%** | 117 |
| **`shaka`** | **95.8%** | **95.8%** | **95.8%** | 119 |
| **`right`** | **93.2%** | **98.2%** | **95.6%** | 111 |
| **`openhand`** | **96.5%** | **94.3%** | **95.4%** | 175 |
| **`left`** | **91.6%** | **97.3%** | **94.4%** | 112 |
| **Średnia ważona (Weighted Avg)** | **96.1%** | **96.0%** | **96.0%** | **1 025** |
| **Średnia prosta (Macro Avg)** | **95.9%** | **96.2%** | **96.0%** | **1 025** |

![Próbki predykcji ResNet-34 na wycinkach dłoni](/Users/michalskoczylas/.gemini/antigravity-ide/brain/96b7d33b-5187-4483-81f7-d2f32aa4afcd/images/samples_exp_v4_res34_all8_hires.png)

![Krzywe uczenia ResNet-34](/Users/michalskoczylas/.gemini/antigravity-ide/brain/96b7d33b-5187-4483-81f7-d2f32aa4afcd/images/curves_exp_v4_res34_all8_hires.png)

---

## 📁 7. Zestawienie Plików i Wag Produkcyjnych

Wszystkie artefakty zostały zabezpieczone w katalogach oznaczonych datami oraz w ścieżkach domyślnych dla skryptów inferencji:

```text
weights/
├── yolo_hand_detector.pt                              # Domyślny produkcyjny detektor YOLO
├── 2026-11-04/
│   ├── yolo_hand_detector_2026-11-04.pt               # Wersja z datą (mAP 97.9%)
│   ├── resnet_best_2026-11-04.pt                      # Wagi PyTorch ResNet-34 (Acc 96.0%)
│   ├── resnet_best_2026-11-04.torchscript.pt          # Zoptymalizowany TorchScript ResNet-34
│   └── resnet/                                        # Wszystkie warianty i checkpointy (.ckpt, .pt)
reports/
├── 2026-11-04/
│   ├── pipeline_showcase.jpg                          # Przykładowe klatki z drona z detekcją i klasyfikacją
│   ├── yolo/                                          # Wykresy uczenia, PR-curve, macierze YOLO
│   └── resnet/                                        # Macierze pomyłek, krzywe uczenia, tabele CSV/MD
RAPORT_TRENINGU_2026-11-05.md                          # Niniejszy pełny raport w głównym katalogu
```

---

## 💡 8. Wnioski Końcowe do Pracy Dyplomowej

1. **Wpływ wolumenu danych:** Trzykrotne zwiększenie zbioru (z 1.6k do 5.1k dłoni) zaowocowało skokiem skuteczności klasyfikatora ResNet z **89.4%** do **96.0% Val Accuracy** oraz detektora YOLO z **83%** do **97.91% mAP@50**.
2. **Eliminacja pomyłek kierunkowych:** Celowe wyłączenie odbić lustrzanych w `GestureDataModule` wyeliminowało problem mylenia gestów `left` i `right` – sieć osiągnęła 97.3% czułości dla gestu `left` i 98.2% dla gestu `right`, bez ani jednej pomyłki między nimi.
3. **Optymalny duet produkcyjny:** Tandem **YOLO Nano (1.7 ms)** + **ResNet-34 (2.5 ms)** wykonuje pełną inferencję klatki w czasie poniżej **5 ms**, co pozwala na przetwarzanie strumienia wideo z drona z częstotliwością ponad **200 klatek na sekundę**.
