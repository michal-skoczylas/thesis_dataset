# 🏆 Raport Treningu Nocnego z Datą: 2026-11-04

Raport wygenerowany automatycznie po pełnym przetrenowaniu dwustopniowego systemu detekcji i klasyfikacji gestów dłoni.

---

## 1. Zbiór Danych (Stan na 2026-11-04)
- **Liczba klatek w zbiorze**: 5 130 klatek
- **Liczba dłoni (cropów)**: 5 123 wycinki (+3 467 nowych dłoni dodanych w tej sesji)
- **Podział chronologiczny (Temporal Split 80/20)**:
  - Trening: 4 106 klatek / 4 098 cropów
  - Walidacja: 1 024 klatki / 1 025 cropów
- **Liczba klas gestów**: 8 (`closehand`, `dislike`, `left`, `ok`, `openhand`, `right`, `shaka`, `v`)

---

## 2. Etap 1: Detektor Dłoni (YOLO Nano)
- **Model bazowy**: YOLO Nano (`weights/yolo26n.pt`)
- **Liczba epok**: 100
- **Najlepsze metryki detekcji**:
  - **mAP@50**: **97.91%**
  - **mAP@50-95**: **54.35%**
  - **Precyzja (Precision)**: **97.40%**
  - **Czułość (Recall)**: **95.12%**
- **Zapisane wagi**:
  - `[weights/2026-11-04/yolo_hand_detector_2026-11-04.pt](file:///Users/michalskoczylas/Documents/studia/thesis/dane/weights/2026-11-04/yolo_hand_detector_2026-11-04.pt)`
  - `[weights/yolo_hand_detector.pt](file:///Users/michalskoczylas/Documents/studia/thesis/dane/weights/yolo_hand_detector.pt)`

---

## 3. Etap 2: Klasyfikator Gestów (ResNet - 8 Klas)
Zwycięzcą pakietu eksperymentów został: **`v4_res34_all8_hires`** (RESNET34)!

### Tabela wyników wszystkich przetrenowanych wariantów:

| Miejsce | Eksperyment | Model | Rozdzielczość | Ważenie Klas | Val Acc (%) | Macro F1 (%) | Czas (s) |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| 🥇 | **v4_res34_all8_hires** | RESNET34 | 112x112 | NIE | **96.00%** | 96.03% | 528.0 s |
| 🥈 | **v5_res18_all8_hires_warmup** | RESNET18 | 112x112 | NIE | **95.80%** | 95.91% | 298.9 s |
| 🥉 | **v3_res18_all8_hires_weighted** | RESNET18 | 112x112 | TAK | **95.71%** | 95.78% | 325.0 s |
| 4️⃣ | **v2_res18_all8_hires_drop** | RESNET18 | 112x112 | NIE | **95.32%** | 95.15% | 318.2 s |
| 5️⃣ | **v1_res18_all8_base64** | RESNET18 | 64x64 | NIE | **94.93%** | 94.95% | 138.8 s |

### 🎯 Szczegółowe wyniki gestów dla najlepszego modelu (v4_res34_all8_hires):
- **closehand**: F1 = **96.5%**
- **dislike**: F1 = **98.0%**
- **left**: F1 = **94.4%**
- **ok**: F1 = **96.2%**
- **openhand**: F1 = **95.4%**
- **right**: F1 = **95.6%**
- **shaka**: F1 = **95.8%**
- **v**: F1 = **96.3%**

---

## 4. Gdzie znajdują się wszystkie pliki z datą 2026-11-04?
Wszystkie artefakty zostały bezpiecznie posegregowane w folderach z dzisiejszą datą:

- 📦 **Folder wag**: `[weights/2026-11-04/](file:///Users/michalskoczylas/Documents/studia/thesis/dane/weights/2026-11-04)`
  - Najlepszy YOLO: `yolo_hand_detector_2026-11-04.pt`
  - Najlepszy ResNet PyTorch: `resnet_best_2026-11-04.pt`
  - Najlepszy ResNet TorchScript (do wdrożeń): `resnet_best_2026-11-04.torchscript.pt`
  - Wszystkie checkpointy: `weights/2026-11-04/resnet/`
- 📊 **Folder raportów i wykresów**: `[reports/2026-11-04/](file:///Users/michalskoczylas/Documents/studia/thesis/dane/reports/2026-11-04)`
  - Raport zbiorczy: `reports/2026-11-04/RAPORT_TRENINGU.md`
  - Wykresy i metryki YOLO: `reports/2026-11-04/yolo/`
  - Wykresy, macierze pomyłek i próbki ResNet: `reports/2026-11-04/resnet/`
