# 🏆 Raport Treningu Nocnego z Datą: 2026-11-28

Raport wygenerowany automatycznie po pełnym przetrenowaniu dwustopniowego systemu detekcji i klasyfikacji gestów dłoni.

---

## 1. Zbiór Danych (Stan na 2026-11-28)
- **Liczba klatek w zbiorze**: 5706 klatek
- **Liczba dłoni (cropów)**: 5699 wycinków
- **Podział chronologiczny (Temporal Split 80/20)**:
  - Trening: 4567 klatek
  - Walidacja: 1139 klatek
- **Liczba klas gestów**: 8 (`closehand`, `dislike`, `left`, `ok`, `openhand`, `right`, `shaka`, `v`)

---

## 2. Etap 1: Detektor Dłoni (YOLO Nano)
- **Model bazowy**: YOLO Nano (`weights/yolo26n.pt`)
- **Liczba epok**: 100
- **Najlepsze metryki detekcji**:
  - **mAP@50**: **98.86%**
  - **mAP@50-95**: **58.03%**
  - **Precyzja (Precision)**: **97.45%**
  - **Czułość (Recall)**: **96.67%**
- **Zapisane wagi**:
  - `[weights/2026-11-28/yolo_hand_detector_2026-11-28.pt](file:///Users/michalskoczylas/Documents/studia/thesis/dane/weights/2026-11-28/yolo_hand_detector_2026-11-28.pt)`
  - `[weights/yolo_hand_detector.pt](file:///Users/michalskoczylas/Documents/studia/thesis/dane/weights/yolo_hand_detector.pt)`

---

## 3. Etap 2: Klasyfikator Gestów (ResNet - 8 Klas)
Zwycięzcą pakietu eksperymentów został: **`v4_res34_all8_hires`** (RESNET34)!

### Tabela wyników wszystkich przetrenowanych wariantów:

| Miejsce | Eksperyment | Model | Rozdzielczość | Ważenie Klas | Val Acc (%) | Macro F1 (%) | Czas (s) |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| 🥇 | **v4_res34_all8_hires** | RESNET34 | 112x112 | NIE | **96.40%** | 96.41% | 550.6 s |
| 🥈 | **v3_res18_all8_hires_weighted** | RESNET18 | 112x112 | TAK | **96.40%** | 96.39% | 354.7 s |
| 🥉 | **v2_res18_all8_hires_drop** | RESNET18 | 112x112 | NIE | **96.32%** | 96.27% | 343.5 s |
| 4️⃣ | **v5_res18_all8_hires_warmup** | RESNET18 | 112x112 | NIE | **96.32%** | 96.39% | 322.9 s |
| 5️⃣ | **v1_res18_all8_base64** | RESNET18 | 64x64 | NIE | **95.18%** | 95.13% | 148.3 s |

### 🎯 Szczegółowe wyniki gestów dla najlepszego modelu (v4_res34_all8_hires):
- **closehand**: F1 = **95.7%**
- **dislike**: F1 = **96.6%**
- **left**: F1 = **95.8%**
- **ok**: F1 = **97.0%**
- **openhand**: F1 = **96.8%**
- **right**: F1 = **98.0%**
- **shaka**: F1 = **95.8%**
- **v**: F1 = **95.6%**

---

## 4. Gdzie znajdują się wszystkie pliki z datą 2026-11-28?
Wszystkie artefakty zostały bezpiecznie posegregowane w folderach z dzisiejszą datą:

- 📦 **Folder wag**: `[weights/2026-11-28/](file:///Users/michalskoczylas/Documents/studia/thesis/dane/weights/2026-11-28)`
  - Najlepszy YOLO: `yolo_hand_detector_2026-11-28.pt`
  - Najlepszy ResNet PyTorch: `resnet_best_2026-11-28.pt`
  - Najlepszy ResNet TorchScript (do wdrożeń): `resnet_best_2026-11-28.torchscript.pt`
  - Wszystkie checkpointy: `weights/2026-11-28/resnet/`
- 📊 **Folder raportów i wykresów**: `[reports/2026-11-28/](file:///Users/michalskoczylas/Documents/studia/thesis/dane/reports/2026-11-28)`
  - Raport zbiorczy: `reports/2026-11-28/RAPORT_TRENINGU.md`
  - Wykresy i metryki YOLO: `reports/2026-11-28/yolo/`
  - Wykresy, macierze pomyłek i próbki ResNet: `reports/2026-11-28/resnet/`
