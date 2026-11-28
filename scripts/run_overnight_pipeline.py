#!/usr/bin/env python3
"""
scripts/run_overnight_pipeline.py

Zautomatyzowany potok nocny (Overnight Pipeline):
1. Oczekuje na zakończenie bieżącego treningu YOLO (Etap 1: Detektor dłoni).
2. Kopiuje najlepszy model YOLO i wykresy do dedykowanego folderu oznaczonego datą (np. weights/YYYY-MM-DD/ i reports/YYYY-MM-DD/).
3. Uruchamia pełny zestaw eksperymentów ResNet na nowym zbiorze 5 123 wycinków gestów (Etap 2: Klasyfikator),
   zaczynając od zwycięskiej architektury (ResNet-34 Hires 112x112), a następnie ResNet-18 Hires, ważone klasy itp.
4. Porównuje wszystkie modele, wybiera bezwzględnie najlepszy, eksportuje do TorchScript i generuje zbiorczy raport Markdown dla użytkownika.
"""

import os
import sys
import time
import shutil
import glob
from pathlib import Path
from datetime import datetime
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))


def get_yolo_pid():
    import subprocess
    try:
        out = subprocess.check_output(["pgrep", "-f", "scripts/train_yolo.py"]).decode().strip()
        pids = [int(p) for p in out.splitlines() if p.isdigit()]
        my_pid = os.getpid()
        pids = [p for p in pids if p != my_pid]
        return pids[0] if pids else None
    except Exception:
        return None


def wait_for_yolo():
    print("⏳ [Pipeline Nocny] Oczekiwanie na zakończenie treningu YOLO...")
    csv_file = PROJECT_ROOT / "runs" / "detect" / "hand_detector" / "results.csv"

    last_epoch = -1
    while True:
        pid = get_yolo_pid()
        if pid is None:
            print("✅ [Pipeline Nocny] Proces YOLO zakończył działanie!")
            break

        if csv_file.exists():
            try:
                df = pd.read_csv(csv_file)
                if len(df) > 0 and len(df) != last_epoch:
                    last_epoch = len(df)
                    row = df.iloc[-1]
                    map50 = row.get("metrics/mAP50(B)", 0.0)
                    prec = row.get("metrics/precision(B)", 0.0)
                    rec = row.get("metrics/recall(B)", 0.0)
                    print(f"   📊 [YOLO] Epoka {last_epoch}/100 | mAP50: {map50*100:.2f}% | P: {prec*100:.1f}% | R: {rec*100:.1f}% (PID {pid})")
            except Exception:
                pass

        time.sleep(15)

    # Krótka pauza na zwolnienie plików i domknięcie wątków
    time.sleep(5)


def organize_yolo_artifacts(date_str: str, dated_weights_dir: Path, dated_reports_dir: Path):
    print(f"\n📁 [Pipeline Nocny] Porządkowanie wag i raportów YOLO do folderu z datą: {date_str}...")
    yolo_run_dir = PROJECT_ROOT / "runs" / "detect" / "hand_detector"
    best_pt = yolo_run_dir / "weights" / "best.pt"

    yolo_reports_dir = dated_reports_dir / "yolo"
    yolo_reports_dir.mkdir(parents=True, exist_ok=True)

    if best_pt.exists():
        # Zapisz w dedykowanym folderze z datą
        shutil.copy2(best_pt, dated_weights_dir / f"yolo_hand_detector_{date_str}.pt")
        shutil.copy2(best_pt, dated_weights_dir / "yolo_hand_detector_best.pt")

        # Zaktualizuj główne wagi
        main_weights_dir = PROJECT_ROOT / "weights"
        main_weights_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, main_weights_dir / f"yolo_hand_detector_{date_str}.pt")
        shutil.copy2(best_pt, main_weights_dir / "yolo_hand_detector.pt")
        print(f"   💾 Zapisano wagi YOLO:")
        print(f"      • {dated_weights_dir / f'yolo_hand_detector_{date_str}.pt'}")
        print(f"      • {main_weights_dir / 'yolo_hand_detector.pt'}")

    # Skopiuj wykresy i wyniki YOLO
    for f in yolo_run_dir.glob("*.png"):
        shutil.copy2(f, yolo_reports_dir / f.name)
    for f in yolo_run_dir.glob("*.jpg"):
        shutil.copy2(f, yolo_reports_dir / f.name)
    if (yolo_run_dir / "results.csv").exists():
        shutil.copy2(yolo_run_dir / "results.csv", yolo_reports_dir / "yolo_results.csv")

    print(f"   📊 Skopiowano metryki i wykresy YOLO do: {yolo_reports_dir}")


def run_resnet_experiments_suite(date_str: str, dated_weights_dir: Path, dated_reports_dir: Path):
    print("\n" + "=" * 78)
    print(f"🧠 [Pipeline Nocny] ROZPOCZYNANIE PAKIETU TRENINGOWEGO RESNET (8 GESTÓW)")
    print(f"   Katalog wag z datą   : {dated_weights_dir}")
    print(f"   Katalog raportów     : {dated_reports_dir}")
    print("=" * 78)

    from run_all_gestures_experiments import run_all_gestures_experiments

    # Uruchomienie badań (rozpoczyna się od ResNet-34 Hires 112x112)
    results = run_all_gestures_experiments()

    # Kopiowanie do folderów oznaczonych datą
    resnet_weights_dir = dated_weights_dir / "resnet"
    resnet_weights_dir.mkdir(parents=True, exist_ok=True)

    source_weights_dir = PROJECT_ROOT / "weights" / "resnet_all_gestures"
    for f in source_weights_dir.glob("*.pt"):
        shutil.copy2(f, resnet_weights_dir / f.name)
    for f in source_weights_dir.glob("*.ckpt"):
        shutil.copy2(f, resnet_weights_dir / f.name)

    resnet_reports_dir = dated_reports_dir / "resnet"
    resnet_reports_dir.mkdir(parents=True, exist_ok=True)

    source_reports_dir = PROJECT_ROOT / "reports" / "resnet_all_gestures"
    for f in source_reports_dir.glob("*.*"):
        shutil.copy2(f, resnet_reports_dir / f.name)

    # Zapisz najlepszy model z datą w głównym dated_weights_dir
    best_exp = max(results, key=lambda x: x["accuracy"])
    if (source_weights_dir / "resnet_all8_best.pt").exists():
        shutil.copy2(source_weights_dir / "resnet_all8_best.pt", dated_weights_dir / f"resnet_best_{date_str}.pt")
    if (source_weights_dir / "resnet_all8_best.torchscript.pt").exists():
        shutil.copy2(source_weights_dir / "resnet_all8_best.torchscript.pt", dated_weights_dir / f"resnet_best_{date_str}.torchscript.pt")

    return results, best_exp


def generate_master_overnight_report(date_str: str, dated_weights_dir: Path, dated_reports_dir: Path, resnet_results: list, best_exp: dict):
    report_file = PROJECT_ROOT / f"RAPORT_TRENINGU_{date_str}.md"
    dated_report_file = dated_reports_dir / "RAPORT_TRENINGU.md"

    # Wczytaj metryki YOLO
    yolo_csv = PROJECT_ROOT / "runs" / "detect" / "hand_detector" / "results.csv"
    yolo_info = {}
    if yolo_csv.exists():
        try:
            df = pd.read_csv(yolo_csv)
            best_yolo = df.loc[df["metrics/mAP50(B)"].idxmax()]
            yolo_info = {
                "epochs": len(df),
                "mAP50": best_yolo.get("metrics/mAP50(B)", 0.0) * 100,
                "mAP50_95": best_yolo.get("metrics/mAP50-95(B)", 0.0) * 100,
                "precision": best_yolo.get("metrics/precision(B)", 0.0) * 100,
                "recall": best_yolo.get("metrics/recall(B)", 0.0) * 100,
            }
        except Exception:
            pass

    import json
    manifest_info = {}
    manifest_path = PROJECT_ROOT / "data" / "dataset_manifest.json"
    if manifest_path.exists():
        try:
            with open(manifest_path, "r", encoding="utf-8") as mf:
                manifest_info = json.load(mf)
        except Exception:
            pass

    total_images = manifest_info.get("total_images", "N/A")
    total_crops = manifest_info.get("total_crops", "N/A")
    train_images = manifest_info.get("train_images", "N/A")
    val_images = manifest_info.get("val_images", "N/A")

    content = f"""# 🏆 Raport Treningu Nocnego z Datą: {date_str}

Raport wygenerowany automatycznie po pełnym przetrenowaniu dwustopniowego systemu detekcji i klasyfikacji gestów dłoni.

---

## 1. Zbiór Danych (Stan na {date_str})
- **Liczba klatek w zbiorze**: {total_images} klatek
- **Liczba dłoni (cropów)**: {total_crops} wycinków
- **Podział chronologiczny (Temporal Split 80/20)**:
  - Trening: {train_images} klatek
  - Walidacja: {val_images} klatek
- **Liczba klas gestów**: 8 (`closehand`, `dislike`, `left`, `ok`, `openhand`, `right`, `shaka`, `v`)

---

## 2. Etap 1: Detektor Dłoni (YOLO Nano)
- **Model bazowy**: YOLO Nano (`weights/yolo26n.pt`)
- **Liczba epok**: {yolo_info.get('epochs', 'N/A')}
- **Najlepsze metryki detekcji**:
  - **mAP@50**: **{yolo_info.get('mAP50', 0.0):.2f}%**
  - **mAP@50-95**: **{yolo_info.get('mAP50_95', 0.0):.2f}%**
  - **Precyzja (Precision)**: **{yolo_info.get('precision', 0.0):.2f}%**
  - **Czułość (Recall)**: **{yolo_info.get('recall', 0.0):.2f}%**
- **Zapisane wagi**:
  - `[weights/{date_str}/yolo_hand_detector_{date_str}.pt](file://{dated_weights_dir}/yolo_hand_detector_{date_str}.pt)`
  - `[weights/yolo_hand_detector.pt](file://{PROJECT_ROOT}/weights/yolo_hand_detector.pt)`

---

## 3. Etap 2: Klasyfikator Gestów (ResNet - 8 Klas)
Zwycięzcą pakietu eksperymentów został: **`{best_exp['exp_id']}`** ({best_exp['model_name'].upper()})!

### Tabela wyników wszystkich przetrenowanych wariantów:

| Miejsce | Eksperyment | Model | Rozdzielczość | Ważenie Klas | Val Acc (%) | Macro F1 (%) | Czas (s) |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
"""

    sorted_results = sorted(resnet_results, key=lambda x: x["accuracy"], reverse=True)
    medals = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣"]
    for i, r in enumerate(sorted_results):
        m = medals[i] if i < len(medals) else f"{i+1}."
        weights_str = "TAK" if r["use_class_weights"] else "NIE"
        content += f"| {m} | **{r['exp_id']}** | {r['model_name'].upper()} | {r['img_size']}x{r['img_size']} | {weights_str} | **{r['accuracy']*100:.2f}%** | {r['f1_macro']*100:.2f}% | {r['duration_sec']:.1f} s |\n"

    content += f"""
### 🎯 Szczegółowe wyniki gestów dla najlepszego modelu ({best_exp['exp_id']}):
"""
    for g_name, f1_val in best_exp.get("per_class_f1", {}).items():
        content += f"- **{g_name}**: F1 = **{f1_val*100:.1f}%**\n"

    content += f"""
---

## 4. Gdzie znajdują się wszystkie pliki z datą {date_str}?
Wszystkie artefakty zostały bezpiecznie posegregowane w folderach z dzisiejszą datą:

- 📦 **Folder wag**: `[weights/{date_str}/](file://{dated_weights_dir})`
  - Najlepszy YOLO: `yolo_hand_detector_{date_str}.pt`
  - Najlepszy ResNet PyTorch: `resnet_best_{date_str}.pt`
  - Najlepszy ResNet TorchScript (do wdrożeń): `resnet_best_{date_str}.torchscript.pt`
  - Wszystkie checkpointy: `weights/{date_str}/resnet/`
- 📊 **Folder raportów i wykresów**: `[reports/{date_str}/](file://{dated_reports_dir})`
  - Raport zbiorczy: `reports/{date_str}/RAPORT_TRENINGU.md`
  - Wykresy i metryki YOLO: `reports/{date_str}/yolo/`
  - Wykresy, macierze pomyłek i próbki ResNet: `reports/{date_str}/resnet/`
"""

    with open(report_file, "w", encoding="utf-8") as f:
        f.write(content)
    with open(dated_report_file, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"\n🎉 [Pipeline Nocny] Wygenerowano zbiorczy raport:")
    print(f"   • {report_file}")
    print(f"   • {dated_report_file}")


def main():
    date_str = datetime.now().strftime("%Y-%m-%d")

    dated_weights_dir = PROJECT_ROOT / "weights" / date_str
    dated_reports_dir = PROJECT_ROOT / "reports" / date_str
    dated_weights_dir.mkdir(parents=True, exist_ok=True)
    dated_reports_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print(f"🌙 URUCHAMIANIE ZAUTOMATYZOWANEGO POTOKU NOCNEGO ({date_str})")
    print(f"📁 Wszystkie modele i raporty wylądują w folderach z datą: {date_str}")
    print("=" * 78)

    # 1. Czekaj na YOLO
    wait_for_yolo()

    # 2. Porządkuj YOLO
    organize_yolo_artifacts(date_str, dated_weights_dir, dated_reports_dir)

    # 3. Uruchom zestaw ResNet
    resnet_results, best_exp = run_resnet_experiments_suite(date_str, dated_weights_dir, dated_reports_dir)

    # 4. Generuj raport zbiorczy
    generate_master_overnight_report(date_str, dated_weights_dir, dated_reports_dir, resnet_results, best_exp)

    print("\n" + "=" * 78)
    print("🌟 ZAKOŃCZONO CAŁY NOCNY PROCES TRENINGU I EWALUACJI!")
    print(f"   Wszystkie wyniki czekają w folderze: weights/{date_str}/ oraz reports/{date_str}/")
    print("=" * 78)


if __name__ == "__main__":
    main()
