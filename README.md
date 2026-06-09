# Skaner i solver kostki Rubika

Program do skanowania kostki Rubika 3x3 z kamery, rozpoznawania kolorów pól oraz generowania rozwiązania kostki.

## Funkcje

- wybór kamery z poziomu aplikacji,
- skanowanie 6 ścian kostki w ustalonej kolejności,
- klasyfikacja kolorów pól na podstawie przestrzeni BGR, HSV i LAB,
- stabilizacja odczytu na podstawie kilku kolejnych klatek,
- automatyczne zbudowanie stanu całej kostki,
- generowanie rozwiązania z użyciem biblioteki `kociemba`,
- prezentacja rozwiązania w notacji standardowej oraz w formie opisowej dla początkujących,
- możliwość ręcznej korekty błędnie rozpoznanych pól,
- lokalny zapis raportów, screenshotów skanów i statystyk FPS.

## Wymagania

- Python 3.12 lub nowszy,
- kamera internetowa,
- system z obsługą okien OpenCV.

## Instalacja

```bash
pip install -r requirements.txt
```

## Uruchomienie

```bash
python main.py
```

Po uruchomieniu należy wybrać kamerę, a następnie pokazywać kolejne ściany kostki zgodnie z instrukcjami widocznymi w aplikacji.

## Sterowanie

### Ekran skanowania

- `SPACJA` - zapis aktualnej ściany,
- `Z` - cofnięcie ostatniego skanu,
- `ENTER` - przejście do ekranu wyniku po zeskanowaniu 6 ścian,
- `R` - reset skanowania,
- `Q` / `ESC` - zakończenie programu.

### Ekran wyniku i korekty

- `1` - tryb notacji standardowej,
- `2` - tryb opisowy dla początkujących,
- `N` - następny ruch,
- `P` - poprzedni ruch,
- strzałki - wybór pola,
- `[` / `]` - zmiana ściany,
- `W`, `R`, `G`, `Y`, `O`, `B` - ręczna korekta koloru pola,
- `S` - powrót do skanowania,
- `ENTER` - zapis raportu,
- `Q` / `ESC` - zakończenie programu.

## Pliki generowane lokalnie

Program generuje lokalne raporty i artefakty, m.in.:

- `scan_report.json`,
- `fps_report.json`,
- `fps_summary.json`,
- `scan_predictions.txt`,
- katalog `reports/`.
