# Chess AI Analyzer

Desktop-Tool (Python + Tkinter + OpenCV) zur Live-Erkennung von 2D-Schachbrettern per Screen-Capture und zur Stellungsanalyse mit **Stockfish** über UCI.

## Features

- **Screen-Capture & ROI-Auswahl:** Erfasst einen frei wählbaren 8×8-Brettbereich via `mss`.
- **Muster- & Kantenvergleich:** Kalibriert Figurenvorlagen aus einem Referenzbild (`reference_board.webp`) oder dem aktuellen Brett.
- **Elo-Steuerung & Live-Scan:** Unterstützt Spielstärken-Presets sowie Einzel- und Intervall-Scans.
- **Zug-Vorschau:** Zeigt Bewertung, Hauptvariante (PV), FEN und den empfohlenen Zug auf einem Brett-Canvas an.

## Installation

1. Repository klonen oder ZIP entpacken.
2. **Python 3.10+** installieren ([python.org/downloads](https://www.python.org/downloads/)) — unter Windows *„Add Python to PATH“* aktivieren.
3. Abhängigkeiten installieren:
   - Windows: `install.bat` ausführen
   - Alternativ manuell: `pip install -r requirements.txt`
4. **Stockfish** herunterladen ([stockfishchess.org/download](https://stockfishchess.org/download/)) und das Archiv entpacken.

## Start & Erste Einrichtung

1. App starten (`start.bat` bzw. `python app.py`).
2. Über **„Stockfish auswählen“** die `stockfish.exe` (bzw. Binary) hinterlegen.
3. Das Brett in einer klaren 2D-Ansicht mit passendem Figurensatz öffnen.
4. **„Brettbereich auswählen“** klicken und **nur** die 8×8 Felder einrahmen (ohne Koordinaten oder äußeren Rahmen).
5. **„Brettstil kalibrieren“** (oder Muster aus dem aktuellen Brett lernen) ausführen.
6. Mit **„Jetzt scannen“** die erkannte FEN prüfen und bei Bedarf **„START LIVE SCAN“** aktivieren.

## Limits & Hinweise

- **Bilderkennung:** Prototypischer Template-/Konturvergleich. Zoom, Themes, Animationen, Move-Dots, Hover-Effekte oder Overlays können die Erkennung verfälschen.
- **Spielzustand aus Standbildern:** Zugrecht (`w`/`b`), Rochaderechte und *en passant* lassen sich aus einem einzelnen Frame nicht zuverlässig ableiten und werden vereinfacht/gesetzt.
- **Qualitätssicherung:** Vor jeder Analyse die angezeigte FEN gegen das Brett gegenchecken.
- **Einsatzbereich:** Gedacht für Analyse, Trainingsstellungen und lokale/Offline-Partien — nicht für den Einsatz in laufenden Online-Partien.
