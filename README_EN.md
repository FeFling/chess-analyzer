# Chess AI Analyzer

Desktop tool (Python + Tkinter + OpenCV) for live 2D chessboard recognition via screen capture and position analysis using **Stockfish** over UCI.

## Features

- **Screen Capture & ROI Selection:** Captures a user-defined 8×8 board region using `mss`.
- **Template & Edge Matching:** Calibrates piece templates directly from the current board.
- **Elo Control & Live Scan:** Supports playing-strength presets as well as single-shot and interval-based live scanning.
- **Move Preview:** Displays evaluation, principal variation (PV), FEN, and the recommended move on a built-in board canvas.

## Installation

1. Clone the repository or extract the ZIP archive.
2. Install **Python 3.10+** ([python.org/downloads](https://www.python.org/downloads/)) — on Windows, make sure to check *"Add Python to PATH"*.
3. Install dependencies:
   - Windows: run `install.bat`
   - Manual: `pip install -r requirements.txt`
4. Download **Stockfish** ([stockfishchess.org/download](https://stockfishchess.org/download/)) and extract the archive.

## Setup & Usage

1. Launch the app (`start.bat` or `python app.py`).
2. Click **"Stockfish auswählen"** (Select Stockfish) and point to your `stockfish.exe` (or binary).
3. Open your chessboard in a clear 2D view with a matching piece set.
4. Click **"Brettbereich auswählen"** (Select Board Area) and frame **only** the 8×8 squares (without coordinates or outer window borders).
5. Run **"Brettstil kalibrieren"** (Calibrate Board Style) or learn templates from the current board.
6. Test the detected FEN with **"Jetzt scannen"** (Scan Now), then enable **"START LIVE SCAN"** if needed.

## Limitations & Notes

- **Image Recognition:** Prototypical template/contour matching. Different zoom levels, themes, animations, move dots, hover effects, or overlays can cause misclassifications.
- **Game State from Still Frames:** Side to move (`w`/`b`), castling rights, and *en passant* cannot be reliably inferred from a single frame and are simplified/defaulted.
- **Verification:** Always double-check the displayed FEN against the actual board before relying on an analysis.
- **Intended Use:** Built for analysis, training positions, and local/offline games — not intended as hidden engine assistance in active online games.
