# Hand-Drawn Trajectory Completion with PyTorch LSTM

Modular PyTorch pipeline that learns 2D hand-drawn stroke dynamics from normalized step deltas `(dx, dy)` and autoregressively completes the remaining 60% of an unseen stroke given the first 40% as context.

## Quick Start (Local or Google Colab)

```bash
pip install -r requirements.txt
python main.py
```

## Outputs
- `outputs/stroke_comparison.png`: 2-panel comparison (trajectory roll-out + train/val MSE curves)
- `outputs/stroke_prediction.gif`: Animated step-by-step stroke completion GIF
- `outputs/stroke_lstm_best.pt`: Best validation checkpoint weights

## Plugging in Google Quick, Draw! Data
Download any `.ndjson` file from the QuickDraw simplified dataset and replace `generate_synthetic_strokes()` in `main.py` with `load_quickdraw_ndjson(Path("cat.ndjson"))`.
