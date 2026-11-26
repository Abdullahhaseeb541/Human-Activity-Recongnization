# Detailed task map (manual page references)

| Manual section | Requirement | Scaffold file / output |
|---|---|---|
| p. 4, 1.1–1.2 | Download raw UCI data, print shapes, relabel, count classes | `src/load_data.py`; remaining work in `src/prepare.py` |
| p. 4, 1.3 | Plot one window per activity and describe moving vs still | `src/plot_windows.py`, `results/example_windows.png` |
| p. 4, 1.4–1.6 | Subject split, channel standardisation, torch tensors | `src/prepare.py`, `results/data_summary.json` |
| p. 5, 2.1–2.6 | Implement RNNCell, LSTMCell, LSTM, BiLSTM, Attention and HARNet | `src/layers.py`, `src/model.py` |
| p. 6, 3.1–3.3 | 30-epoch training, clipping, curves, best val checkpoint | `src/train.py` |
| p. 6, 4.1–4.3 | One-time test, accuracy, confusion matrix, per-class accuracy | `src/metrics.py`, `src/test_model.py` |
| p. 6, 5.1–5.3 | Per-class examples, mean attention, mean peak attention | `src/test_model.py` |
| pp. 6–7, 6.1–6.6 | Written analysis in blog and analysis.md | `results/analysis.md`, `blog/medium_blog_outline.md` |
| p. 7, 7.1–7.4 | Streamlit UI, blog, LinkedIn, public GitHub | `app/app.py`, `blog/`, `README.md` |
| pp. 8–9 | Three result tables and six figure categories | `results/report_tables_template.md`, `results/README.md` |
