# Assignment 04 — Human Activity Recognition from Phone Motion Sensors

**Course:** Applied Machine Learning · Fall 2026  
**Assignment deadline in the manual:** 26 November 2026  
**Model target:** custom BiLSTM + temporal attention in PyTorch, six activities

> **Academic-integrity note:** Use this implementation as a learning reference only. The assessed work must reflect your own understanding, reasoning, viva explanation and team-authored communication.

## 1. What the assignment asks you to build

- Load the nine raw inertial signal channels from the official UCI HAR dataset.
- Use the four specified training volunteers `[3, 15, 25, 30]` for validation; keep all official test volunteers separate.
- Convert labels 1–6 to 0–5; standardise each channel using only the training partition's mean and standard deviation.
- Implement a vanilla RNN cell, LSTM cell, LSTM sequence layer, BiLSTM and temporal attention yourself.
- Build `HARNet = BiLSTM → attention → Linear(128, 6)`.
- Train for 30 epochs using Adam (`lr=1e-3`), batch size 64, cross-entropy and gradient clipping at norm 1.0. Save the checkpoint with the lowest validation loss.
- Evaluate the official test partition once; implement accuracy, confusion matrix and per-class accuracy yourself.
- Plot six attention examples, six average attention curves, and each class's mean peak-attention value.
- Build a Streamlit front end, Medium blog, LinkedIn post and public GitHub repository.

## 2. Dataset — important

Use the **Human Activity Recognition Using Smartphones** download from the UCI Machine Learning Repository:

https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

Download the raw archive and extract it under this repository's `data/` directory. If it contains another ZIP (commonly `UCI HAR Dataset.zip`), extract that too. You can run:

```bash
python scripts/extract_nested_zips.py
```

The loader searches recursively for `train/Inertial Signals/` and `test/Inertial Signals/`.

**Do not use the Kaggle copy containing only the 561 engineered features.** The assignment needs the nine 128-step raw signal files from `train/Inertial Signals/` and `test/Inertial Signals/`, together with the `y_*.txt`, `subject_*.txt` and `activity_labels.txt` files.

## 3. Open in VS Code

1. Extract this ZIP file.
2. In VS Code choose **File → Open Folder** and select `har_assignment4_scaffold`.
3. Open the integrated terminal (**Terminal → New Terminal**).
4. Create and activate a virtual environment.

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Windows Command Prompt:

```bat
py -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For GPU training, use a Colab or Kaggle runtime as instructed by the manual, or install the PyTorch build appropriate for your CUDA setup. The ZIP does not bundle the dataset or a trained checkpoint.

## 4. Run order

Run commands from the repository root (the folder containing `README.md`).

```bash
python scripts/check_environment.py
python -m src.load_data
python -m src.plot_windows
```

The first two project commands check the extracted data and create:

- `results/example_windows.png`

Then implement Task 1 in `src/prepare.py` and continue in the assignment order:

```bash
python -m src.prepare
python -m src.model
python -m unittest discover -s tests -v
python -m src.train
python -m src.test_model
streamlit run app/app.py
```

Run `python -m src.prepare`, `python -m unittest discover -s tests -v`,
`python -m src.train` and `python -m src.test_model` in that order. Training may take longer on CPU.

## 5. Required architecture checks

The manual specifies `D=9`, `H=64`, `T=128`, and six output classes. Check these values in your implementation:

| Component | Expected output shape for batch size B |
|---|---|
| Input | `(B, 128, 9)` |
| One LSTM direction | `(B, 128, 64)` |
| BiLSTM | `(B, 128, 128)` |
| Attention context | `(B, 128)` |
| Attention weights | `(B, 128)` |
| Classifier logits | `(B, 6)` |

Expected trainable parameter count: **46,982**. Work it out using your implemented parameter shapes and show the arithmetic in your report. A freshly initialised six-class classifier/network should have a cross-entropy loss near `log(6) ≈ 1.79` (not an exact deterministic requirement for every random batch). Attention values must be positive and sum to one across the 128 time steps for each example.

The assignment's reference implementation reports roughly 90–93% test accuracy. Treat that as a debugging range, not a value to copy into your report. Your measured result must come from your own run.

## 6. File map — every task represented

| Assignment task | Files |
|---|---|
| Task 1: load, plot, split, standardise | `src/load_data.py`, `src/plot_windows.py`, `src/prepare.py` |
| Task 2: custom cells, BiLSTM, attention, HARNet | `src/layers.py`, `src/model.py`, `tests/test_shapes.py` |
| Task 3: training and validation checkpoint | `src/train.py` |
| Task 4: test metrics and confusion matrix | `src/metrics.py`, `src/test_model.py` |
| Task 5: attention visualisation | `src/test_model.py` |
| Task 6: written analysis | `results/analysis.md` |
| Task 7: front end and communication | `app/app.py`, `blog/medium_blog_outline.md`, `blog/linkedin_post_template.md` |
| Required report tables/figures | `results/report_tables_template.md`, `results/README.md` |

## 7. Critical correctness rules

- Do not use `torch.nn.RNN`, `torch.nn.LSTM`, `torch.nn.GRU`, their cell variants, `torch.nn.MultiheadAttention`, scaled-dot-product attention, scikit-learn, Keras or TensorFlow. The assignment explicitly disallows them.
- Use the exact validation volunteer IDs `[3, 15, 25, 30]`.
- Calculate standardisation statistics from the training volunteers only; reuse them unchanged for validation, test and uploaded front-end data.
- For BiLSTM, reverse the input for the backward pass and reverse that branch's sequence outputs back before concatenation.
- Clip gradients after `loss.backward()` and before `optimizer.step()`.
- Choose the checkpoint using validation loss. Do not use the test data to select epochs or tune the network.
- The test confusion matrix must sum to 2,947; each row should match the test support for that activity.

## 8. Results and submission checklist

- [ ] Raw UCI dataset extracted locally under `data/` (not committed to GitHub).
- [ ] Shapes and activity counts checked against the manual.
- [ ] Training/validation/test volunteers are disjoint.
- [ ] Training-only means/stds recorded for all nine channels.
- [ ] Custom recurrent layers pass shape and attention-normalisation checks.
- [ ] Trainable parameter count equals 46,982.
- [ ] Training/validation curves and best-validation checkpoint saved.
- [ ] Test metrics, full confusion matrix and six per-class accuracies saved.
- [ ] Six correct-example attention plots and six average attention curves saved.
- [ ] Mean of max attention per activity reported.
- [ ] All six Task 6 questions answered in `results/analysis.md` and the blog.
- [ ] Streamlit interface supports selecting a test window or uploading a 128×9 CSV; shows signals, six probabilities and attention weights.
- [ ] README includes a front-end screenshot.
- [ ] Medium blog is 800–1500 words and includes at least two figures.
- [ ] LinkedIn post links the blog and public repository.
- [ ] Both group members make meaningful commits to the public GitHub repository.

## 9. Measured result

The completed run reached **89.99% test accuracy**. The lowest validation loss occurred at
epoch 19, and the final checkpoint is `results/best_model.pt`. All required figures and JSON
metrics are generated in `results/`.

### Front-end screenshot

![Streamlit human activity recognition dashboard](results/frontend_screenshot.png)

## 10. Team and Git workflow

The manual requires groups of exactly two members and meaningful commits from both. Agree on ownership of modules, review each other's gate equations and tests, and make commits from each member's own Git identity. Do not share one person's credentials or create artificial commits.
