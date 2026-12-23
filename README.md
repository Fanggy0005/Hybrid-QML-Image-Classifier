# Hybrid Quantum-Classical Model for Image Classification (MNIST 4-bit)

This project explores and benchmarks the performance of Quantum Machine Learning (QML) using a **Variational Quantum Classifier (VQC)** against a Classical Machine Learning approach (**Support Vector Machine — SVM**) for binary image classification on the MNIST dataset (digits `0` and `1`). Dimensionality is reduced to 4 bits (4 qubits) using PCA with Qiskit and scikit-learn.

## Tech Stack
- Python 3.11+ (notebook executed on `3.11.9`; dependencies verified compatible with `3.14.4`)
- Qiskit `2.2.3`
- `qiskit-machine-learning` (`>=0.8`) & `qiskit-algorithms` (`>=0.3`)
- Qiskit Aer (`qiskit-aer>=0.17`) & Qiskit IBM Runtime (`qiskit-ibm-runtime>=0.40`)
- `pylatexenc` (required for `vqc_circuit.draw('mpl')` circuit diagrams)
- scikit-learn (`PCA`, `MinMaxScaler`, `SVC`)
- NumPy, Pandas, Matplotlib, Seaborn

## Pipeline Overview
1. **Data Preparation & Reduction:** Loads MNIST (`mnist_784`) from OpenML, filters binary classes (`0` and `1`), applies PCA (`784` → `4` components, retaining `54.85%` of total variance), and scales features to `[0, π]` for quantum encoding.
2. **Quantum Circuit Design:** Constructs a 4-qubit circuit:
   - **Feature Map:** `zz_feature_map(feature_dimension=4, reps=2, entanglement='full')`
   - **Ansatz:** `real_amplitudes(num_qubits=4, reps=3, entanglement='full')` (`16` trainable parameters, total circuit depth `47`)
3. **Model Training & Optimization:**
   - **Quantum VQC:** Uses `COBYLA(maxiter=100)` with `StatevectorSampler` (ideal simulator).
   - **Classical Baseline:** Uses `SVC(kernel='rbf', C=1.0, probability=True)` as a benchmark.
4. **Evaluation & Benchmarking:** Compares Accuracy, Precision, Recall, Macro F1-Score, Training Time, confusion matrices, and a performance bar chart.

## Benchmarking Results (Executed Run)
| Model | Accuracy (%) | Precision | Recall | F1-Score (Macro) | Training Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quantum VQC (Ideal) | 82.0 | 0.82934 | 0.814532 | 0.816401 | 445.585 |
| Classical SVM (RBF) | 100.0 | 1.00000 | 1.000000 | 1.000000 | 0.005 |

While the classical SVM trains in milliseconds and achieves 100% accuracy on the compressed 4-dimensional representation, the Variational Quantum Classifier demonstrates the feasibility of QML on a simulated 4-qubit system, achieving **82.0%** accuracy.

## Setup & Usage

### 1. Clone this repository
```bash
git clone https://github.com/Fanggy0005/Hybrid-QML-Image-Classifier.git
cd Hybrid-QML-Image-Classifier
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
With the virtual environment activated, install all required packages from `requirements.txt`:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** On Windows, if PowerShell blocks `Activate.ps1`, you can skip activation and run `.\.venv\Scripts\python.exe -m pip install --upgrade pip` followed by `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.

### 4. Run the notebook
**Option A: VS Code (recommended)**
1. Open ` 2.Hybrid Quantum-Classical Model for Image Classification (MNIST  4-bit).ipynb` in VS Code (with the **Jupyter** extension installed).
2. Click **Select Kernel** → **Python Environments...** and choose your `.venv` environment.
3. Click **Run All** (or run the cells **in order** from top to bottom).

**Option B: Jupyter in your browser**
*(Note the leading space and double space before `4-bit` in the filename.)*
```bash
pip install jupyter
jupyter notebook " 2.Hybrid Quantum-Classical Model for Image Classification (MNIST  4-bit).ipynb"
```

> **Tip:**
> - **Internet access is required on first run** because Cell 3 downloads `mnist_784` via `fetch_openml` (OpenML caches it locally afterward).
> - **Cell 5 (VQC training) takes ~7.5 minutes** (`445.58s` on the executed run with `train_size=900` and `maxiter=100`). For a quicker test run, lower `train_size` (Cell 3) or `maxiter` (Cell 5).

### 5. Expected output (sanity check)
After running all cells from top to bottom:
- **Cell 2:** `✓ Environment successfully configured for QML vs. Classical SVM Benchmarking!`
- **Cell 3:** `PCA Finished: 784 dimensions -> 4 components`, `Total Retained Variance: 54.85%`, reconstruction plot, and `Balanced Train Set: 900 samples | Test Set: 100 samples`
- **Cell 4:** `Total Qubits: 4`, `Total Trainable Parameters: 16`, `Circuit Depth: 47`, and 4-qubit VQC circuit diagram
- **Cell 5:** VQC and SVM training times (`~445s` for VQC, `~0.005s` for SVM)
- **Cell 6:** Metrics comparison table (`~82.0%` VQC / `100.0%` SVM; exact VQC score may vary slightly), confusion matrices, and performance bar chart

## Troubleshooting
- **`ModuleNotFoundError: No module named 'qiskit_algorithms'` or `'qiskit_ibm_runtime'`**
  Make sure your notebook kernel is set to `.venv` and run `pip install -r requirements.txt` inside that same environment.
- **`MissingOptionalLibraryError: The 'pylatexenc' library is required to use 'MatplotlibDrawer'`**
  Install `pylatexenc` inside `.venv` (`pip install -r requirements.txt` or `pip install pylatexenc`).
- **PowerShell error: `Activate.ps1 cannot be loaded because running scripts is disabled`**
  Use Command Prompt (`.venv\Scripts\activate.bat`), or allow local scripts for the current session with `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` before activating.
- **Wrong kernel / VS Code does not show `.venv`**
  Restart VS Code or reload the window after installing `requirements.txt` (which includes `ipykernel`), then select the `.venv` interpreter.
- **MNIST download fails or hangs in Cell 3**
  Ensure you have an active internet connection so `fetch_openml('mnist_784', version=1)` can reach OpenML (or retry if OpenML is temporarily slow).
