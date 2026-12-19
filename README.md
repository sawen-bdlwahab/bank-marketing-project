# Bank Marketing Analysis

A Probability and Statistics group project: a statistical study of the **UCI Bank Marketing dataset**.
A Portuguese bank phoned 45,211 clients to sell a term deposit. Only 11.70% subscribed. The project asks
who subscribed and what is associated with subscribing, using descriptive statistics, probability,
inferential statistics, data visualisation and an interactive GUI.

## Team

| Member | GitHub |
|---|---|
| Sawen | [sawen-bdlwahab](https://github.com/sawen-bdlwahab) |
| Hawkar | [hawkarfeng1131-cell](https://github.com/hawkarfeng1131-cell) |
| Muhammad | [muhammadfeng1042-hash](https://github.com/muhammadfeng1042-hash) |

## Repository structure

| Required item | File in this repository |
|---|---|
| README | `README.md` |
| Requirements | `requirements.txt` |
| Dataset | `data/bank-full.csv` (and `data/bank-names.txt`, a description of every column) |
| Analysis notebook | `Bank_Marketing_Analysis.ipynb` |
| GUI | `app.py` (with `run_app.bat` and `.streamlit/config.toml`) |
| Report PDF | `Bank_Marketing_Report.pdf` (and the Word version `Bank_Marketing_Report.docx`) |

Also included:

- `Bank_Marketing_Seminar.pptx`: seminar slides with speaker notes
- `Hawkar_Sawen_Mohammed.py`: script version of the main analysis
- `SETUP_GUIDE.md`: step-by-step setup and run guide, with fixes for common errors

Running the notebook creates two folders: `figures/` (the charts as PNG files) and `results/` (the key numbers).

## How to run

You need Python 3.9 or newer. On Windows, tick **"Add python.exe to PATH"** when you install it.

Get the code with `git clone https://github.com/sawen-bdlwahab/bank-marketing-project.git`, or on GitHub
click **Code → Download ZIP** and extract it. Then open a terminal in the project folder:

```
python -m pip install -r requirements.txt
```

**GUI:** on Windows, double-click `run_app.bat`. Or run:

```
python -m streamlit run app.py
```

**Notebook:**

```
python -m notebook Bank_Marketing_Analysis.ipynb
```

Or open it in PyCharm or VS Code and choose *Run All*. On Mac or Linux, use `python3` instead of `python`.
See `SETUP_GUIDE.md` for more detail.

## The GUI

| Tab | What it does |
|---|---|
| Data Explorer | Size of the data, subscription rate, rows, summaries, missing and 'unknown' values |
| Descriptive & Visuals | Descriptive statistics for any numeric variable; histogram, box plot, bar chart, scatter plot and heatmap |
| Histograms | Any numeric variable with adjustable bins, a yes-vs-no comparison, mean and median lines, a Normal curve and a frequency table |
| Probability Calculator | Basic, joint and conditional probability; Binomial and Normal calculations |
| Hypothesis Testing Lab | One-sample t, independent t, ANOVA, chi-square and correlation tests |

The sidebar filters (remove 'unknown' values or outliers) apply to every tab.

## Development history

The work was built on feature branches and merged into `main` through pull requests:

| Branch | Content |
|---|---|
| `feature/eda-descriptive` | Dataset, dataset exploration and descriptive statistics |
| `feature/probability-inferential` | Probability, inferential statistics, the five charts, final analysis and the script |
| `feature/gui-app` | The Streamlit GUI, its Windows launcher and the Histograms tab |
| `feature/report-docs` | Report (PDF and Word), seminar slides, this README and the setup guide |

Releases:

- **v1.0-notebook**: the core statistical notebook
- **v2.0-gui**: the interactive GUI

## Main findings

- Only **11.70%** of clients subscribed (95% confidence interval from a sample of 1,000: 10.64% to 14.76%).
- Call duration has the strongest link with subscription (median 426 s for subscribers against 164 s), but it
  is only known after the call.
- Students, retired clients and clients aged 60 or over subscribe far more often than average.
- The subscription rate falls from 14.6% after one call to 3.9% after eleven or more calls.

## Dataset

Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5K306 (licensed under CC BY 4.0).
