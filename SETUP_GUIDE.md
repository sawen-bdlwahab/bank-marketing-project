# Setup and Run Guide

How to set up and run the Bank Marketing Analysis code on your own laptop.

---

## 1. One-time setup

1. **Install Python** (skip if you already have it)
   - Download it from https://www.python.org/downloads/
   - On the first install screen, **tick "Add python.exe to PATH"**, then click *Install Now*.

2. **Unzip the project**
   - Right-click `Bank_Marketing_Project.zip` → *Extract All*.
   - Don't run anything from inside the zip without extracting it first.

3. **Open a terminal in the project folder**
   - Open the `Bank_Marketing_Project` folder.
   - Click the address bar at the top, type `powershell` and press Enter.

4. **Install the libraries** (only once)

   ```
   python -m pip install -r requirements.txt
   ```

---

## 2. Run the GUI

**Easiest:** double-click **`run_app.bat`**. The app opens in your browser.

**Or** from the terminal:

```
python -m streamlit run app.py
```

To stop it, close the terminal window or press **Ctrl + C**.

---

## 3. Run the notebook

Use any one of these:

- **PyCharm:** *File → Open* the project folder → open `Bank_Marketing_Analysis.ipynb` → **Run All**.
  If PyCharm offers to install the requirements, accept.
- **VS Code:** install the *Python* and *Jupyter* extensions → open the folder → open the `.ipynb` → pick the Python kernel → **Run All**.
- **Jupyter in the browser:**

  ```
  python -m notebook Bank_Marketing_Analysis.ipynb
  ```

When the notebook finishes, it creates the `figures/` and `results/` folders automatically.

---

## 4. Run the script version (optional)

```
python Hawkar_Sawen_Mohammed.py
```

It prints all the results in the terminal and saves 5 charts into `figures/`.

---

## If something goes wrong

| Error | Fix |
|---|---|
| `python is not recognized` | Reinstall Python with **"Add to PATH"** ticked, or type `py` instead of `python` |
| `streamlit is not recognized` | Use `python -m streamlit run app.py` instead of just `streamlit` |
| `ModuleNotFoundError: No module named ...` | Run `python -m pip install -r requirements.txt` again |
| `FileNotFoundError: data/bank-full.csv` | The terminal is not in the project folder, or the zip was not extracted. Do steps 2 and 3 again |
| `Port 8501 is already in use` | The app is already running in another window. Close it, or run `python -m streamlit run app.py --server.port 8502` |

---

## Mac users

Same steps, but:

- use `python3` instead of `python`
- run the app with `python3 -m streamlit run app.py`
- `run_app.bat` is Windows-only, so use the terminal command instead
