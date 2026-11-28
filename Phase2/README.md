# ML 402331 — IoT Machine Learning Project (Phase 2)

**Student:** Abdallah Ayyad (`2310216`)  
**Course:** ML 402331 (Fall 2026/2027) — American University of Madaba (AUM)  
**Instructor:** Dr. Mohd Taha  
**Project Idea:** Idea #1 — Smart Room Occupancy (Software-Only Track)  
**GitHub Repository:** https://github.com/abdallahayyad0505-cmd/MACHINE-LEARNING-COURSE-PROJECT

## Files in the Phase 2 Folder
* `ML402331_Phase2_Progress_Report.pdf` — 3-page Phase 2 progress report covering data, stream simulator, preprocessing, baseline models, Ridge vs. Lasso, 5-fold cross-validation, contribution table, and AI disclosure.
* `Phase2_Baseline_Models.ipynb` — Google Colab notebook for cleaning, EDA plots, Logistic Regression, Ridge vs. Lasso, and 5-fold cross-validation.
* `phase2_baseline_models.py` — Plain Python script version of the notebook.
* `stream_simulator.py` — Python script that replays `room_occupancy_phase2.csv` row-by-row as a live sensor stream and saves readings to `live_stream_log.csv`.
* `room_occupancy_phase2.csv` — 5,500-row labeled sensor dataset (`Temperature`, `Humidity`, `Light`, `CO2`, `People_Count`, `Occupancy`).

## How to Run
1. **Run the live stream simulator (local Python 3):**
   ```bash
   python3 stream_simulator.py
   ```
   This prints 20 live sensor readings and logs them to `live_stream_log.csv` (edit `MAX_ROWS = None` to replay all 5,500 rows).
2. **Run the ML notebook (Google Colab):**
   Upload `Phase2_Baseline_Models.ipynb` and `room_occupancy_phase2.csv` to Google Colab, then click **Runtime -> Run all**.

## Phase 2 Key Results
* **Cleaned Dataset:** 5,450 rows (5,500 raw rows minus 25 duplicates and 25 missing-value rows)
* **Baseline Logistic Regression (Occupancy):** 96.79% test accuracy, 0.9728 F1-score, 96.62% 5-fold CV accuracy
* **Ridge vs. Lasso (People_Count):** Linear R² = 0.8974, Ridge (alpha=10) R² = 0.8974, Lasso (alpha=0.1) R² = 0.8957

## AI Disclosure
AI was used to help organize the code, generate the extended sensor dataset matching the UCI Occupancy Detection feature schema, and format the progress report. Every line of code and result has been reviewed and understood.
