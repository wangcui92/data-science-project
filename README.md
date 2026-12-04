# First-Order Delivery Experience and 180-Day Repeat Purchasing in Brazil

**Course**: CISC7204 Data Science and Data Visualization (Class B · Team 05 · Pair 13)  
**Author / Contributor**: WANG CUI (`MC64143`) — Data Acquisition, Provenance & Dictionary Lead; Empirical Slides 9–14 Co-Author; Public Forum Q&A Author; Team Scribe  
**Project Status**: Completed (December 2026)  
**Technical Demo Video (≤ 5 min)**: [Watch on YouTube](https://youtu.be/qYd0W9C7bNk)

---

## 1. Research Problem & Question

Acquiring new e-commerce customers is expensive, making retention a central business question. Using a strictly leakage-free landmark design, this study asks:

> **Among Olist customers who had no other observed eligible purchase within 14 days after their first delivered order, to what extent do first-order delivery duration, delivery lateness, voucher payment share, and review scores (all available by Day 14) predict whether the customer makes another purchase within the next 180 days, after controlling for basic order and geographic characteristics?**

Here, **180-day non-repurchase** (`1 - repeat`) is defined explicitly as an operational inactivity proxy rather than observed permanent churn, and **voucher payment share** (`voucher_payment / total_payment`) is treated strictly as a payment composition measure rather than a verified promotional discount rate.

---

## 2. Dataset Source & Usage Permissions

- **Primary Dataset**: [Brazilian E-Commerce Public Dataset by Olist (Kaggle)](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)  
  - **Scope**: 99,441 raw orders placed across Brazil (2016–2018) across 9 relational CSV files (`orders`, `customers`, `order_items`, `order_payments`, `order_reviews`, `products`, `sellers`, `geolocation`, and `product_category_name_translation`).
  - **Permissions**: Publicly released by Olist on Kaggle under **CC BY-NC-SA 4.0** for non-commercial academic and analytical use. No private customer PII, passwords, or restricted files are stored in this repository.
- **Secondary Reference Dataset (Analyzed Separately, Never Pooled)**: [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (`DOI: 10.24432/C5CG6D`, **CC BY 4.0**; 1,067,371 UK transaction lines, 2009–2011).

---

## 3. Methods & Tools Used

- **Tools**: Python 3.10+, `pandas`, `NumPy`, `scikit-learn` (seed `42`), `matplotlib`, `seaborn`, and `JupyterLab`.
- **Data Engineering & Leakage Prevention**:
  - Pre-aggregated item, payment, and review tables at order granularity and linked repeat buyers via `customer_unique_id` (not per-order `customer_id`).
  - Computed exact-second `delivery_duration_days` and `delivery_delay_days`, reconciled 6 `is_delayed` boundary mismatches, and enforced a post-delivery Day-14 landmark with a conservative `31 August 2018` observation endpoint.
  - All imputation, scaling, and encoding were fitted inside training-only pipelines on chronological splits (`31,186` train / `7,690` validation / `9,718` held-out test).
- **Models & Evaluation Under Severe Class Imbalance (1.58% Repeat Rate)**:
  - Compared a constant-prevalence `DummyClassifier`, a **Control-Only Logistic Regression**, an **Augmented Logistic Regression** (+ Day-14 experience variables), and a **Random Forest**.
  - Evaluated via **Average Precision (PR-AP)**, **ROC-AUC**, **Brier score**, **95% Wilson confidence intervals**, **300-resample time-block bootstrap intervals**, and **decile probability calibration**, plus sensitivity checks (90-day horizon, review-free model, and `17 October 2018` cutoff).

---

## 4. Key Findings & Limitations

### Key Findings
1. **Low Baseline Repeat Rate**: Across `96,470` valid delivered orders (`93,350` unique customers), the frozen landmark cohort comprises **`48,594` eligible customers** with **`769` repeat purchasers (`1.58%`, 95% Wilson CI `[1.48%, 1.70%]`)**.
2. **Overlapping Subgroup Intervals**: Subgroup repeat rates across delayed vs. on-time delivery (`n = 2,875` vs. `45,719`), voucher payment share (`n = 2,020` vs. `46,574`), and review scores (`n = 4,111` to `27,907`) exhibit heavily overlapping 95% Wilson intervals.
3. **Negligible Incremental Predictive Value**: On the held-out test set (`n = 9,718`; `144` repeat buyers, `1.48%` prevalence):
   - Dummy baseline AP = **`0.0148`**
   - Control-only Logistic AP = **`0.0199`**
   - Augmented Logistic AP = **`0.0201`** (incremental gain **`+0.0002`**, 95% time-block bootstrap CI **`[-0.0006, 0.0012]`** crossing zero)
   - Random Forest AP = **`0.0182`**
   - Sensitivity checks confirm robustness: removing reviews gives AP **`0.0206`**; a 90-day window gives AP **`0.0115`**.

### Selected Visualizations

![Overall 180-Day Repeat Rate with 95% Wilson CI](images/fig_16_1_overall_wilson.png)

![Subgroup Repeat Rates by First-Order Delay and Voucher Use](images/fig_delay_voucher_wilson.png)

![Held-Out Test Average Precision and Sensitivity Checks](images/fig_frozen_ap_and_sensitivity.png)

### Key Limitation
- **Late-2018 Under-Coverage & Unobserved Off-Platform Activity**: Enforcing a complete 180-day follow-up window before `31 August 2018` systematically excludes `44,756` (`48%`) of unique delivered customers—concentrated after March 2018—to prevent right-censoring bias. Furthermore, purchases outside Olist are invisible, so 180-day non-repurchase cannot be equated with permanent customer attrition.

---

## 5. Instructions for Running the Analysis

1. **Clone this repository** and install dependencies:
   ```bash
   git clone https://github.com/wangcui92/data-science-project.git
   cd data-science-project
   pip install -r requirements.txt
   ```
2. **Download the public Olist dataset** from [Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) and place the 9 unmodified CSV files inside a local `olist_ecommerce/` directory (kept read-only).
3. **Run the automated cleaning & feature-engineering pipeline**:
   ```bash
   python data_cleaning_pipeline.py
   ```
   Or explore interactively via JupyterLab:
   ```bash
   jupyter lab 01_data_cleaning_and_preprocessing.ipynb
   ```
4. **Consult [`DATA_DICTIONARY.md`](./DATA_DICTIONARY.md)** for full feature definitions, data types, and audit reconciliation notes.
