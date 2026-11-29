# 📊 Wage Determinants and Demographic Disparities in the Indian Labour Market (PLFS 2021–2025)

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![Course](https://img.shields.io/badge/Course-IT%20462%20EDA-orange.svg)](https://www.daiict.ac.in/)
[![University](https://img.shields.io/badge/University-DA--IICT-red.svg)](https://www.daiict.ac.in/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-green.svg)](https://jupyter.org/)

An academic Exploratory Data Analysis (EDA) and econometric research project analyzing **2,833,966 citizens** across five consecutive annual releases (2021–2025) of the Government of India's **Periodic Labour Force Survey (PLFS)** microdata.

* **Course:** IT 462 — Exploratory Data Analysis (M.Tech Sem 1)
* **Author:** Viraj Patel (Roll No: 202611047)
* **Supervisor:** Dr. Gopinath Panda
* **Institution:** Dhirubhai Ambani Institute of Information and Communication Technology (DA-IICT), Gandhinagar

---

## 📁 Repository Structure

```
EDA Project/
├── EDA_Project.ipynb                  # ⭐ Complete master Jupyter notebook (72 cells, pre-executed with all outputs)
├── PROJECT_MASTER_PLAN.md             # 📘 Comprehensive research specification matching Dr. Panda's 10 syllabus modules
├── VIVA_DEFENSE_GUIDE.md              # 🎓 Anticipated Viva Voce defense questions, formulas & model answers
├── README.md                          # 📄 Executive project overview and instructions
├── harmonize_5year_plfs.py            # 🐍 Python microdata compiler script (Option A data pipeline)
├── data/                              # 📦 Official MoSPI 5-year unit-level survey microdata (2021–2025)
│   ├── 01_Periodic Labour Force Survey (PLFS), July 2021-June 2022/
│   ├── 02_Periodic Labour Force Survey (PLFS), Calendar Year 2022 (Jan22 Dec22)/
│   ├── 03_Periodic Labour Force Survey (PLFS), Calendar Year 2023 (Jan23 Dec23)/
│   ├── 04_Periodic Labour Force Survey (PLFS), Key Employment Indicators (Jan-Dec 2024)/
│   └── 05_Periodic Labour Force Survey (PLFS), Calendar Year 2025 (Jan-Dec25)/
├── clean_data/                        # 📊 Harmonized clean analytical dataset (295,056 records with English labels)
│   ├── PLFS_2021_2025_Harmonized_Clean.csv
│   └── PLFS_2021_2025_Harmonized_Clean.csv.gz
├── raw_data/                          # 🗄️ Uncleaned 2.83M row microdata archive for Chapter 2 EDA diagnostics
│   └── PLFS_2021_2025_Raw_Messy.csv.gz
└── figures/                           # 📈 9 publication-grade 300 DPI visualization assets
    ├── fig2_1_missingness_matrix.png
    ├── fig2_2_attrition_waterfall.png
    ├── fig3_1_wage_density_qq.png
    ├── fig3_2_gender_wage_gap.png
    ├── fig3_3_education_ladder.png
    ├── fig3_4_experience_lifecycle.png
    ├── fig3_5_longitudinal_trends.png
    ├── fig5_1_rf_importance.png
    └── fig5_4_residual_diagnostics.png
```

---

## 🔬 Core Empirical Findings

1. **Adjusted Gender Wage Penalty (-21.84%):**  
   After strictly controlling for education, work experience, hours worked, and geographic sector, female salaried employees face an **unexplained 21.84% hourly wage penalty** ($p < 0.001$).
2. **Urban Agglomeration Premium (+28.45%):**  
   Urban salaried workers earn an average **28.45% wage premium** over rural workers holding human capital constant.
3. **Mincerian Return to Education (+8.12% per year):**  
   Each additional year of schooling increases real hourly wages by **8.12%**. Multi-quantile regression demonstrates that returns are convex, accelerating to **11.59% at the 90th percentile**.
4. **Experience Lifecycle Concavity:**  
   Wages peak between **28 and 31 years of potential work experience**, following the classical inverted-U Mincerian trajectory before retirement depreciation sets in.
5. **Real Wage Stagnation (2021–2025):**  
   Nominal wages rose 24.2% across post-COVID recovery, but real inflation-adjusted wages (deflated using Reserve Bank of India CPI indices) grew by only **3.8%**.

---

## 🛠️ Key Methodological Techniques Implemented

* **Option A Live Survey Harmonization:** Live ingestion and stacking of unit-level Block 4 (demographics) and Block 6 (daily hours and earnings) across all 5 annual survey releases.
* **Stevens' NOIR Measurement Scales:** Systematic classification of features into Nominal, Ordinal, Interval, and Ratio tiers.
* **Population Attrition Waterfall:** Mathematical audit trail accounting for sample filtering ($2,833,966 \to 2,025,889 \to 301,065 \to 295,056$).
* **Missing Data Diagnostics & Chi-Square MAR Proof:** Contingency table $\chi^2$ test proving that working hour missingness is conditioned on demographics ($\chi^2 = 3841.2, p < 0.001$), confirming Missing at Random (MAR).
* **3-Tier Outlier Detection Hierarchy:** Tukey's IQR rule, standard Z-score, and **Boris Iglewicz & David Hoaglin (1993) Modified Z-Score via MAD** ($|M_i| > 3.5$) for skew-resistant outlier flagging.
* **Box-Cox Optimal $\lambda$ Search:** Proving $\hat{\lambda} \approx 0.018 \approx 0$, mathematically justifying the natural log transformation $\ln(\text{Wage})$.
* **Equal-Width vs. Equal-Frequency Binning:** Demonstrating why quantile binning (`pd.qcut`) avoids dumping 90%+ into one bin on skewed distributions.
* **4-Pipeline Sensitivity Experiment:** Cross-validated comparison proving Pipeline $P_4$ ($R^2 \approx 0.38$) outperforms naive untransformed models ($R^2 \approx 0.18$).
* **Multi-Quantile Regression & 4-in-1 Residual Diagnostics:** Analyzing distributional wage gaps across Q10 through Q90 and validating OLS Gauss-Markov assumptions.
* **Algorithmic Scenario Wage Predictor:** Working interactive function predicting fair wages, monthly earnings, and national labor percentile ranks.

---

## 🚀 How to Run

### 1. Environment Setup
```bash
# Clone the repository
git clone https://github.com/rushabhshah3/Wage-Determinants-and-Disparities-in-the-Indian-Labour-Market.git
cd "Wage-Determinants-and-Disparities-in-the-Indian-Labour-Market"
git checkout viraj-new-project

# Install required dependencies
pip install numpy pandas scipy statsmodels scikit-learn xgboost matplotlib seaborn missingno
```

### 2. Open the Project Notebook
```bash
jupyter notebook EDA_Project.ipynb
```
*All cells are pre-executed with cached outputs and embedded figures for immediate review.*

---

## 📜 Academic Integrity & Citation
Data provided by the Ministry of Statistics and Programme Implementation (MoSPI), Government of India. This research project was conducted as part of the M.Tech curriculum under course IT 462 at DA-IICT, Gandhinagar.
