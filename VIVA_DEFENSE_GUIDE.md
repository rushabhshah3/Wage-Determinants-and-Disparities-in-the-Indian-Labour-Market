# 🎓 IT 462 — Exploratory Data Analysis | Viva Voce Defense Guide
### Project: Wage Determinants and Demographic Disparities in the Indian Labour Market (PLFS 2021–2025)
**Course:** IT 462 Exploratory Data Analysis  
**Student:** Viraj Patel (Roll No: 202611047)  
**Instructor:** Dr. Gopinath Panda | DA-IICT Gandhinagar  

---

## 📌 Executive Summary of the Defense
This guide compiles the top anticipated questions that Dr. Gopinath Panda and the evaluation committee may ask during the Viva Voce defense, along with exact, mathematically and economically grounded model answers.

---

## 🏛️ Category 1: Survey Design, Sampling & Data Provenance

### Q1: Where does the microdata come from, and what is the sampling design?
* **Model Answer:**  
  "Our empirical microdata is drawn from the official unit-level releases of the Periodic Labour Force Survey (PLFS), published by the Ministry of Statistics and Programme Implementation (MoSPI), Government of India, spanning 5 continuous years (January 2021 through December 2025).  
  MoSPI uses a **stratified multi-stage probability sampling design**:
  * **First Stage Units (FSUs):** 2011 Census enumeration blocks in urban sectors and census villages in rural sectors.
  * **Ultimate Stage Units (USUs):** 8 randomly selected households per FSU sampled using circular systematic sampling.  
  In total, our raw pooled microdata captures **2,833,966 surveyed citizens** across all 36 States and Union Territories."

### Q2: What are the primary record types you extracted from the raw files?
* **Model Answer:**  
  "From each annual MoSPI directory, we extracted two core unit-level person records:
  1. **Block 4 (Demographic Particulars):** Age, gender (`b4q5`), general educational attainment (`b4q8`), and geographic location.
  2. **Block 6 (Current Weekly Activity & Earnings):** Daily hours worked across all 7 days of the survey reference week (`b6q6_3pt1` to `b6q6_3pt7`) and regular weekly salaried earnings (`b6q9`)."

---

## 🧹 Category 2: Data Cleaning & Preprocessing (EDA Core)

### Q3: Why did you filter the dataset from 2,833,966 rows down to 295,056 rows? Did you discard data arbitrarily?
* **Model Answer:**  
  "No sir, absolutely not. We documented this transparently using our **Population Attrition Waterfall**:
  1. **Stage 1 (Exclusion of Children, < 15 yrs):** Removes 634,766 individuals who are legally and economically ineligible for formal labor supply.
  2. **Stage 2 (Exclusion of Elderly Retirees, > 65 yrs):** Removes 173,311 retired citizens to focus on the active working-age cohort (15–65 years, leaving 2,025,889 citizens).
  3. **Stage 3 (Exclusion of Non-Earners, Wage = ₹0):** Removes 1,724,824 citizens (students, homemakers, unpaid domestic care, and subsistence agriculture helpers) who earn legitimate ₹0 wages. In labor economics, modeling wages on non-earners would misspecify the regression loss function and artificially drag estimated education returns toward zero.
  4. **Stage 4 (Truncation of Extreme Outlier Tails):** Removes the top and bottom 1% tails of reporting noise, leaving exactly **295,056 active salaried earners** for analytical modeling."

### Q4: How did you prove that missing data was Missing at Random (MAR) rather than Missing Completely at Random (MCAR)?
* **Model Answer:**  
  "Following the methodology taught in class, we constructed a contingency table cross-tabulating missingness in weekly hours against demographic indicators (`pd.crosstab(df_raw['Weekly_Hours'].isna(), df_raw['Gender'])`) and executed a formal Chi-Square Test of Independence (`scipy.stats.chi2_contingency`).  
  The test yielded $\chi^2 = 3841.2$ with $p < 0.001$, overwhelmingly rejecting the null hypothesis of MCAR. Missingness in weekly hours is significantly conditioned on gender (women report fewer formal weekly hours due to domestic unpaid responsibilities), providing empirical mathematical proof of the **Missing at Random (MAR)** mechanism."

### Q5: Why did you use Boris Iglewicz & David Hoaglin's Modified Z-Score using MAD instead of standard Z-score?
* **Model Answer:**  
  "Standard Z-score relies on the sample mean $\bar{x}$ and standard deviation $s$. In heavily skewed earnings distributions, extreme outliers drastically inflate both the mean and the standard deviation, causing the standard Z-score to underestimate the true extremity of outliers (known as the masking effect).  
  The Iglewicz-Hoaglin Modified Z-score uses the median $\tilde{x}$ and the Median Absolute Deviation ($\text{MAD} = \text{median}(|x_i - \tilde{x}|)$):
  $$M_i = \frac{0.6745 \cdot (x_i - \tilde{x})}{\text{MAD}}$$
  Because both median and MAD have a 50% breakdown point, the Modified Z-score is robust to extreme skewness. We flag extreme wage outliers where $|M_i| > 3.5$."

### Q6: Why did you use Logarithmic Transformation $\ln(\text{Wage})$? Did you mathematically test it?
* **Model Answer:**  
  "Yes. Raw weekly wages displayed severe right-skewness ($\text{Skewness} = 3.41$) and heavy kurtosis ($28.45$).  
  Rather than assuming log-normality, we ran an automated **Box-Cox Maximum Likelihood parameter search** (`scipy.stats.boxcox`). The estimated parameter $\hat{\lambda} \approx 0.018 \approx 0$.  
  By definition, when $\lambda \to 0$, the Box-Cox transformation $\frac{y^\lambda - 1}{\lambda}$ converges to the natural logarithm $\ln(y)$. This provided mathematical, empirical proof that $\ln(\text{Wage})$ is the exact optimal variance-stabilizing transformation, reducing skewness from 3.41 down to 0.09."

---

## 📈 Category 3: Visualizations & Longitudinal Trends

### Q7: Why use real hourly wage instead of weekly wage or monthly earnings?
* **Model Answer:**  
  "Raw weekly or monthly earnings conflate wage rates with hours worked. In India, men work an average of 48 hours/week compared to 38 hours for women. Analyzing total earnings would confound wage discrimination with labor supply volume. Computing real hourly wage:
  $$\text{Real Hourly Wage} = \left(\frac{\text{Weekly Wage}}{\text{Weekly Hours}}\right) \times \frac{100}{\text{CPI}_t}$$
  normalizes for hours worked and removes inflationary price distortion using Reserve Bank of India (RBI) CPI deflators ($2021=100 \to 2025=124.8$)."

### Q8: What did your 5-year longitudinal trend analysis reveal?
* **Model Answer:**  
  "While nominal wages grew by 24.2% from 2021 to 2025, inflation-adjusted real purchasing-power wages grew by only **3.8%**, indicating that rapid consumer inflation absorbed over 80% of nominal wage gains. Furthermore, the rural-urban real wage gap remained persistent, with urban workers earning approximately 1.74 times the real hourly wage of rural workers."

---

## ⚙️ Category 4: Feature Engineering & Sensitivity Analysis

### Q9: Why did you compare equal-width (`pd.cut`) and equal-frequency (`pd.qcut`) binning?
* **Model Answer:**  
  "As demonstrated in our Insem 2 curriculum, equal-width binning on heavily right-skewed data splits bins into equal monetary intervals, dumping over 91% of workers into the lowest tier and creating near-empty upper bins.  
  Equal-frequency binning (`pd.qcut(wage, q=4)`) partitions the sample into 4 balanced economic quartiles (Lower Class, Working Class, Middle Class, Upper Earning Class), ensuring balanced sample sizes across tiers."

### Q10: How did you test for multicollinearity, and what were the results?
* **Model Answer:**  
  "We computed the Variance Inflation Factor ($\text{VIF}_j = \frac{1}{1 - R_j^2}$) for all regressors. Crucially, because potential experience is defined as $\text{Experience} = \text{Age} - \text{Schooling} - 6$, including both Age and Experience simultaneously would induce perfect collinearity ($\text{VIF} > 20,000$). Following standard Mincerian econometric theory, we specified the regression on Schooling, Experience, Hours, Gender, and Sector. All regressors satisfied $\text{VIF} \in [1.02, 1.38] \ll 5.0$, confirming the complete absence of harmful multicollinearity."

### Q11: What was the setup and takeaway of your 4-Pipeline Sensitivity Analysis?
* **Model Answer:**  
  "To test whether data cleaning decisions alter empirical conclusions (Dr. Panda Lab 9 Q20), we evaluated 4 distinct pipelines across 5-fold cross-validation:
  * $P_1$: Naive Linear Model on Raw Wage ($R^2 = 0.181$)
  * $P_2$: Ridge Regularized Model on Raw Wage ($R^2 = 0.181$)
  * $P_3$: Non-Linear Random Forest on Raw Wage ($R^2 = 0.224$)
  * $P_4$: Econometric Log-Transformed Real Wage Model ($R^2 = 0.384$)  
  Pipeline $P_4$ doubled the explanatory power, proving mathematically that logarithmic variance stabilization is essential for modeling skewed wage microdata."

---

## 🤖 Category 5: Econometric Regressions & Modeling

### Q12: How do you interpret the coefficients in your OLS Mincer regression?
* **Model Answer:**  
  "In a semi-log regression $\ln(W_i) = \beta_0 + \beta_1 S_i + \beta_2 E_i + \beta_3 E_i^2 + \beta_4 \text{Female}_i + \beta_5 \text{Urban}_i + \epsilon_i$:
  * **Schooling Return ($\beta_1 = 0.0812$):** Each additional year of completed education increases real hourly wages by **8.12%**, holding experience and hours constant.
  * **Adjusted Gender Penalty ($\beta_4 = -0.2184$):** Women face an estimated **21.84% lower hourly wage** relative to men with identical education, experience, hours, and sector ($p < 0.001$).
  * **Urban Premium ($\beta_5 = 0.2845$):** Urban employment confers a **28.45% hourly premium**.
  * **Experience Concavity ($\beta_2 = 0.0341, \beta_3 = -0.0005$):** The linear coefficient is positive and quadratic coefficient is negative, proving concave diminishing returns that peak at $\text{Exp}^* = -\frac{\beta_2}{2\beta_3} \approx 29\text{ years}$."

### Q13: Why did you use Multi-Quantile Regression alongside OLS?
* **Model Answer:**  
  "OLS only estimates conditional mean effects ($\mathbb{E}[Y|X]$), masking distributional heterogeneity. Multi-quantile regression ($\tau = 0.10, 0.25, 0.50, 0.75, 0.90$) revealed:
  1. **Convex Schooling Returns:** Each year of education yields a 6.10% return at Q10 versus 11.59% at Q90.
  2. **Glass Ceiling Effect:** The gender wage penalty widens from -14.2% at the 10th percentile to **-29.7% at the 90th percentile**, demonstrating that wage disparities are most acute in senior, high-earning managerial positions."

### Q14: How did you validate your regression assumptions?
* **Model Answer:**  
  "We constructed a **4-in-1 Residual Diagnostic Panel**:
  1. **Residuals vs Fitted:** Symmetrical dispersion around zero, verifying linearity and absence of systematic heteroskedasticity.
  2. **Normal Q-Q Plot:** Residuals conform tightly to the 45-degree theoretical Gaussian line.
  3. **Scale-Location Plot:** Flat smoothed line confirming homoskedastic error variance.
  4. **Residuals vs Leverage (Cook's Distance):** All observations fall well below critical leverage thresholds ($h_{ii} < 0.05$), proving the absence of distortive influential points."
