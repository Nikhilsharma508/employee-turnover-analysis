<h1 align="center">Before They Leave, like your Ex 🚶‍♂️📉</h1>

# Churnlens: Employee Turnover Analysis
### Uncovering Why Employees Leave — Before They Walk Out the Door

---

## Table of Contents
1. [The Business Problem](#1-the-business-problem)
2. [Dataset Overview](#2-dataset-overview)
3. [Project Architecture](#3-project-architecture)
4. [Data Cleaning & Quality Assurance](#4-data-cleaning--quality-assurance)
5. [Exploratory Data Analysis](#5-exploratory-data-analysis)
6. [Unsupervised Clustering — Finding the Hidden Groups](#6-unsupervised-clustering--finding-the-hidden-groups)
7. [Feature Importance — What Really Drives Turnover](#7-feature-importance--what-really-drives-turnover)
8. [Key Findings & Business Recommendations](#8-key-findings--business-recommendations)
9. [Tech Stack](#9-tech-stack)
10. [How to Run](#10-how-to-run)
11. [Quality Assurance Plan](#11-quality-assurance-plan)

---

## 1. The Business Problem

Losing an employee costs a company anywhere from **50% to 200% of that employee's annual salary** — and that is before accounting for lost institutional knowledge, disrupted team dynamics, and the months it takes a replacement to reach full productivity. In an economy where talent is the primary competitive differentiator, understanding *why* people leave is not a nice-to-have exercise; it is a boardroom-level strategic imperative.

This project treats employee attrition as a data problem. Instead of relying on exit interview anecdotes or gut-feel management instincts, it tries to apply **unsupervised machine learning and statistical regression** to a real-world HR dataset, surfacing the behavioral and structural patterns that predict whether an employee is on their way out the door.

The central questions driving this analysis:
- Who is actually leaving, and what do they have in common?
- Which factors — satisfaction, workload, compensation, tenure — carry the most predictive weight?
- Are there distinct *types* of at-risk employees that require different retention interventions?

---

## 2. Dataset Overview

**File:** `employee_life.csv`  
**Records:** 9,540 employees | **Features:** 11 columns (post-cleaning)

| Feature | Type | Description |
|---|---|---|
| `Department` | Categorical | Employee's department (10 unique values; Sales is largest) |
| `Promoted` | Binary | Received a promotion in the last 5 years (3% of workforce) |
| `Review` | Float [0–1] | Performance review score (mean: 0.65) |
| `Projects` | Integer | Number of projects worked on (range: 2–5) |
| `Salary` | Ordinal (encoded) | Compensation tier: 1=Low, 2=Medium, 3=High |
| `Tenure` | Integer | Years at the company (range: 2–12, median: 7) |
| `Satisfaction` | Float [0–1] | Self-reported satisfaction score (mean: 0.50) |
| `Bonus` | Binary | Received a bonus (21% of workforce) |
| `Avg_Hrs_Month` | Float | Average hours worked per month (mean: 184.7) |
| `Left` | Binary | **Target variable** — 1 if the employee left (29.2% attrition rate) |

**At a glance:** Nearly 1-in-3 employees in this dataset left the company. The majority earn a medium salary, work about 3 projects, and have been around for 7 years. Only 3% received a promotion in the last 5 years — a telling statistic that will resurface.

---

## 3. Project Architecture

The analysis follows a four-stage pipeline, each building on the previous:

```
Raw CSV
   │
   ▼
Stage 1: Data Cleaning
  ├── Handle missing values
  ├── Encode categorical features
  └── Detect & remove outliers (Z-score)
   │
   ▼
Stage 2: Exploratory Data Analysis (EDA)
  ├── Univariate distributions
  ├── Department-level breakdowns
  └── Correlation heatmap
   │
   ▼
Stage 3: Unsupervised Clustering (K-Means)
  ├── Feature scaling (StandardScaler)
  ├── Optimal k selection (Elbow + Silhouette)
  └── Cluster profiling & labeling
   │
   ▼
Stage 4: Feature Importance
  ├── Linear Regression (continuous target proxy)
  └── Logistic Regression (binary Left/Stayed)
```

---

## 4. Data Cleaning & Quality Assurance

Good analysis begins with honest data. Before a single visualization was drawn, the dataset went through a structured cleaning pipeline.

### 4.1 Missing Values
The raw dataset contained missing values across several columns. These were imputed using **median imputation** for numerical features and **mode imputation** for categorical ones — a conservative choice that preserves distributional shape without introducing artificial extremes.

### 4.2 Encoding
The `Department` and `Salary` columns arrived as strings. `Salary` was ordinally encoded (Low → 1, Medium → 2, High → 3), preserving the natural hierarchy. `Department` was retained as a categorical for groupby analyses.

### 4.3 Outlier Detection — The Boxplot Check

Three continuous features — `Review`, `Tenure`, and `Avg_Hrs_Month` — were flagged for outlier analysis using **Z-score thresholding (|Z| > 3)**. The box plots below confirmed the presence of extreme values at the tails.

![Outlier Detection — Boxplots for Review, Tenure, and Avg Hrs/Month](images/outlier_boxplot.png)

*Extreme outliers were removed to prevent them from distorting cluster centroids and regression coefficients downstream.*

### 4.4 Final Dataset Shape
After cleaning, the working dataset (`copy`) retained **9,540 records** with standardized column names and no missing values — a clean foundation for analysis.

---

## 5. Exploratory Data Analysis

With the data in good shape, the investigation turned to understanding its structure and patterns. This section covers the five key analytical lenses applied.

### 5.1 Feature Distributions

The distribution of every continuous feature tells a story about the workforce's composition.

![Feature Distributions — Numerical Features](images/feature_distributions.png)

Notable observations:
- **Satisfaction** is roughly bell-shaped around 0.5, with a concerning left tail of deeply dissatisfied employees.
- **Review** scores cluster between 0.55 and 0.75 — a relatively tight band suggesting most employees are performing in a similar range.
- **Avg_Hrs_Month** centers near 185 hours with modest variance — but the right tail matters.

### 5.2 Binary Feature Analysis: Promotions, Bonuses & Turnover

![Binary Feature Counts — Promotions, Bonus, Left](images/binary_feature_counts.png)

The imbalance here is stark. Barely 3% of employees were promoted, and only ~21% received a bonus. The 29.2% turnover rate means roughly **1 in 3 employees left the company**. When recognition is this scarce, is it surprising that nearly a third of the workforce chose to leave?

### 5.3 Turnover by Department

Not all departments bleed talent at the same rate. Understanding which teams are disproportionately affected allows targeted intervention.

![Turnover Count and Rate by Department](images/turnover_by_department.png)

Sales has the highest *volume* of departures — unsurprising given it is the largest department. But looking at the turnover *rate* (departures as a percentage of department headcount) reveals a different picture: smaller departments can have outsized attrition rates that aggregate counts mask.

### 5.4 Job Conditions by Department

![Job Conditions — Projects and Hours by Department](images/job_conditions_by_dept.png)

Average projects and monthly hours vary across departments but remain within a relatively narrow band. This suggests workload alone is unlikely to explain the variance in turnover rates — which makes the softer signals (satisfaction, review, recognition) more important.

### 5.5 Behavior, Tenure & Performance by Department

![Behavior by Department — Review, Tenure, Satisfaction, Left Rate](images/behavior_by_dept.png)

Departments with lower average satisfaction scores tend to show higher turnover rates. Tenure also varies meaningfully — some departments are staffed predominantly by long-tenured employees, others by relatively new joiners, suggesting different retention dynamics.

### 5.6 Recognition Gap by Department

![Promotions and Bonuses by Department](images/promotions_bonus_by_dept.png)

The promotion and bonus distribution across departments is telling. Some departments receive dramatically fewer rewards than others despite similar (or better) performance review scores. This recognition gap is likely a meaningful contributor to dissatisfaction.

### 5.7 Correlation Analysis

Before clustering, a correlation heatmap provides a holistic view of feature relationships.

![Correlation Heatmap](images/correlation_heatmap.png)

Key takeaways:
- **Satisfaction** has a moderate **negative** correlation with `Left` — lower satisfaction, higher likelihood of departure.
- **Review** has a mild negative correlation with `Left` — interestingly, higher performers are somewhat less likely to leave.
- **Tenure** shows a slight negative correlation with leaving — longer-tenured employees are marginally more stable.
- Most features are relatively independent of each other, which is desirable for a clean clustering analysis.

The pairplot confirms these relationships visually, with `Left` coloring used to distinguish who stayed from who departed:

![Pairplot with Left Coloring](images/pairplot_correlations.png)

---

## 6. Unsupervised Clustering — Finding the Hidden Groups

The central methodological contribution of this project is the application of **K-Means clustering** to segment employees into behaviorally distinct groups. The insight being pursued: employees who leave are not a monolithic group. Different people leave for different reasons — and interventions that work for one archetype may be useless (or even counterproductive) for another.

### 6.1 Feature Selection for Clustering

The clustering features were chosen to capture the dimensions most theoretically linked to turnover:

- `Satisfaction` — emotional connection to the job
- `Review` — objective performance signal
- `Avg_Hrs_Month` — workload indicator
- `Tenure` — organizational embeddedness

All features were **standardized using `StandardScaler`** before clustering to prevent high-magnitude features (like `Avg_Hrs_Month`) from dominating the distance calculations.

### 6.2 Choosing the Right Number of Clusters

Two complementary methods were used to determine the optimal *k*.

**Method 1: The Elbow Plot (Sum of Squared Errors)**

![Elbow Plot — SSE vs Number of Clusters](images/elbow_sse.png)

The SSE curve bends most sharply around k=3 or k=4, suggesting the data has between 3 and 4 natural groupings. Past k=4, additional clusters yield diminishing returns in explained variance.

**Method 2: Silhouette Scores**

![Silhouette Scores for k=2,3,4,5](images/silhouette_scores.png)

The silhouette score measures how well-separated clusters are from each other. A score near 1 means tight, well-separated clusters; near 0 means overlapping. For this dataset, **k=3** produced the best silhouette score, confirming what the elbow plot suggested.

The silhouette plots for each candidate k were also inspected visually:

![Silhouette Plot — k=2](images/plot_11_cell_44.png)
![Silhouette Plot — k=3](images/plot_12_cell_44.png)
![Silhouette Plot — k=4](images/plot_13_cell_44.png)
![Silhouette Plot — k=5](images/plot_14_cell_44.png)

At k=3, all three clusters maintain consistently positive silhouette scores without severe fluctuation — the hallmark of a stable, interpretable segmentation.

### 6.3 Cluster Profiles

With k=3 confirmed, the final model was trained and the resulting clusters labeled based on their behavioral fingerprints.

**Cluster Sizes:**

![Cluster Sizes](images/cluster_sizes.png)

The three clusters are roughly balanced, which suggests the segmentation is capturing real structural differences rather than a majority group plus edge cases.

**Pairplot of Clusters:**

![Cluster Pairplot](images/cluster_pairplot.png)

**Continuous Feature Distribution by Cluster:**

![Cluster Boxplot — Continuous Features](images/cluster_boxplot_features.png)

**Binary Feature Rates by Cluster:**

![Cluster Binary Features — Promoted, Bonus, Left, Salary](images/cluster_binary_features.png)

**Projects and Tenure by Cluster:**

![Cluster — Projects and Tenure](images/cluster_projects_tenure.png)

**Department Distribution by Cluster:**

![Cluster — Department Distribution](images/cluster_dept_distribution.png)

### 6.4 Cluster Interpretations

Synthesizing the above, three distinct employee archetypes emerge:

---

#### Cluster A — "Satisfied Employees"
**Profile:** High satisfaction, strong review scores, moderate workload, moderate-to-high tenure. Relatively low turnover rate.

These are the employees every company wants to keep. They are performing well, feel good about their work, and are not burning out. They are not actively looking for the exit — but neglect them long enough, and they will.

---

#### Cluster B — "Long-Term Employees"
**Profile:** High tenure, moderate satisfaction, average-to-high workload, lower review scores. Mixed turnover.

These are the institutional veterans — the people who know where the bodies are buried. They have been around long enough to outlast multiple leadership cycles, but their satisfaction has plateaued. They may be coasting, under-stimulated, or simply comfortable. Promotion rates in this group are often low despite long service records, which breeds quiet resentment.

---

#### Cluster C — "Unsatisfied Employees"
**Profile:** Low satisfaction, variable performance, high workload, shorter tenure. **Significantly elevated turnover rate.**

This cluster is the canary in the coal mine. These employees are working hard but feeling unrewarded and disconnected. They have not been at the company long enough to develop inertia, and their satisfaction scores leave little ambiguity about their trajectory. Without intervention, this group will exit.

---

## 7. Feature Importance — What Really Drives Turnover

Clustering tells us *who* is leaving. Regression analysis tells us *what* predicts it.

Two models were trained on the full (pre-cluster) dataset to extract feature importance:

### 7.1 Linear Regression (Continuous Target Proxy)

While `Left` is technically binary, Linear Regression on a binary outcome can still yield interpretable coefficient signs and magnitudes as a quick importance diagnostic.

![Linear Regression Feature Importance](images/linear_regression_importance.png)

Features with **negative coefficients** are associated with lower likelihood of leaving (i.e., they are protective). Features with **positive coefficients** increase the predicted probability of departure.

### 7.2 Logistic Regression (Binary Classification)

Logistic Regression is the theoretically correct model for a binary outcome and produces more calibrated coefficient estimates.

![Logistic Regression Feature Importance](images/logistic_regression_importance.png)

**Summary of findings across both models:**

| Feature | Direction | Interpretation |
|---|---|---|
| Satisfaction | **Negative** | Higher satisfaction → lower turnover risk |
| Review | **Negative** | Better-performing employees are marginally less likely to leave |
| Tenure | **Negative** | Longer-tenured employees are more embedded |
| Avg_Hrs_Month | **Positive** | More hours → higher burnout and exit risk |
| Salary | **Negative** | Higher compensation tier → lower exit risk |
| Projects | Mixed | Context-dependent; too few or too many can both be problematic |
| Promoted | **Negative** | Promotions reduce turnover risk |
| Bonus | **Negative** | Bonuses reduce turnover risk |

---

## 8. Key Findings & Business Recommendations

### Finding 1: Satisfaction is the loudest signal
Across EDA, clustering, and regression, satisfaction is consistently the most predictive feature. Employees who score low on satisfaction leave at disproportionately high rates. **Recommendation:** Implement regular, lightweight pulse surveys (quarterly rather than annual) and close the loop publicly on actions taken — employees need to see that feedback matters.

### Finding 2: Recognition is dangerously scarce
Only 3% of employees received promotions in a 5-year window. Only 21% received any bonus. When recognition is this rare, it becomes de-motivating for the majority. **Recommendation:** Disaggregate the promotion and bonus data by department and manager, identify where recognition is being systematically withheld, and establish minimum thresholds for transparent reward cycles.

### Finding 3: The Unsatisfied Cluster needs immediate triage
Cluster C employees — high workload, low satisfaction, shorter tenure — are leaving at the highest rate. They are likely recent hires who entered with expectations that have not been met. **Recommendation:** Flag employees who match this profile via an internal scoring model and route them to structured one-on-ones with their managers within 30 days.

### Finding 4: Long-tenured employees are quietly disengaging
Cluster B employees have the most institutional knowledge — and their satisfaction has flatlined. The risk is a sudden, high-impact departure after years of loyalty. **Recommendation:** Introduce career path conversations for employees in years 5–10 of tenure. Lateral development, stretch projects, and mentorship roles can re-energize employees whose growth trajectory has stalled.

### Finding 5: Hours matter, but satisfaction matters more
High `Avg_Hrs_Month` is positively correlated with attrition, but the relationship is weaker than satisfaction. Employees will tolerate heavy workloads if they feel valued and fairly compensated. **Recommendation:** Before mandating workload reduction, assess whether the hours problem is paired with a recognition or compensation problem. Tackling both simultaneously is more effective than either in isolation.

---

## 9. Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.x | Core analysis language |
| Pandas | Data manipulation and transformation |
| NumPy | Numerical operations |
| Matplotlib | Base plotting library |
| Seaborn | Statistical visualizations |
| Scikit-learn | K-Means clustering, StandardScaler, Logistic & Linear Regression, Silhouette Score |
| SciPy | Z-score computation for outlier detection |
| Colorama | Formatted terminal output |

---

## 10. How to Run

### Prerequisites

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy colorama
```

### Steps

1. Clone or download this repository.
2. Ensure `employee_life.csv` is in the same directory as the notebook.
3. Open `Employee Turnover.ipynb` in Jupyter Notebook or JupyterLab.
4. Run all cells sequentially from top to bottom.

The notebook is self-contained — all cleaning, analysis, and visualization steps are included in order.

---

### Known Limitations

- **Observational data:** All findings are correlational. No causal claims about what *causes* turnover can be made without experimental design (e.g., A/B testing retention interventions).
- **Single time point:** The dataset represents a static snapshot. Longitudinal data would enable trajectory modeling.
- **Self-reported satisfaction:** Satisfaction scores carry response bias. Employees who have already mentally checked out may under-report, inflating the correlation with attrition.
- **No external benchmarking:** Without industry benchmarks, it is difficult to assess whether a 29.2% attrition rate is above or below the sector norm.

---

* [PERSONAL NOTE]: The dataset can be synthetic and intended for educational purposes.*
