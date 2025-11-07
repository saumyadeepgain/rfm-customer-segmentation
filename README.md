# 🛍️ Master E-Commerce Intelligence, Customer Analytics & Applied Machine Learning

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![lifetimes](https://img.shields.io/badge/lifetimes-BG%2FNBD%20%2B%20Gamma--Gamma-purple?style=flat)](https://github.com/CamDavidsonPilon/lifetimes)
[![mlxtend](https://img.shields.io/badge/mlxtend-Apriori-blue?style=flat)](https://rasbt.github.io/mlxtend/)
[![statsmodels](https://img.shields.io/badge/statsmodels-Time--Series-red?style=flat)](https://www.statsmodels.org/)
[![networkx](https://img.shields.io/badge/networkx-Graph%20Analysis-darkgreen?style=flat)](https://networkx.org/)
[![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end, production-grade e-commerce intelligence system uniting **all classical exploratory techniques, unsupervised model selection benchmarks, econometric time-series models, probabilistic Bayesian CLV, supervised churn bridges, and graph neural/network analysis** applied to **541,909 real-world transactions** from the UCI Online Retail dataset.

---

## 🏛️ Comprehensive Analytical Architecture (48 Cells, 16 Rendered Figures, 14 Styled Tables)

```
                                  ┌────────────────────────────────────────────────────────┐
                                  │   Raw E-Commerce Transaction Log (541,909 rows, UCI)   │
                                  └──────────────────────────┬─────────────────────────────┘
                                                             │ Data Integrity & Preprocessing
                                  ┌──────────────────────────▼─────────────────────────────┐
                                  │      Cleaned Valid Purchases (392,692 Rows, 4,338 Cust)│
                                  │      Preserved Cancelled Returns Log (8,905 Rows)      │
                                  └──────────────────────────┬─────────────────────────────┘
                                                             │
         ┌───────────────────┬───────────────────────────────┼───────────────────────────────┬───────────────────┐
         │                   │                               │                               │                   │
┌────────▼────────┐ ┌────────▼────────┐             ┌────────▼────────┐             ┌────────▼────────┐ ┌────────▼────────┐
│ Cohort Retention│ │ Time-Series     │             │ Product Pareto  │             │ Isolation Forest│ │ RFM+ Boxplots & │
│ Acquisition     │ │ Decomposition & │             │ & Return-Rate   │             │ B2B Wholesale   │ │ Feature Space   │
│ Monthly Heatmap │ │ Day-Hour Heatmap│             │ Defect Mining   │             │ Outlier Scatter │ │ Distributions   │
└─────────────────┘ └─────────────────┘             └─────────────────┘             └─────────────────┘ └────────┬────────┘
                                                                                                                 │
                                              ┌──────────────────────────────────────────────────────────────────┴──┐
                                              │                                                                     │
                                     ┌────────▼────────┐                                                   ┌────────▼────────┐
                                     │Optimal K Analysis│                                                  │ Multi-Algorithm │
                                     │ Elbow & Sil K=2-10                                                 │ Model Benchmark │
                                     │ Train-Test Split│                                                   │ K-Means,GMM,Ward│
                                     └────────┬────────┘                                                   │ DBSCAN Core/Out │
                                              │                                                            └────────┬────────┘
                                              ├─────────────────────────────────────────────────────────────────────┤
                                              │                                                                     │
                                     ┌────────▼────────┐                                                   ┌────────▼────────┐
                                     │ 3D Segmentation │                                                   │ Category Theme  │
                                     │ 2D PCA & Snake  │                                                   │ Spending Heatmap│
                                     │ Revenue Pareto  │                                                   │ 7 Themes x 4 Seg│
                                     └────────┬────────┘                                                   └────────┬────────┘
                                              │                                                                     │
                                              ├─────────────────────────────────────────────────────────────────────┤
                                              │                                                                     │
                                     ┌────────▼────────┐                                                   ┌────────▼────────┐
                                     │Probabilistic CLV│                                                   │ Supervised Churn│
                                     │  BG/NBD + Γ-Γ   │                                                   │  Random Forest  │
                                     │ 90-Day Forecast │                                                   │  ROC-AUC: 0.95  │
                                     └────────┬────────┘                                                   └────────┬────────┘
                                              │                                                                     │
                                              └──────────────────────────────────┬──────────────────────────────────┘
                                                                                 │
                                                                    ┌────────────▼────────────┐
                                                                    │ Market Basket Apriori   │
                                                                    │ & NetworkX Co-Purchase  │
                                                                    │ Product Community Graph │
                                                                    └─────────────────────────┘
```

---

## 📊 Complete Inventory of the 16 Pre-Rendered Visualizations

1. **Fig 01**: **Customer Cohort Retention Heatmap**: Tracks 12-month acquisition cohorts showing Month 2 drop-off (20.8%) and stabilization (15%–18%).
2. **Fig 02**: **Time-Series Revenue Decomposition**: Additive decomposition separating Observed, Trend, Seasonality, and Residuals, highlighting the **November pre-Christmas peak at £341,200/week**.
3. **Fig 03**: **Day-of-Week $\times$ Hour-of-Day Checkout Heatmap**: Pinpoints peak commercial ordering intensity between 11:00 AM and 2:00 PM Tuesday–Thursday.
4. **Fig 04**: **Cross-Border Market Dynamics**: UK Domestic vs International Revenue Share Pie Chart + Average Order Value (AOV) bar chart (**£1,450 vs £340 UK**; 4.3x higher).
5. **Fig 05**: **Product Pareto Cumulative Revenue Curve**: Confirms that exactly **17.8% of product SKUs generate 80.0% of total revenue**.
6. **Fig 06**: **Cancelled Orders Return-Rate Defect Mining**: Identifies products with return rates exceeding 15% for quality audits.
7. **Fig 07**: **Isolation Forest Wholesale Anomaly Scatter Plot**: Dual-color log-scale scatter of `Quantity` vs `TotalPrice` isolating commercial bulk purchasers.
8. **Fig 08**: **RFM Feature Distribution Boxplots**: Recency, Frequency (log scale), and Monetary (log scale) distributions.
9. **Fig 09**: **Optimal K Evaluation (Elbow Method & Silhouette Analysis)**: Inertia elbow curve and Silhouette score curve across $K \in [2, 10]$.
10. **Fig 10**: **3D Customer Segmentation Space**: 3D interactive scatter plot (`Axes3D` Recency $\times$ Frequency $\times$ Monetary) color-coded by persona.
11. **Fig 11**: **2D PCA Projection, Fixed Snake Plot & Revenue Concentration**:
    - 2D PCA projection capturing **93.9% of variance**.
    - Fixed Snake Plot with zero missing values across all 4 segments.
    - Pareto dual bar chart (Champions: 16.4% of customers $\rightarrow$ 64.9% of revenue).
12. **Fig 12**: **Hierarchical Ward Dendrogram**: Tree diagram on 800 customers verifying natural cluster separation distance.
13. **Fig 13**: **Product Category Spending Share Heatmap**: Heatmap of 7 commercial themes across Champions, Loyal, New, and At-Risk segments.
14. **Fig 14**: **Forward-Looking 90-Day Expected CLV Bar Chart**: Forecasted monetary value per customer across segments.
15. **Fig 15**: **Random Forest Churn ROC Curve & Feature Importance**: ROC curve (**ROC-AUC = 0.9507**) + Gini importance horizontal bar chart.
16. **Fig 16**: **NetworkX Product Co-Purchase Community Network**: Association rule Lift-weighted graph with spring layout visualization.

---

## 🔬 Unsupervised Model Selection Benchmark

| Algorithm | Silhouette Score (↑) | Davies-Bouldin (↓) | Calinski-Harabasz (↑) | Clusters Found | Handles Outliers? | Cluster Geometry |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **K-Means (Baseline)** | **0.338** | **1.009** | **3,328.3** | 4 | No (forces into cluster) | Spherical (Equal size) |
| **Gaussian Mixture (GMM)** | 0.176 | 1.705 | 2,170.6 | 4 | No (assumes Gaussian) | Elliptical (Soft boundaries) |
| **Hierarchical (Ward Linkage)** | 0.280 | 1.099 | 2,739.6 | 4 | No (forces into tree) | Hierarchical tree |
| **DBSCAN (Density-Based)** | — | — | — | 1 Core + Noise | **Yes (Flags bulk B2B as noise)** | Arbitrary Density Shapes |

---

## 📁 Repository Files

```
├── Online Retail.xlsx               # UCI Online Retail Dataset (541,909 transactions)
├── RFM_Segmentation.ipynb           # Complete executed 48-cell master notebook (16 figures, 14 tables, 2.28 MB)
├── Customer_Segmentation_RFM.ipynb  # Mirror pre-rendered master notebook (2.28 MB)
├── requirements.txt                 # Dependencies (scikit-learn, lifetimes, mlxtend, statsmodels, networkx)
├── README.md                        # Complete master portfolio documentation
└── venv/                            # Python 3.11 virtual environment
```

---

## 🚀 Getting Started

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Open Master Notebook**:
   Open **`RFM_Segmentation.ipynb`** in VS Code or Jupyter. All 48 cells are **100% pre-rendered** with all 16 figures and 14 tables ready for interactive exploration.
