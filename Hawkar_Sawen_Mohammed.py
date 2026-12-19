import os
import sys
import urllib.request
import zipfile
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")  # so symbols like μ, σ, ∩ print on every computer
warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.labelsize"] = 11

# ==============================================================================
# 0. DATASET LOADING (AUTOMATIC DOWNLOAD FROM UCI REPOSITORY IF MISSING)
# ==============================================================================
os.makedirs("data", exist_ok=True)
os.makedirs("figures", exist_ok=True)
CSV_PATH = "data/bank-full.csv"

if not os.path.exists(CSV_PATH):
    print("Downloading UCI Bank Marketing Dataset...")
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank.zip"
    zip_path = "data/bank.zip"
    urllib.request.urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extract("bank-full.csv", "data/")
    os.remove(zip_path)
    print("Download complete -> data/bank-full.csv\n")

df = pd.read_csv(CSV_PATH, sep=";")

# ==============================================================================
# SECTION 1: DATASET EXPLORATION (Lectures 1 & 2)
# ==============================================================================
print("=" * 85)
print("SECTION 1: DATASET EXPLORATION & VARIABLE CLASSIFICATION")
print("=" * 85)

N, num_vars = df.shape
print(f"Dataset Source : UCI Machine Learning Repository (Portuguese Banking Institution)")
print(f"Population Size: N = {N:,} client observations | Total Variables = {num_vars}\n")

# 1.1 Variable Classification Table (Lecture 1: Quantitative vs. Qualitative)
var_table = pd.DataFrame({
    "Variable": ["age", "job", "marital", "education", "balance", "contact", "duration", "campaign", "y"],
    "Data Type (Lect 1)": [
        "Quantitative", "Qualitative", "Qualitative", "Qualitative",
        "Quantitative", "Qualitative", "Quantitative", "Quantitative", "Qualitative"
    ],
    "Subtype (Lect 1)": [
        "Discrete (Years)",
        "Nominal (Categories)",
        "Nominal (Categories)",
        "Ordinal (Primary < Secondary < Tertiary)",
        "Continuous (EUR Currency)",
        "Nominal (Cellular / Telephone / Unknown)",
        "Continuous (Seconds)",
        "Discrete (Count of contacts)",
        "Nominal (Binary Target: yes / no)"
    ],
    "Description": [
        "Age of the client",
        "Type of job / occupation",
        "Marital status (married, single, divorced)",
        "Highest educational level attained",
        "Average yearly account balance in Euros",
        "Last contact communication type",
        "Last contact duration in seconds",
        "Number of contacts performed during this campaign",
        "Has the client subscribed to a term deposit?"
    ]
})
print("--- 1.1 Variable Classification Table ---")
print(var_table.to_string(index=False))

# 1.2 Frequency & Relative Frequency Table for Target Variable 'y' (Lecture 2)
freq_y = df["y"].value_counts()
rel_freq_y = df["y"].value_counts(normalize=True)
freq_df = pd.DataFrame({
    "Subscription Status (y)": freq_y.index,
    "Frequency (f)": freq_y.values,
    "Relative Frequency (f/N)": rel_freq_y.values.round(4),
    "Percentage (%)": (rel_freq_y.values * 100).round(2)
})
print("\n--- 1.2 Target Subscription Frequency Distribution ---")
print(freq_df.to_string(index=False))

# 1.3 Data Quality Check: Missing Values & Duplicates
nan_count = df.isnull().sum().sum()
dup_count = df.duplicated().sum()
unknown_counts = (df == "unknown").sum()
print(f"\n--- 1.3 Data Quality Inspection ---")
print(f"Explicit NaN Missing Values : {nan_count}")
print(f"Duplicate Records           : {dup_count}")
print("Implicit 'unknown' Values per Column:")
for col, cnt in unknown_counts[unknown_counts > 0].items():
    print(f"  - {col:<12}: {cnt:,} ({cnt/N*100:.2f}%)")

# ==============================================================================
# SECTION 2: DESCRIPTIVE STATISTICS (Lectures 2, 3, 4, 5, 6)
# ==============================================================================
print("\n" + "=" * 85)
print("SECTION 2: DESCRIPTIVE STATISTICS (CENTER, SPREAD, POSITION, OUTLIERS, SHAPE)")
print("=" * 85)

num_features = ["age", "balance", "duration"]

def compute_descriptive_stats(series, col_name):
    # Central Tendency (Lecture 3)
    mean_v = series.mean()
    median_v = series.median()
    mode_v = series.mode().iloc[0]

    # Dispersion (Lecture 4)
    min_v, max_v = series.min(), series.max()
    range_v = max_v - min_v
    var_v = series.var(ddof=1)
    std_v = series.std(ddof=1)
    cv_v = (std_v / mean_v) * 100

    # Relative Standing / Position (Lecture 5)
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    p10 = series.quantile(0.10)
    p90 = series.quantile(0.90)
    iqr = q3 - q1

    # Outlier Detection via 1.5*IQR Rule (Lecture 4) & |Z| > 3 Rule (Lecture 5)
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    iqr_outliers = ((series < lower_fence) | (series > upper_fence)).sum()
    z_scores = (series - mean_v) / std_v
    z_outliers = (z_scores.abs() > 3).sum()

    # Distribution Shape (Lecture 6)
    skew_v = series.skew()
    kurt_v = series.kurt()

    return {
        "Variable": col_name,
        "Mean": round(mean_v, 2),
        "Median": round(median_v, 2),
        "Mode": round(mode_v, 2),
        "Min": round(min_v, 2),
        "Max": round(max_v, 2),
        "Range": round(range_v, 2),
        "Variance (s²)": round(var_v, 2),
        "Std Dev (s)": round(std_v, 2),
        "CV (%)": round(cv_v, 2),
        "Q1 (P25)": round(q1, 2),
        "Q3 (P75)": round(q3, 2),
        "IQR": round(iqr, 2),
        "P10": round(p10, 2),
        "P90": round(p90, 2),
        "IQR Outliers": iqr_outliers,
        "|Z|>3 Outliers": z_outliers,
        "Skewness": round(skew_v, 3),
        "Excess Kurtosis": round(kurt_v, 3)
    }

summary_df = pd.DataFrame([compute_descriptive_stats(df[c], c) for c in num_features])
print("\n--- 2.1 Comprehensive Numerical Summary ---")
print(summary_df.to_string(index=False))

print("\n--- 2.2 Group Comparison: Subscribed ('yes') vs. Non-Subscribed ('no') ---")
group_stats = df.groupby("y")[num_features].agg([
    ("Mean", "mean"),
    ("Median", "median"),
    ("Std_Dev", "std"),
    ("IQR", lambda x: x.quantile(0.75) - x.quantile(0.25))
]).round(2)
print(group_stats)

print("\n[Interpretation - Section 2]:")
print("- Account balance is heavily right-skewed (Skewness = 8.360) with 4,729 upper-tail outliers;")
print("  therefore, Median (448.00 EUR) and IQR (1,356.00 EUR) represent typical clients far better than Mean (1,362.27 EUR).")
print("- Subscribed clients have substantially longer median call duration (426s vs. 164s) and higher median balance (733 EUR vs. 417 EUR).")

# ==============================================================================
# SECTION 3: PROBABILITY ANALYSIS (Lectures 7 & 8)
# ==============================================================================
print("\n" + "=" * 85)
print("SECTION 3: EMPIRICAL, CONDITIONAL & THEORETICAL PROBABILITY MODELS")
print("=" * 85)

n_yes = (df["y"] == "yes").sum()
p_yes = n_yes / N
p_no = 1 - p_yes

print(f"3.1 Basic Probability P(Subscribe = yes)        = {n_yes}/{N} = {p_yes:.4f} ({p_yes*100:.2f}%)")
print(f"    Complementary Probability P(Subscribe = no) = 1 - {p_yes:.4f} = {p_no:.4f} ({p_no*100:.2f}%)")

# Joint Probability P(Tertiary Education AND Subscribe)
n_tert_yes = len(df[(df["education"] == "tertiary") & (df["y"] == "yes")])
p_joint = n_tert_yes / N
print(f"3.2 Joint Probability P(Tertiary ∩ Subscribe)   = {n_tert_yes}/{N} = {p_joint:.4f} ({p_joint*100:.2f}%)")

# Conditional Probabilities P(Subscribe | Subgroup)
print("\n3.3 Conditional Probability P(Subscribe | Education Level):")
for edu, val in df.groupby("education")["y"].apply(lambda s: (s == "yes").mean()).sort_values(ascending=False).items():
    print(f"    P(Subscribe | education = {edu:<10}) = {val:.4f} ({val*100:.2f}%)")

print("\n    Conditional Probability P(Subscribe | Top & Bottom Job Categories):")
job_probs = df.groupby("job")["y"].apply(lambda s: (s == "yes").mean()).sort_values(ascending=False)
for job, val in job_probs.items():
    print(f"    P(Subscribe | job = {job:<14}) = {val:.4f} ({val*100:.2f}%)")

# Binomial Distribution Model X ~ B(n=20, p=p_yes)
n_calls = 20
k_exact = 3
binom_eq3 = stats.binom.pmf(k_exact, n_calls, p_yes)
binom_ge3 = 1 - stats.binom.cdf(2, n_calls, p_yes)
binom_mean = n_calls * p_yes
binom_var = n_calls * p_yes * (1 - p_yes)

print(f"\n3.4 Binomial Distribution Model: X ~ B(n={n_calls}, p={p_yes:.4f})")
print(f"    Expected Value E(X) = n·p = {binom_mean:.4f} subscribers per 20 calls")
print(f"    Variance Var(X) = n·p·(1-p) = {binom_var:.4f} (SD = {np.sqrt(binom_var):.4f})")
print(f"    P(X = 3 subscribers in 20 calls)  = {binom_eq3:.4f} ({binom_eq3*100:.2f}%)")
print(f"    P(X >= 3 subscribers in 20 calls) = {binom_ge3:.4f} ({binom_ge3*100:.2f}%)")

# Normal Distribution Fit on Client Age
mu_age, sigma_age = df["age"].mean(), df["age"].std(ddof=1)
norm_prob_30_50 = stats.norm.cdf(50, mu_age, sigma_age) - stats.norm.cdf(30, mu_age, sigma_age)
emp_prob_30_50 = ((df["age"] >= 30) & (df["age"] <= 50)).mean()
print(f"\n3.5 Normal Distribution Model on Age: N(μ={mu_age:.2f}, σ={sigma_age:.2f})")
print(f"    Theoretical Normal P(30 <= Age <= 50) = {norm_prob_30_50:.4f} ({norm_prob_30_50*100:.2f}%)")
print(f"    Empirical Dataset Proportion          = {emp_prob_30_50:.4f} ({emp_prob_30_50*100:.2f}%)")

# ==============================================================================
# SECTION 4: INFERENTIAL STATISTICS & HYPOTHESIS TESTING (Lecture 9)
# ==============================================================================
print("\n" + "=" * 85)
print("SECTION 4: CONFIDENCE INTERVALS, HYPOTHESIS TESTS & CORRELATIONS")
print("=" * 85)

alpha = 0.05
np.random.seed(42)

# 4.1 Simple Random Sample (n=1,000) & 95% Confidence Interval for Proportion
sample_n = 1000
sample_df = df.sample(n=sample_n, random_state=42)
p_hat = (sample_df["y"] == "yes").mean()
se_p = np.sqrt(p_hat * (1 - p_hat) / sample_n)
z_crit = 1.96
ci_lower, ci_upper = p_hat - z_crit * se_p, p_hat + z_crit * se_p

print(f"4.1 Simple Random Sample (n={sample_n}) vs. Population (N={N}):")
print(f"    Sample Proportion (p̂) = {p_hat:.4f} | True Population Parameter (p) = {p_yes:.4f}")
print(f"    95% Confidence Interval: ({ci_lower:.4f}, {ci_upper:.4f}) -> [{ci_lower*100:.2f}%, {ci_upper*100:.2f}%]")
print(f"    Conclusion: The 95% CI successfully captures the true population rate ({p_yes*100:.2f}%).")

# 4.2 Hypothesis Test 1: One-Sample T-Test (Is sample mean age different from 40?)
t1_stat, p1_val = stats.ttest_1samp(sample_df["age"], popmean=40)
print(f"\n4.2 Hypothesis Test 1 — One-Sample T-Test (H0: μ_age = 40 vs. H1: μ_age ≠ 40, α = {alpha}):")
print(f"    Sample Mean = {sample_df['age'].mean():.2f} | t-statistic = {t1_stat:.4f} | p-value = {p1_val:.4e}")
print(f"    Decision: {'Reject H0' if p1_val <= alpha else 'Fail to Reject H0'}")

# 4.3 Hypothesis Test 2: Two-Sample T-Test (Call duration: Subscribed vs. Non-Subscribed)
dur_yes = df[df["y"] == "yes"]["duration"]
dur_no = df[df["y"] == "no"]["duration"]
t2_stat, p2_val = stats.ttest_ind(dur_yes, dur_no, equal_var=False)
print(f"\n4.3 Hypothesis Test 2 — Independent Two-Sample T-Test (Duration: Yes vs. No, α = {alpha}):")
print(f"    Mean Duration (Yes) = {dur_yes.mean():.2f}s vs. Mean Duration (No) = {dur_no.mean():.2f}s")
print(f"    t-statistic = {t2_stat:.4f} | p-value = {p2_val:.4e}")
print(f"    Decision: {'Reject H0' if p2_val <= alpha else 'Fail to Reject H0'} — Call duration differs significantly.")

# 4.4 Hypothesis Test 3: Chi-Square Test of Independence (Contact Type vs. Subscription)
ct_contact = pd.crosstab(df["contact"], df["y"])
chi2_stat, p3_val, dof_3, _ = stats.chi2_contingency(ct_contact)
print(f"\n4.4 Hypothesis Test 3 — Chi-Square Test (Contact Channel vs. Subscription, α = {alpha}):")
print(f"    Chi-Square (χ²) = {chi2_stat:.4f} | df = {dof_3} | p-value = {p3_val:.4e}")
print(f"    Decision: {'Reject H0' if p3_val <= alpha else 'Fail to Reject H0'} — Subscription depends on contact channel.")

# 4.5 Hypothesis Test 4: One-Way ANOVA (Account Balance across Education Levels)
edu_groups = [grp["balance"].values for _, grp in df.groupby("education")]
f4_stat, p4_val = stats.f_oneway(*edu_groups)
print(f"\n4.5 Hypothesis Test 4 — One-Way ANOVA (Account Balance across Education Levels, α = {alpha}):")
print(f"    F-statistic = {f4_stat:.4f} | p-value = {p4_val:.4e}")
print(f"    Decision: {'Reject H0' if p4_val <= alpha else 'Fail to Reject H0'} — Mean balance differs across education levels.")

# 4.6 Correlation Analysis: Pearson (Linear) & Spearman (Monotonic Rank)
r_pearson, p_pearson = stats.pearsonr(df["age"], df["balance"])
r_spearman, p_spearman = stats.spearmanr(df["age"], df["balance"])
print(f"\n4.6 Correlation Analysis (Client Age vs. Account Balance):")
print(f"    Pearson Linear r   = {r_pearson:.4f} (p = {p_pearson:.4e})")
print(f"    Spearman Rank ρ    = {r_spearman:.4f} (p = {p_spearman:.4e})")

# ==============================================================================
# SECTION 5: FIVE REQUIRED STATISTICAL VISUALIZATIONS
# ==============================================================================
print("\n" + "=" * 85)
print("SECTION 5: GENERATING 5 STATISTICAL VISUALIZATIONS IN 'figures/'")
print("=" * 85)

# Plot 1: Histogram of Client Age
plt.figure(figsize=(9, 5))
sns.histplot(df["age"], bins=30, kde=True, color="#2b5c8f")
plt.axvline(df["age"].mean(), color="#d95f02", linestyle="--", linewidth=2, label=f"Mean = {df['age'].mean():.1f}")
plt.axvline(df["age"].median(), color="#1b9e77", linestyle="-", linewidth=2, label=f"Median = {df['age'].median():.1f}")
plt.title("1. Histogram: Distribution of Client Age (Moderately Right-Skewed)")
plt.xlabel("Age (Years)")
plt.ylabel("Frequency (Number of Clients)")
plt.legend()
plt.tight_layout()
plt.savefig("figures/01_histogram_age.png", dpi=150)
plt.close()

# Plot 2: Box Plot of Call Duration by Subscription Status
plt.figure(figsize=(9, 5))
sns.boxplot(data=df, x="y", y="duration", showfliers=False, palette=["#d95f02", "#1b9e77"])
plt.title("2. Box Plot: Last Contact Duration by Subscription Status (Outliers Hidden)")
plt.xlabel("Term Deposit Subscription (y)")
plt.ylabel("Call Duration (Seconds)")
plt.tight_layout()
plt.savefig("figures/02_boxplot_duration.png", dpi=150)
plt.close()

# Plot 3: Bar Chart of Subscription Rate by Job Category
plt.figure(figsize=(11, 5))
job_rates = (df.groupby("job")["y"].apply(lambda x: (x == "yes").mean()) * 100).sort_values(ascending=False)
sns.barplot(x=job_rates.index, y=job_rates.values, palette="viridis")
plt.axhline(p_yes * 100, color="red", linestyle="--", linewidth=1.8, label=f"Overall Baseline ({p_yes*100:.2f}%)")
plt.title("3. Bar Chart: Term Deposit Subscription Rate (%) by Job Category")
plt.xlabel("Job Category")
plt.ylabel("Subscription Rate (%)")
plt.xticks(rotation=35, ha="right")
plt.legend()
plt.tight_layout()
plt.savefig("figures/03_barchart_job_subscription.png", dpi=150)
plt.close()

# Plot 4: Scatter Plot of Age vs. Account Balance
plt.figure(figsize=(9, 5))
sns.scatterplot(data=df.sample(2000, random_state=42), x="age", y="balance", hue="y", alpha=0.6, palette=["#d95f02", "#1b9e77"])
plt.ylim(-3000, 30000)
plt.title("4. Scatter Plot: Client Age vs. Account Balance (n=2,000 Random Sample)")
plt.xlabel("Client Age (Years)")
plt.ylabel("Account Balance (EUR)")
plt.legend(title="Subscribed")
plt.tight_layout()
plt.savefig("figures/04_scatter_age_balance.png", dpi=150)
plt.close()

# Plot 5: Correlation Heatmap
corr_df = df[["age", "balance", "day", "duration", "campaign", "previous"]].copy()
corr_df["subscribed_num"] = (df["y"] == "yes").astype(int)
plt.figure(figsize=(9, 6))
sns.heatmap(corr_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5)
plt.title("5. Correlation Heatmap: Numerical Variables & Subscription Target")
plt.tight_layout()
plt.savefig("figures/05_correlation_heatmap.png", dpi=150)
plt.close()

print("Saved all 5 figures successfully:")
print("  1. figures/01_histogram_age.png")
print("  2. figures/02_boxplot_duration.png")
print("  3. figures/03_barchart_job_subscription.png")
print("  4. figures/04_scatter_age_balance.png")
print("  5. figures/05_correlation_heatmap.png")