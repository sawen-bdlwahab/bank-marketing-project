# Bank Marketing Analysis - GUI version
# To run it, double-click run_app.bat
# or open a terminal in this folder and type:
#     python -m streamlit run app.py

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from scipy import stats


# ---------------- Load the data ----------------

# the data folder is next to this file, so this works from any folder
DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "bank-full.csv")


@st.cache_data
def load_data():
    data = pd.read_csv(DATA_FILE, sep=";")
    # 1 = subscribed, 0 = not subscribed (makes rates easy: the mean is the rate)
    data["subscribed"] = (data["y"] == "yes").astype(int)
    return data


df = load_data()

numeric_cols = ["age", "balance", "day", "duration", "campaign", "pdays", "previous"]
category_cols = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]


# ---------------- Helper functions ----------------

def remove_outliers(data, col):
    # IQR rule: keep values between Q1 - 1.5*IQR and Q3 + 1.5*IQR
    q1 = data[col].quantile(0.25)
    q3 = data[col].quantile(0.75)
    iqr = q3 - q1
    return data[(data[col] >= q1 - 1.5 * iqr) & (data[col] <= q3 + 1.5 * iqr)]


def make_bin_edges(values, bins):
    # all the numeric columns hold whole numbers (ages, days, calls...), so the bin width is a whole number too.
    # Otherwise some bins hold 2 different values and others 3, and the bars jump up and down.
    width = int(np.ceil((values.max() - values.min() + 1) / bins))
    return np.arange(values.min(), values.max() + width + 1, width)


def show_result(p_value, alpha):
    if p_value < 0.0001:
        st.write("p-value < 0.0001 (very small)")
    else:
        st.write("p-value =", round(p_value, 4))

    if p_value <= alpha:
        st.success("p-value <= alpha, so we reject H0")
    else:
        st.info("p-value > alpha, so we fail to reject H0")


# ---------------- Sidebar filters ----------------

st.sidebar.header("Filters")
remove_unknown = st.sidebar.checkbox("Remove 'unknown' job, education and contact")
outlier_col = st.sidebar.selectbox("Remove outliers from", ["none"] + numeric_cols)

if remove_unknown:
    df = df[(df["job"] != "unknown") & (df["education"] != "unknown") & (df["contact"] != "unknown")]

if outlier_col != "none":
    df = remove_outliers(df, outlier_col)

st.sidebar.write("Rows used:", len(df))


# ---------------- Page ----------------

st.title("Bank Marketing Analysis")
st.write("Did the client subscribe to a term deposit? (UCI Bank Marketing dataset)")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Data Explorer", "Descriptive & Visuals", "Histograms",
                                        "Probability Calculator", "Hypothesis Testing Lab"])


# ================= TAB 1: Data Explorer =================
with tab1:
    st.header("Data Explorer")

    st.write("Number of clients:", len(df))
    st.write("Subscription rate:", round(df["subscribed"].mean() * 100, 2), "%")

    rows = st.slider("Rows to show", 5, 50, 10)
    st.dataframe(df.head(rows))

    st.subheader("Summary of numeric variables")
    st.dataframe(df[numeric_cols].describe().round(2))

    st.subheader("Look at one variable")
    var = st.selectbox("Variable", numeric_cols + category_cols + ["y"])
    if var in numeric_cols:
        st.dataframe(df[var].describe().round(2))
    else:
        st.table(df[var].value_counts())

    st.subheader("Missing values")
    st.write("NaN values in the whole table:", df.isnull().sum().sum())
    st.write("Duplicate rows:", df.duplicated().sum())
    st.write("'unknown' values per column:")
    st.table((df == "unknown").sum())


# ================= TAB 2: Descriptive & Visuals =================
with tab2:
    st.header("Descriptive Statistics")

    col = st.selectbox("Numeric variable", numeric_cols)
    s = df[col]
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)

    results = pd.DataFrame({
        "Statistic": ["Mean", "Median", "Mode", "Range", "Variance", "Std Dev",
                      "Q1", "Q3", "IQR", "P10", "P90", "Skewness"],
        "Value": [s.mean(), s.median(), s.mode()[0], s.max() - s.min(), s.var(), s.std(),
                  q1, q3, q3 - q1, s.quantile(0.10), s.quantile(0.90), s.skew()],
    })
    st.dataframe(results.round(2), height=460)

    st.write("Subscribed (yes) vs not subscribed (no):")
    st.dataframe(df.groupby("y")[col].agg(["mean", "median", "std"]).round(2))

    st.header("Charts")
    chart = st.radio("Choose a chart", ["Histogram", "Box Plot", "Bar Chart", "Scatter Plot", "Heatmap"])

    fig, ax = plt.subplots(figsize=(10, 5))

    if chart == "Histogram":
        sns.histplot(df[col], bins=30, kde=True, ax=ax)
        ax.set_title("Histogram of " + col)

    elif chart == "Box Plot":
        sns.boxplot(data=df, x="y", y=col, showfliers=False, ax=ax)
        ax.set_title(col + " by subscription (outliers hidden)")

    elif chart == "Bar Chart":
        group = st.selectbox("Group by", category_cols)
        rate = df.groupby(group)["subscribed"].mean() * 100
        rate = rate.sort_values(ascending=False)
        ax.bar(rate.index, rate.values)
        ax.set_ylabel("Subscription rate (%)")
        ax.set_title("Subscription rate by " + group)
        plt.xticks(rotation=45)

    elif chart == "Scatter Plot":
        x = st.selectbox("X axis", numeric_cols, index=0)
        y = st.selectbox("Y axis", numeric_cols, index=1)
        sample = df.sample(2000, random_state=42)
        sns.scatterplot(data=sample, x=x, y=y, hue="y", alpha=0.6, ax=ax)
        ax.set_title(x + " vs " + y + " (2000 random clients)")

    elif chart == "Heatmap":
        sns.heatmap(df[numeric_cols + ["subscribed"]].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
        ax.set_title("Correlation heatmap")

    st.pyplot(fig)


# ================= TAB 3: Histograms =================
with tab3:
    st.header("Histograms")
    st.write("A histogram splits the values into bins (intervals) and shows how many clients fall in each bin.")

    hist_col = st.selectbox("Variable", numeric_cols, key="hist_col")
    bins = st.slider("Number of bins", 5, 100, 30, key="hist_bins")
    split = st.checkbox("Compare subscribed (yes) and not subscribed (no)", key="hist_split")
    show_lines = st.checkbox("Show mean and median lines", value=True, key="hist_lines")
    show_normal = st.checkbox("Show normal curve (same mean and std dev)", key="hist_normal", disabled=split)
    st.caption("Tip: balance, duration, campaign, pdays and previous have big outliers. "
               "Use 'Remove outliers from' in the sidebar to see their shape better.")

    values = df[hist_col]
    yes_values = df[df["y"] == "yes"][hist_col]
    no_values = df[df["y"] == "no"][hist_col]

    # the chart and the frequency table use the same bin edges
    edges = make_bin_edges(values, bins)
    st.write("Bin width =", edges[1] - edges[0], " Number of bins =", len(edges) - 1)

    fig, ax = plt.subplots(figsize=(10, 5))

    if split:
        # density=True gives both groups an area of 1, so they can be compared
        # (there are about 7 times more "no" clients than "yes" clients)
        ax.hist(no_values, bins=edges, density=True, alpha=0.5, color="tab:blue", label="no")
        ax.hist(yes_values, bins=edges, density=True, alpha=0.5, color="tab:orange", label="yes")
        if show_lines:
            ax.axvline(no_values.mean(), color="tab:blue", linestyle="--",
                       label="Mean (no) = " + str(round(no_values.mean(), 2)))
            ax.axvline(yes_values.mean(), color="tab:orange", linestyle="--",
                       label="Mean (yes) = " + str(round(yes_values.mean(), 2)))
            ax.axvline(no_values.median(), color="tab:blue", linestyle=":",
                       label="Median (no) = " + str(round(no_values.median(), 2)))
            ax.axvline(yes_values.median(), color="tab:orange", linestyle=":",
                       label="Median (yes) = " + str(round(yes_values.median(), 2)))
        ax.set_ylabel("Density")
        ax.set_title("Histogram of " + hist_col + ": yes vs no")
    else:
        # the normal curve is a density, so the bars must be a density too
        ax.hist(values, bins=edges, density=show_normal, color="tab:blue", edgecolor="white", label=hist_col)
        if show_lines:
            ax.axvline(values.mean(), color="red", linestyle="--",
                       label="Mean = " + str(round(values.mean(), 2)))
            ax.axvline(values.median(), color="green", linestyle="-",
                       label="Median = " + str(round(values.median(), 2)))
        if show_normal and values.std() > 0:
            x_values = np.linspace(values.min(), values.max(), 300)
            ax.plot(x_values, stats.norm.pdf(x_values, values.mean(), values.std()),
                    color="black", label="Normal curve")
        if show_normal:
            ax.set_ylabel("Density")
        else:
            ax.set_ylabel("Number of clients")
        ax.set_title("Histogram of " + hist_col)

    ax.set_xlabel(hist_col)
    ax.legend()
    st.pyplot(fig)

    # --- what the shape tells us ---
    st.write("Mean =", round(values.mean(), 2), " Median =", round(values.median(), 2),
             " Std Dev =", round(values.std(), 2))
    if values.nunique() > 1:
        skew = values.skew()
        if abs(skew) < 0.5:
            shape = "roughly symmetric"
        else:
            if abs(skew) < 1:
                strength = "moderately"
            else:
                strength = "highly"
            if skew > 0:
                side = "right"
            else:
                side = "left"
            shape = strength + " " + side + "-skewed (long tail to the " + side + ")"
        st.write("Skewness =", round(skew, 2), "→ the distribution is", shape)
    if split:
        st.write("Subscribed (yes): mean =", round(yes_values.mean(), 2), " median =", round(yes_values.median(), 2))
        st.write("Not subscribed (no): mean =", round(no_values.mean(), 2), " median =", round(no_values.median(), 2))

    # --- frequency table ---
    st.subheader("Frequency table")
    counts, _ = np.histogram(values, bins=edges)
    yes_counts, _ = np.histogram(yes_values, bins=edges)
    freq = pd.DataFrame({
        "From": edges[:-1],
        "To": edges[1:],
        "Frequency": counts,
        "Relative frequency (%)": counts / counts.sum() * 100,
        "Cumulative (%)": counts.cumsum() / counts.sum() * 100,
        "Subscription rate (%)": pd.Series(yes_counts) / pd.Series(counts) * 100,
    })
    st.dataframe(freq.round(2))
    st.caption("Each bin includes its 'From' value and not its 'To' value. "
               "Subscription rate = % of the clients in that bin who said yes. Empty bins show None.")

    # --- all numeric variables at once ---
    st.subheader("All numeric variables")
    if st.checkbox("Show a histogram for every numeric variable", key="hist_all"):
        fig_all, axes = plt.subplots(3, 3, figsize=(12, 9))
        axes = axes.flatten()
        for i, c in enumerate(numeric_cols):
            axes[i].hist(df[c], bins=make_bin_edges(df[c], 30), color="tab:blue", edgecolor="white")
            axes[i].set_title(c)
        # 7 variables in a 3x3 grid, so hide the 2 empty boxes
        for j in range(len(numeric_cols), len(axes)):
            axes[j].axis("off")
        plt.tight_layout()
        st.pyplot(fig_all)


# ================= TAB 4: Probability Calculator =================
with tab4:
    st.header("Probability Calculator")

    p_yes = df["subscribed"].mean()

    # --- basic, joint and conditional probability ---
    st.subheader("Basic, joint and conditional probability")
    group_col = st.selectbox("Variable", category_cols, key="prob_col")
    group_value = st.selectbox("Value", df[group_col].unique(), key="prob_value")

    in_group = df[group_col] == group_value
    p_group = in_group.mean()
    p_joint = (in_group & (df["subscribed"] == 1)).mean()
    p_conditional = p_joint / p_group

    st.write("P(yes) =", round(p_yes, 4))
    st.write("P(no) = 1 - P(yes) =", round(1 - p_yes, 4))
    st.write(f"P({group_value}) =", round(p_group, 4))
    st.write(f"P({group_value} and yes) =", round(p_joint, 4))
    st.write(f"P(yes | {group_value}) =", round(p_conditional, 4))

    # --- binomial distribution ---
    st.subheader("Binomial distribution")
    st.write("X = number of clients who subscribe out of n calls")
    n = st.number_input("n (number of calls)", min_value=1, value=20)
    p = st.number_input("p (probability of yes)", min_value=0.0, max_value=1.0, value=float(p_yes), format="%.4f")
    k = st.number_input("k", min_value=0, value=3)

    st.write("P(X = k) =", round(stats.binom.pmf(k, n, p), 4))
    st.write("P(X <= k) =", round(stats.binom.cdf(k, n, p), 4))
    st.write("P(X >= k) =", round(1 - stats.binom.cdf(k - 1, n, p), 4))
    st.write("E(X) = n × p =", round(n * p, 4))
    st.write("Var(X) = n × p × (1 - p) =", round(n * p * (1 - p), 4))

    # --- normal distribution ---
    st.subheader("Normal distribution")
    normal_col = st.selectbox("Variable", numeric_cols, key="normal_col")
    mean = df[normal_col].mean()
    std = df[normal_col].std()
    st.write("Mean =", round(mean, 2), " Std Dev =", round(std, 2))

    a = st.number_input("From a", value=30.0)
    b = st.number_input("To b", value=50.0)

    normal_prob = stats.norm.cdf(b, mean, std) - stats.norm.cdf(a, mean, std)
    real_prob = ((df[normal_col] >= a) & (df[normal_col] <= b)).mean()
    st.write("Normal model P(a <= X <= b) =", round(normal_prob, 4))
    st.write("Real data proportion =", round(real_prob, 4))


# ================= TAB 5: Hypothesis Testing Lab =================
with tab5:
    st.header("Hypothesis Testing Lab")

    alpha = st.selectbox("Significance level (alpha)", [0.01, 0.05, 0.10], index=1)
    test = st.selectbox("Test", ["One-sample t-test", "Independent t-test", "ANOVA",
                                 "Chi-square test", "Correlation"])

    if test == "One-sample t-test":
        col = st.selectbox("Variable", numeric_cols, key="t1")
        mu = st.number_input("H0 mean", value=40.0)
        sample = df.sample(1000, random_state=42)
        st.write(f"H0: mean {col} = {mu}  |  H1: mean {col} != {mu}  (random sample of 1000)")
        t, p_value = stats.ttest_1samp(sample[col], mu)
        st.write("t =", round(t, 4))
        show_result(p_value, alpha)

    elif test == "Independent t-test":
        col = st.selectbox("Variable", numeric_cols, key="t2")
        yes_group = df[df["y"] == "yes"][col]
        no_group = df[df["y"] == "no"][col]
        st.write(f"H0: mean {col} is the same for yes and no  |  H1: the means are different")
        st.write("Mean (yes) =", round(yes_group.mean(), 2), " Mean (no) =", round(no_group.mean(), 2))
        t, p_value = stats.ttest_ind(yes_group, no_group, equal_var=False)
        st.write("t =", round(t, 4))
        show_result(p_value, alpha)

    elif test == "ANOVA":
        col = st.selectbox("Numeric variable", numeric_cols, index=1, key="anova_num")
        group = st.selectbox("Groups", category_cols, index=2, key="anova_group")
        st.write(f"H0: mean {col} is equal in all {group} groups  |  H1: at least one is different")
        st.dataframe(df.groupby(group)[col].mean().round(2))

        groups = []
        for name, part in df.groupby(group):
            groups.append(part[col])
        f, p_value = stats.f_oneway(*groups)
        st.write("F =", round(f, 4))
        show_result(p_value, alpha)

    elif test == "Chi-square test":
        col = st.selectbox("Variable", category_cols, key="chi")
        st.write(f"H0: {col} and subscription are independent  |  H1: they are related")
        table = pd.crosstab(df[col], df["y"])
        st.table(table)
        chi2, p_value, dof, expected = stats.chi2_contingency(table)
        st.write("Chi-square =", round(chi2, 2), " df =", dof)
        show_result(p_value, alpha)

    elif test == "Correlation":
        x = st.selectbox("Variable X", numeric_cols, index=0, key="corr_x")
        y = st.selectbox("Variable Y", numeric_cols, index=1, key="corr_y")
        st.write(f"H0: no correlation between {x} and {y}  |  H1: there is a correlation")
        r, p_value = stats.pearsonr(df[x], df[y])
        rho, p_spearman = stats.spearmanr(df[x], df[y])
        st.write("Pearson r =", round(r, 4))
        st.write("Spearman rho =", round(rho, 4))
        show_result(p_value, alpha)
