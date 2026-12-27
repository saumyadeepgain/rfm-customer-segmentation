import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split


# Set aesthetic parameters
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)
OUTPUT_DIR = "output"


def create_output_dir():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)


def load_and_clean_data(file_path="Online Retail.xlsx"):
    print("Loading dataset (this may take a minute for a large Excel file)...")
    df = pd.read_excel(file_path)
    print(f"Initial shape: {df.shape}")

    # Drop rows without CustomerID
    df = df.dropna(subset=["CustomerID", "InvoiceNo", "InvoiceDate"]).copy()

    # Remove cancelled orders (InvoiceNo starts with 'C')
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]

    # Remove negative or zero quantities and prices
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

    print(f"Shape after cleaning: {df.shape}")
    return df


def compute_rfm(df):
    print("Computing RFM features...")
    # Calculate Total Spend
    df = df.copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"]).dt.normalize()
    df["TotalSum"] = df["Quantity"] * df["UnitPrice"]

    # Reference date for Recency (latest date + 1 day)
    snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    # Aggregate data on CustomerID
    rfm = df.groupby(["CustomerID"]).agg(
        {
            "InvoiceDate": lambda x: (snapshot_date - x.max()).days,
            "InvoiceNo": "nunique",
            "TotalSum": "sum",
        }
    )

    # Rename columns
    rfm.rename(
        columns={
            "InvoiceDate": "Recency",
            "InvoiceNo": "Frequency",
            "TotalSum": "MonetaryValue",
        },
        inplace=True,
    )

    print(f"RFM dataset shape: {rfm.shape}")
    return rfm


def preprocess_for_clustering(rfm):
    print("Preprocessing data (Log transformation and Scaling)...")
    # Log transformation to handle right skewness
    # Adding a small constant to ensure no log(0)
    rfm_log = rfm.copy()
    for col in ["Recency", "Frequency", "MonetaryValue"]:
        rfm_log[col] = np.log1p(rfm_log[col])

    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm_log)
    rfm_scaled_df = pd.DataFrame(rfm_scaled, index=rfm.index, columns=rfm.columns)

    return rfm_scaled_df, scaler


def evaluate_clusters_elbow_silhouette(rfm_scaled_df):
    print("Evaluating optimal K using Elbow Method and Silhouette Analysis...")
    inertia = {}
    silhouette_scores = {}

    limit = min(10, len(rfm_scaled_df) - 1, len(rfm_scaled_df.drop_duplicates()))
    if limit < 2:
        raise ValueError(
            "Clustering requires at least three customers and two distinct profiles"
        )
    k_range = range(2, limit + 1)
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(rfm_scaled_df)
        inertia[k] = kmeans.inertia_
        silhouette_scores[k] = silhouette_score(rfm_scaled_df, kmeans.labels_)
        print(
            f"  - K={k}: Inertia={inertia[k]:.2f}, Silhouette={silhouette_scores[k]:.4f}"
        )

    # Plot Elbow Method
    plt.figure()
    plt.plot(list(inertia.keys()), list(inertia.values()), marker="o")
    plt.title("Elbow Method for Optimal k")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Inertia (Sum of Squared Distances)")
    plt.savefig(f"{OUTPUT_DIR}/elbow_method.png")
    plt.close()

    # Plot Silhouette Scores
    plt.figure()
    plt.plot(
        list(silhouette_scores.keys()),
        list(silhouette_scores.values()),
        marker="o",
        color="green",
    )
    plt.title("Silhouette Score for Optimal k")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Silhouette Score")
    plt.savefig(f"{OUTPUT_DIR}/silhouette_scores.png")
    plt.close()

    optimal_k = max(silhouette_scores, key=silhouette_scores.get)
    print(f"Best training silhouette at k={optimal_k}")
    return optimal_k


def train_test_clustering(rfm):
    """Select k on training customers and evaluate on separate customers."""
    train, test = train_test_split(rfm, test_size=0.2, random_state=42)
    x_train, scaler = preprocess_for_clustering(train)
    k = evaluate_clusters_elbow_silhouette(x_train)
    model = KMeans(n_clusters=k, random_state=42, n_init=10).fit(x_train)
    x_test = pd.DataFrame(
        scaler.transform(np.log1p(test)), columns=test.columns, index=test.index
    )
    labels = model.predict(x_test)
    if 1 < len(set(labels)) < len(test):
        print(
            f"Held-out silhouette (n={len(test)}): {silhouette_score(x_test, labels):.4f}"
        )
    else:
        print("Held-out silhouette undefined for the number of groups represented.")
    return k


def perform_final_clustering(rfm, rfm_scaled_df, optimal_k):
    print("Performing final clustering on full dataset...")
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    rfm["Cluster"] = kmeans.fit_predict(rfm_scaled_df)

    # Profile the clusters (calculate mean of original non-scaled RFM)
    cluster_profile = (
        rfm.groupby("Cluster")
        .agg(
            {"Recency": "mean", "Frequency": "mean", "MonetaryValue": ["mean", "count"]}
        )
        .round(1)
    )

    print("\n--- Cluster Profiles ---")
    print(cluster_profile)

    # Save the profile to a text file
    with open(f"{OUTPUT_DIR}/cluster_insights.txt", "w") as f:
        f.write("RFM Segmentation - Cluster Profiles\n")
        f.write("===================================\n\n")
        f.write(cluster_profile.to_string())
    cluster_profile.to_csv(f"{OUTPUT_DIR}/profiles.csv")
    return rfm


def generate_visualizations(rfm):
    print("Generating visualizations...")
    # Snake Plot (Standardized values for comparison)
    rfm_scaled_final = pd.DataFrame(
        StandardScaler().fit_transform(rfm[["Recency", "Frequency", "MonetaryValue"]]),
        index=rfm.index,
        columns=["Recency", "Frequency", "MonetaryValue"],
    )
    rfm_scaled_final["Cluster"] = rfm["Cluster"]

    rfm_melt = pd.melt(
        rfm_scaled_final,
        id_vars=["Cluster"],
        value_vars=["Recency", "Frequency", "MonetaryValue"],
        var_name="Metric",
        value_name="Value",
    )

    plt.figure(figsize=(10, 6))
    sns.lineplot(
        x="Metric",
        y="Value",
        hue="Cluster",
        data=rfm_melt,
        marker="o",
        palette="Set1",
        errorbar=None,
    )
    plt.title(
        "Customer profiles relative to the average", loc="left", fontweight="bold"
    )
    plt.ylabel("Standard deviations from mean")
    plt.xlabel("")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/snake_plot.png")
    plt.close()

    # Boxplots for original values
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sns.boxplot(
        x="Cluster",
        y="Recency",
        data=rfm,
        ax=axes[0],
        palette="Set2",
        hue="Cluster",
        legend=False,
    )
    axes[0].set_title("Recency by Cluster")

    # Log scale for F and M because of high skewness even within clusters
    sns.boxplot(
        x="Cluster",
        y="Frequency",
        data=rfm,
        ax=axes[1],
        palette="Set2",
        hue="Cluster",
        legend=False,
    )
    axes[1].set_yscale("log")
    axes[1].set_title("Frequency (Log Scale) by Cluster")

    sns.boxplot(
        x="Cluster",
        y="MonetaryValue",
        data=rfm,
        ax=axes[2],
        palette="Set2",
        hue="Cluster",
        legend=False,
    )
    axes[2].set_yscale("log")
    axes[2].set_title("Monetary Value (Log Scale) by Cluster")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/rfm_boxplots.png")
    plt.close()


def main():
    create_output_dir()

    if not os.path.exists("Online Retail.xlsx"):
        print(
            "Error: 'Online Retail.xlsx' not found. Please run download_data.py first."
        )
        return

    df = load_and_clean_data()
    rfm = compute_rfm(df)
    optimal_k = train_test_clustering(rfm)
    rfm_scaled_df, _ = preprocess_for_clustering(rfm)

    rfm_final = perform_final_clustering(rfm, rfm_scaled_df, optimal_k)
    generate_visualizations(rfm_final)

    print(f"\nAll tasks complete! Check the '{OUTPUT_DIR}' folder for outputs.")


if __name__ == "__main__":
    main()
