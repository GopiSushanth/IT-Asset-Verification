import pandas as pd


def analyze_clusters(clusters):

    data = pd.read_csv(
        "data/asset_data.csv"
    )

    data["Cluster"] = clusters

    data["Verified_Value"] = (
        data["Verification_Status"]
        .map({
            "Verified": 1,
            "Failed": 0
        })
    )

    summary = data.groupby("Cluster").agg(
        Average_Errors=("Error_Count", "mean"),
        Average_Scans=("Verification_Scans", "mean"),
        Average_Wipe_Passes=("Wipe_Passes", "mean"),
        Average_Verification_Time=("Verification_Time", "mean"),
        Verification_Success_Rate=(
            "Verified_Value",
            "mean"
        )
    )

    summary["Verification_Success_Rate"] *= 100

    print("\nCluster Analysis:")
    print(summary)

    print("\nConfidence Interpretation:")

    for cluster in summary.index:

        errors = summary.loc[
            cluster,
            "Average_Errors"
        ]

        scans = summary.loc[
            cluster,
            "Average_Scans"
        ]

        success_rate = summary.loc[
            cluster,
            "Verification_Success_Rate"
        ]

        if (
            success_rate >= 90
            and errors <= 1
            and scans >= 3
        ):
            confidence = "Higher Verification Confidence"

        elif (
            success_rate >= 70
            and errors <= 3
        ):
            confidence = "Moderate Verification Confidence"

        else:
            confidence = "Lower Verification Confidence"

        print(
            f"Cluster {cluster}: "
            f"{confidence}"
        )

    return summary