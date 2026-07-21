import matplotlib.pyplot as plt
import pandas as pd

# 1. Prepare data matching the visual plot exactly
data = {
    "Feature": [
        "OverTime_Yes",
        "BusinessTravel_Travel_Frequently",
        "YearsSinceLastPromotion",
        "JobRole_Laboratory Technician",
        "YearsAtCompany",
    ],
    "Impact": [0.88, 0.71, 0.55, 0.52, 0.51],
}

# Reverse data so that 'OverTime_Yes' plots at the bottom as shown in the image
df = pd.DataFrame(data).iloc[::-1]

# 2. Configure plot dimensions and aesthetics
plt.figure(figsize=(10, 5), dpi=100)
plt.rcParams["font.family"] = "sans-serif"

# Draw horizontal bars using a muted brick/crimson red color
bars = plt.barh(
    df["Feature"], df["Impact"], color="#b83d3d", edgecolor="none", height=0.75
)

# 3. Labeling and styling annotations
plt.title(
    "Top 5 Feature Impacts on Employee Attrition Risk", fontsize=14, pad=15
)
plt.xlabel("Impact Coefficient (Direction & Strength)", fontsize=11, labelpad=8)
plt.ylabel("HR Feature", fontsize=11, labelpad=8)

# Customize grid axes line displays
plt.grid(axis="x", linestyle="-", linewidth=0.5, color="#e6e6e6", alpha=0.7)
plt.gca().set_axisbelow(True)  # Grid behind the bars

# Enforce clean limits on x-axis
plt.xlim(0.0, 0.95)

# Adjust visual layouts cleanly
plt.tight_layout()

# Save or display output script figures
# plt.savefig("top_feature_impacts.png", bbox_inches='tight')
plt.show()
