import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from datasets import load_dataset
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Download and load the Food Dataset
print("Loading Food Dataset...")

dataset = load_dataset(
    "Nandhini3737/standardized-food-nutrition-dataset",
    split="train"
)

df = dataset.to_pandas()

print("\nDataset loaded successfully!")
print("Dataset shape:", df.shape)
print("\nDataset columns:")
print(df.columns.tolist())

# Prepare the data
df.columns = df.columns.str.strip()

required_columns = [
    "Food_Item",
    "Category",
    "Calories (kcal)",
    "Protein (g)",
    "Carbohydrates (g)",
    "Fat (g)",
    "Fiber (g)",
    "Sugars (g)",
    "Sodium (mg)",
    "Meal_Type"
]

df = df[required_columns].copy()

# Remove incomplete records
df = df.dropna(subset=required_columns)

# Convert nutritional values into numbers
numeric_columns = [
    "Calories (kcal)",
    "Protein (g)",
    "Carbohydrates (g)",
    "Fat (g)",
    "Fiber (g)",
    "Sugars (g)",
    "Sodium (mg)"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=numeric_columns)

print("\nCleaned dataset:", df.shape)
print("\nMeal type distribution:")
print(df["Meal_Type"].value_counts())


# ALGORITHM 1:
# Basic keyword-based rule system

def algorithm_1(row):

    food = str(row["Food_Item"]).lower()
    category = str(row["Category"]).lower()

    # Breakfast rules
    if any(word in food for word in [
        "oatmeal", "cereal", "pancake", "waffle",
        "toast", "bagel", "muffin", "egg", "bacon"
    ]):
        return "Breakfast"

    # Snack rules
    if any(word in food for word in [
        "apple", "banana", "grapes", "nuts",
        "popcorn", "cookie", "chips", "yogurt",
        "protein bar", "crackers"
    ]):
        return "Snack"

    # Lunch rules
    if any(word in food for word in [
        "sandwich", "wrap", "salad", "soup",
        "burrito", "taco", "burger"
    ]):
        return "Lunch"

    # Dinner rules
    if any(word in food for word in [
        "steak", "salmon", "roasted chicken",
        "spaghetti", "lasagna", "pasta",
        "pork chop", "stir-fry"
    ]):
        return "Dinner"

    # Side dish rules
    if any(word in category for word in [
        "vegetable", "condiment"
    ]):
        return "Side"

    # Default rule
    if row["Calories (kcal)"] < 110:
        return "Snack"

    return "Lunch"


# ALGORITHM 2:
# Combined nutritional and category-based rule system

def algorithm_2(row):

    food = str(row["Food_Item"]).lower()
    category = str(row["Category"]).lower()

    scores = {
        "Breakfast": 0,
        "Lunch": 0,
        "Dinner": 0,
        "Snack": 0,
        "Side": 0
    }

    # Breakfast conditions
    if any(word in food for word in [
        "oatmeal", "cereal", "pancake",
        "waffle", "toast", "bagel", "egg"
    ]):
        scores["Breakfast"] += 4

    if row["Calories (kcal)"] <= 220:
        scores["Breakfast"] += 1

    # Lunch conditions
    if any(word in food for word in [
        "sandwich", "wrap", "salad",
        "soup", "burrito", "tuna"
    ]):
        scores["Lunch"] += 4

    if 200 <= row["Calories (kcal)"] <= 450:
        scores["Lunch"] += 2

    # Dinner conditions
    if any(word in food for word in [
        "steak", "salmon", "chicken",
        "lasagna", "spaghetti", "pork",
        "stir-fry", "beef"
    ]):
        scores["Dinner"] += 4

    if row["Protein (g)"] >= 20:
        scores["Dinner"] += 2

    # Snack conditions
    if any(word in food for word in [
        "apple", "banana", "grapes", "nuts",
        "cookie", "popcorn", "chips",
        "yogurt", "cracker"
    ]):
        scores["Snack"] += 4

    if row["Calories (kcal)"] <= 150:
        scores["Snack"] += 2

    # Side dish conditions
    if any(word in category for word in [
        "vegetable", "condiment"
    ]):
        scores["Side"] += 4

    if row["Calories (kcal)"] <= 100:
        scores["Side"] += 1

    # Return the category with the highest rule score
    # The order also provides a consistent tie-breaking rule.
    return max(scores, key=scores.get)


#  Run both algorithms

print("\nRunning Algorithm 1...")

df["Algorithm_1"] = df.apply(
    algorithm_1, axis=1
)

print("Algorithm 1 completed!")

print("\nRunning Algorithm 2...")

df["Algorithm_2"] = df.apply(
    algorithm_2, axis=1
)

print("Algorithm 2 completed!")

#  Evaluate the algorithms

actual = df["Meal_Type"]

predictions = {
    "Algorithm 1": df["Algorithm_1"],
    "Algorithm 2": df["Algorithm_2"]
}

results = []

for name, predicted in predictions.items():

    accuracy = accuracy_score(actual, predicted)

    precision = precision_score(
        actual, predicted,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        actual, predicted,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        actual, predicted,
        average="macro",
        zero_division=0
    )

    results.append({
        "Algorithm": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

results_df = pd.DataFrame(results)

print("\n========== PERFORMANCE RESULTS ==========")
print(results_df.round(4).to_string(index=False))

#  Detailed classification reports

for name, predicted in predictions.items():

    print("\n", "=" * 45)
    print(name)
    print("=" * 45)

    print(classification_report(
        actual,
        predicted,
        zero_division=0
    ))

# Confusion matrices

for name, predicted in predictions.items():

    cm = confusion_matrix(
        actual,
        predicted,
        labels=["Breakfast", "Lunch", "Dinner", "Snack", "Side"]
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Breakfast", "Lunch", "Dinner", "Snack", "Side"],
        yticklabels=["Breakfast", "Lunch", "Dinner", "Snack", "Side"]
    )

    plt.title(name + " - Confusion Matrix")
    plt.xlabel("Predicted Meal Type")
    plt.ylabel("Actual Meal Type")
    plt.tight_layout()
    plt.show()

# Compare both algorithms

results_df.set_index("Algorithm").plot(
    kind="bar",
    figsize=(10, 6),
    ylim=(0, 1)
)

plt.title("Comparison of Two Rule-Based AI Algorithms")
plt.ylabel("Performance Score")
plt.xlabel("Algorithm")
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

# Display sample predictions

print("\n========== SAMPLE PREDICTIONS ==========")

print(df[[
    "Food_Item",
    "Meal_Type",
    "Algorithm_1",
    "Algorithm_2"
]].head(20).to_string(index=False))

# Save experimental results

df.to_csv(
    "food_classification_results.csv",
    index=False
)

results_df.to_csv(
    "algorithm_performance.csv",
    index=False
)

print("\n====================================")
print("EXPERIMENT COMPLETED SUCCESSFULLY")
print("====================================")
print("Saved: food_classification_results.csv")
print("Saved: algorithm_performance.csv")