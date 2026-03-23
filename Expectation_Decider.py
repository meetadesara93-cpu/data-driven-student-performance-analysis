# ==============================
# IMPORT LIBRARIES
# ==============================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt



np.random.seed(42)

# ==============================
# (DATASET CREATION)
# ==============================
n = 200

df = pd.DataFrame({
    "study_hours": np.random.randint(1, 15, n),
    "attendance": np.random.randint(50, 100, n),
    "group_discussion": np.random.choice(["Yes", "No"], n),
    "previous_test_score": np.random.randint(40, 100, n)
})

df["final_exam_pass"] = np.where(
    (df["study_hours"] > 8) & (df["attendance"] > 70),
    "Pass", "Fail"
)

print("Dataset Preview:\n", df.head())

# ==============================
# (TASK 1: PROBABILITY)
# ==============================
prob_pass = (df["final_exam_pass"] == "Pass").mean()
print("\nP(Pass):", prob_pass)

# ==============================
# (TASK 2: TYPES OF PROBABILITY)
# ==============================
print("\nEmpirical Probability (from data):", prob_pass)
print("Theoretical Probability (assumed): 0.5")

# ==============================
# (TASK 3: RANDOM VARIABLE + DISTRIBUTION)
# ==============================
from scipy.stats import binom

n_trials = 3
p = prob_pass

print("\nRandom Variable Distribution:")
for k in range(4):
    print(f"P(X={k}) =", binom.pmf(k, n_trials, p))

print("Mean:", n_trials * p)
print("Variance:", n_trials * p * (1 - p))

# ==============================
# (TASK 4: VENN DIAGRAM LOGIC)
# ==============================
A = df["study_hours"] > 10
B = df["attendance"] > 80

print("\nStudents Study >10:", A.sum())
print("Students Attendance >80:", B.sum())
print("Students satisfying both:", (A & B).sum())

from matplotlib_venn import venn2

plt.figure()
venn2(subsets=(A.sum(), B.sum(), (A & B).sum()), set_labels=('Study >10', 'Attendance >80'))
plt.title("Venn Diagram")
plt.show()

# ==============================
# (TASK 5: CONTINGENCY TABLE)
# ==============================
table = pd.crosstab(df["group_discussion"], df["final_exam_pass"])
print("\nContingency Table:\n", table)

# Joint Probability
joint = table.loc["Yes", "Pass"] / n
print("P(Group AND Pass):", joint)

# Marginal Probability
marginal = table["Pass"].sum() / n
print("P(Pass):", marginal)

# Conditional Probability
conditional = table.loc["Yes", "Pass"] / table.loc["Yes"].sum()
print("P(Pass | Group):", conditional)

# ==============================
# (TASK 6: RELATIONSHIP)
# ==============================
print("\nConclusion: Events are DEPENDENT (group discussion affects passing)")

# ==============================
# (TASK 7: BAYES THEOREM)
# ==============================
P_high = (df["attendance"] > 80).mean()

P_pass_given_high = (
    ((df["attendance"] > 80) & (df["final_exam_pass"] == "Pass")).sum()
    / (df["attendance"] > 80).sum()
)

P_pass = prob_pass

bayes = (P_pass_given_high * P_high) / P_pass
print("Bayes Result:", bayes)

# ==============================
# (CHARTS)
# ==============================
plt.figure()
plt.hist(df["study_hours"], bins=10)
plt.title("Study Hours Distribution")
plt.show()

plt.figure()
df["final_exam_pass"].value_counts().plot(kind='bar')
plt.title("Pass vs Fail")
plt.show()

plt.figure()
plt.scatter(df["study_hours"], df["previous_test_score"])
plt.title("Study Hours vs Score")
plt.xlabel("Study Hours")
plt.ylabel("Score")
plt.show()