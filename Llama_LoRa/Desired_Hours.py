#!/usr/bin/env python3
import random
import pandas as pd

# 1) Configuration
INPUT_CSV  = "Student_performance_data _.csv"
OUTPUT_CSV = "Student_performance_data_with_desired.csv"

# 2) Load your data
df = pd.read_csv(INPUT_CSV)

# 3) Compute desired GPA and required hours, with special case when GPA == 0,
#    and clip required hours to a maximum of 25

def compute_desired_and_required(r):
    current_gpa   = r["GPA"]
    current_hours = r["StudyTimeWeekly"]

    # a) bump current GPA by a random 0.1–1.0, capped at 4.0
    increase    = random.uniform(0.1, 1.0)
    desired_gpa = min(current_gpa + increase, 4.0)

    # b) compute required hours with new zero-GPA formula and clip at 25
    if current_gpa == 0:
        # linear mapping: 0→0h, 4.0→25h
        required_hours = (desired_gpa / 4.0) * 25
    else:
        required_hours = current_hours * (desired_gpa / current_gpa)

    # c) enforce upper limit
    required_hours = min(required_hours, 25.0)

    return pd.Series({
        "DesiredGPA":    round(desired_gpa,    2),
        "RequiredHours": round(required_hours, 2),
    })

# 4) Apply to each row
new_cols = df.apply(compute_desired_and_required, axis=1)
df = pd.concat([df, new_cols], axis=1)

# 5) Save out
df.to_csv(OUTPUT_CSV, index=False)
print(f"✅ Wrote augmented data (capped at 25h) with DesiredGPA and RequiredHours to {OUTPUT_CSV}")

