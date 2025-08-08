import pandas as pd
import cvxpy as cp
import numpy as np
from sklearn.linear_model import LinearRegression
from collections import Counter
from pathlib import Path
module_dir = Path(__file__).resolve().parent
data = pd.read_csv(module_dir / "student_study_schedule_dataset.csv")

def findHours(previous_grade, confidence, target_grade, available_hours):
    #Process dataset
    X = data[["PreviousGrade", "ConfidenceBeforeTest", "StudyDurationHrs"]]
    y = data["Grade"]

    #Train lin reg model
    linreg = LinearRegression()
    linreg.fit(X, y)
    coef_prev_grade = linreg.coef_[0]
    coef_confidence = linreg.coef_[1]
    coef_study_hours = linreg.coef_[2]
    intercept = linreg.intercept_

    #New student info
    # previous_grade = 80
    # confidence = 7
    # target_grade = 85
    # available_hours = 30

    #Set up optimization problem
    study_hours = cp.Variable(nonneg=True)
    predicted_grade_expr = (
        coef_prev_grade * previous_grade +
        coef_confidence * confidence +
        coef_study_hours * study_hours +
        intercept
    )

    #Create and learn constraints
    constraints = [predicted_grade_expr >= target_grade]
    low_confidence_students = data[(data['ConfidenceBeforeTest'] < 5) & (data['Grade'] >= 65)]
    min_study_hours_low_conf = low_confidence_students['StudyDurationHrs'].min()
    if confidence < 5:
        print(f"Min study hours for low confidence passing students: {min_study_hours_low_conf}")
    if confidence < 5 and not pd.isna(min_study_hours_low_conf):
        constraints.append(study_hours >= min_study_hours_low_conf)

    #Solve Optimization problem
    objective = cp.Minimize(study_hours)
    problem = cp.Problem(objective, constraints)
    problem.solve()

    #Return num recommended hours
    recommended_hours = study_hours.value
    if recommended_hours > available_hours:
        recommended_hours = available_hours
    if recommended_hours < 2:
        recommended_hours = 2
    print(f"Recommended minimum study hours to achieve grade {target_grade} given confidence {confidence} and previous grade {previous_grade}: {recommended_hours:.2f}")
    return recommended_hours

def createSchedule(recommended_hours, days_to_test, available_hours):
    #Process times in dataset
    def convert_time(time_str):
        if pd.isna(time_str):
            return []
        return [int(t.split(":")[0]) for t in time_str.split(",")]
    data["ProductiveHours"] = data["ProductiveHours"].apply(convert_time)
    data["AvailableHours"] = data["AvailableHours"].apply(convert_time)

    #Student info and determine study hours each day
    # days_to_test = 5
    hours_per_day = round((recommended_hours / days_to_test) * 2) / 2
    if hours_per_day < 0.5 and recommended_hours / days_to_test > 0:
        hours_per_day = 0.5
    print(f"Hours of study each day: {hours_per_day}")

    #Determine most productive hours from dataset
    most_productive = []
    for d in data["ProductiveHours"]:
        most_productive.extend(d)
    hour_counts = Counter(most_productive)
    def get_weights(day_hours):
        return [1 / (hour_counts[h] + 1) for h in day_hours]

    #New student availability
    # available_hours = [
    #     [6, 8],
    #     [5, 16],
    #     [8, 14],
    #     [7, 6],
    #     [16, 8, 9, 12]
    # ]

    study_time_vars = []
    constraints = []
    weights = []

    #Establish and learn constraints
    for day_hours in available_hours:
        daily_vars = [cp.Variable(nonneg=True) for _ in day_hours]
        study_time_vars.append(daily_vars)
        weights.append(np.array(get_weights(day_hours)))

        constraints.append(cp.sum(daily_vars) == hours_per_day)

        for var in daily_vars:
            constraints.append(var <= 1.0)

    all_vars = cp.hstack([var for day_vars in study_time_vars for var in day_vars])
    constraints.append(cp.sum(all_vars) <= recommended_hours)

    #Solve optimization problem
    objective = cp.Minimize(cp.sum(cp.hstack([
        cp.multiply(w, cp.hstack(v)) for w, v in zip(weights, study_time_vars)
    ])))
    cp.Problem(objective, constraints).solve()

    # ... (rest of your createSchedule logic) ...

    schedule_data = []
    for day_idx, (hours, vars_day) in enumerate(zip(available_hours, study_time_vars), 1):
        daily_times = []
        for i, h in enumerate(hours):
            if vars_day[i].value > 1e-3:
                daily_times.append({"hour": h, "duration": vars_day[i].value})
        schedule_data.append({"day": day_idx, "times": daily_times})

    return schedule_data  # Return the structured schedule

    #Print schedule result
    # print("\nStudy Schedule:")
    # for day_idx, (hours, vars_day) in enumerate(zip(available_hours, study_time_vars), 1):
    #     times = [
    #         f"{h}: {vars_day[i].value:.2f}h"
    #         for i, h in enumerate(hours)
    #         if vars_day[i].value > 1e-3
    #     ]
    #     if times:
    #         print(f"Day {day_idx}: " + ", ".join(times))
    #     else:
    #         print(f"Day {day_idx}: No study time scheduled")

# from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# # Make predictions on the training data
# y_pred = linreg.predict(X)
#
# # Evaluate model performance
# mae = mean_absolute_error(y, y_pred)
# mse = mean_squared_error(y, y_pred)
# rmse = np.sqrt(mse)
# r2 = r2_score(y, y_pred)
#
# print("\nEvaluation Metrics:")
# print(f"MAE:  {mae:.4f}")
# print(f"RMSE: {rmse:.4f}")