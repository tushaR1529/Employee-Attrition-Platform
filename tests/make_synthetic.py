"""Generate a synthetic dataset with the IBM HR schema (for CI/smoke tests only, NOT for the real project).
Usage: python tests/make_synthetic.py data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv
"""
import sys
import numpy as np
import pandas as pd


def make(n=1470, seed=0):
    r = np.random.default_rng(seed)
    d = pd.DataFrame({
        "Age": r.integers(18, 60, n), "BusinessTravel": r.choice(["Travel_Rarely", "Travel_Frequently", "Non-Travel"], n, p=[.7, .2, .1]),
        "DailyRate": r.integers(100, 1500, n), "Department": r.choice(["Sales", "Research & Development", "Human Resources"], n, p=[.3, .65, .05]),
        "DistanceFromHome": r.integers(1, 30, n), "Education": r.integers(1, 6, n),
        "EducationField": r.choice(["Life Sciences", "Medical", "Marketing", "Other"], n),
        "EmployeeCount": 1, "EmployeeNumber": np.arange(1, n + 1),
        "EnvironmentSatisfaction": r.integers(1, 5, n), "Gender": r.choice(["Male", "Female"], n),
        "HourlyRate": r.integers(30, 100, n), "JobInvolvement": r.integers(1, 5, n), "JobLevel": r.integers(1, 6, n),
        "JobRole": r.choice(["Sales Executive", "Research Scientist", "Laboratory Technician", "Manager", "HR"], n),
        "JobSatisfaction": r.integers(1, 5, n), "MaritalStatus": r.choice(["Single", "Married", "Divorced"], n),
        "MonthlyIncome": r.integers(1000, 20000, n), "MonthlyRate": r.integers(2000, 27000, n),
        "NumCompaniesWorked": r.integers(0, 10, n), "Over18": "Y", "OverTime": r.choice(["Yes", "No"], n, p=[.28, .72]),
        "PercentSalaryHike": r.integers(11, 26, n), "PerformanceRating": r.choice([3, 4], n, p=[.85, .15]),
        "RelationshipSatisfaction": r.integers(1, 5, n), "StandardHours": 80, "StockOptionLevel": r.integers(0, 4, n),
        "TotalWorkingYears": r.integers(0, 40, n), "TrainingTimesLastYear": r.integers(0, 7, n),
        "WorkLifeBalance": r.integers(1, 5, n), "YearsAtCompany": r.integers(0, 30, n),
        "YearsInCurrentRole": r.integers(0, 15, n), "YearsSinceLastPromotion": r.integers(0, 15, n),
        "YearsWithCurrManager": r.integers(0, 15, n)})
    z = -0.2 + 1.3 * (d.OverTime == "Yes") - 0.00012 * d.MonthlyIncome - 0.3 * d.JobSatisfaction + 0.5 * (d.MaritalStatus == "Single") - 0.03 * d.YearsAtCompany
    d.insert(1, "Attrition", np.where(r.random(n) < 1 / (1 + np.exp(-z)), "Yes", "No"))
    return d


if __name__ == "__main__":
    make().to_csv(sys.argv[1], index=False)
