# Attrition Scoring API

Base: `https://<region>.ml.cloud.ibm.com/ml/v4/deployments/<DEPLOYMENT_ID>/predictions?version=2021-05-01`
(the exact URL is printed by `deployment/deploy_model.py`, stored as `WML_SCORING_URL`).

## 1. Authentication
Exchange your IBM Cloud API key for a bearer token (valid ~1 h):
```bash
curl -X POST "https://iam.cloud.ibm.com/identity/token" \
  -H "Content-Type: application/x-www-form-urlencoded" \
  -d "grant_type=urn:ibm:params:oauth:grant-type:apikey&apikey=$IBM_API_KEY"
```
Use `access_token` as `Authorization: Bearer <token>`.

## 2. Score
`POST` `application/json`
```json
{"input_data": [{
  "fields": ["Age","BusinessTravel","DailyRate","Department","DistanceFromHome","Education","EducationField",
             "EnvironmentSatisfaction","Gender","HourlyRate","JobInvolvement","JobLevel","JobRole","JobSatisfaction",
             "MaritalStatus","MonthlyIncome","MonthlyRate","NumCompaniesWorked","OverTime","PercentSalaryHike",
             "PerformanceRating","RelationshipSatisfaction","StockOptionLevel","TotalWorkingYears",
             "TrainingTimesLastYear","WorkLifeBalance","YearsAtCompany","YearsInCurrentRole",
             "YearsSinceLastPromotion","YearsWithCurrManager"],
  "values": [[41,"Travel_Rarely",1102,"Sales",1,2,"Life Sciences",2,"Female",94,3,2,"Sales Executive",4,
              "Single",5993,19479,8,"Yes",11,3,1,0,8,0,1,6,4,0,5]]
}]}
```
```bash
curl -X POST "$WML_SCORING_URL" -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" -d @sample.json
```
Python: `from deployment.score_client import score; score(df)`.

## 3. Response
```json
{"predictions": [{"fields": ["prediction","probability"], "values": [[1, [0.31, 0.69]]]}]}
```
`probability[1]` = P(employee leaves). Apply the tuned threshold from `reports/metrics.json` for the label, and
the risk bands (Low < 0.30, Medium 0.30-0.60, High ≥ 0.60) for the category.

## 4. Field reference
Match the IBM HR dataset: ordinal 1-4/1-5 scores for satisfaction/involvement/education, `OverTime` ∈ {Yes, No},
`BusinessTravel` ∈ {Non-Travel, Travel_Rarely, Travel_Frequently}, income fields in currency units per month.
Unknown categories are ignored by the one-hot encoder; missing columns cause a 400.

## 5. Errors
| Code | Meaning | Fix |
|---|---|---|
| 400 | Bad payload / wrong fields | Check field names and order vs training columns |
| 401 | Token missing/expired | Refresh IAM token |
| 403 | No access to space/deployment | Add user to the deployment space |
| 404 | Wrong deployment ID/URL | Re-check `.env` |
| 429 | Rate limited | Retry with back-off |
| 500 | Runtime error (often sklearn version mismatch) | Align software spec and library versions |
