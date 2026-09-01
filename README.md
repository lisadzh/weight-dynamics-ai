# Weight Dynamics AI

**Information System for Forecasting Body Weight Dynamics Based on Machine Learning and Explainable Artificial Intelligence**

**Тема магистерской диссертации:**  
«Інформаційна система прогнозування динаміки маси тіла на основі машинного навчання та пояснюваного штучного інтелекту»

## Project status

Stage 1 — project initialization, dataset audit, and formalization of the forecasting task.

## Purpose

Weight Dynamics AI is a research-oriented information system for analyzing a user's body-weight history, forecasting body-weight dynamics for the next 7–14 days, explaining predictions, detecting plateaus or unfavorable trends, and generating personalized recommendations.

The project combines a modern web application with a reproducible machine-learning research pipeline.

## Planned capabilities

- user data import and validation;
- storage of body-weight and lifestyle history;
- preprocessing and feature engineering;
- temporal machine-learning validation;
- training and comparison of multiple forecasting models;
- hyperparameter optimization;
- selection and storage of the best model;
- body-weight forecasting for 7–14 days;
- global and local SHAP explanations;
- visualization of factors affecting predictions;
- plateau and unfavorable-dynamics detection;
- personalized recommendations and warnings;
- interactive user dashboard;
- experimental model-comparison module;
- exportable metrics, tables, and charts for the dissertation.

## Research principles

- prevention of data leakage;
- validation that respects the temporal order of observations;
- reproducible experiments;
- transparent comparison of baseline and advanced models;
- use of MAE, RMSE, R², and additional relevant metrics;
- separation of model training from production inference;
- explainability of model predictions.

## Planned technology stack

- **Frontend:** React, TypeScript, Vite
- **Backend:** Python, FastAPI
- **Database:** PostgreSQL
- **Machine Learning:** pandas, scikit-learn, SHAP
- **Visualization:** interactive web charts
- **Infrastructure:** Docker and Docker Compose
- **API documentation:** OpenAPI and Swagger UI
- **Testing:** pytest and frontend testing tools

## Disclaimer

This system is a research and educational prototype. It does not provide medical diagnoses and must not be treated as a substitute for professional medical advice.
