"""DLNN project: ECMWF forecasts vs SNIRH observations in the Alentejo.

Modules:
    paths     every file and folder location
    ecmwf     clean the downloaded ECMWF IFS 0.25 forecasts
    snirh     parse raw SNIRH exports; apply quality flags
    features  rain-intensity categories, dummy variables, ECMWF time helpers
    temperature  model-ready hourly temperature table and scoring metrics
    rain      model-ready daily rain table, class scores, logistic regression
"""
__version__ = '0.1.0'
