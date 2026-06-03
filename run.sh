#!/bin/bash

echo "Starting HDB Resale Price Prediction Pipeline..."

python main.py && echo "Pipeline completed successfully." || echo "Pipeline failed."