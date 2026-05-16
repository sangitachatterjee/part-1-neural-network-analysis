# Part 1: Neural Network Analysis

Supervised learning on customer churn data. Exploring the dataset, building a feed-forward neural network, and demonstrating forward pass, loss, backpropagation, and parameter updates.

## Dataset

- File: customer_churn_nn.csv (customer churn prediction)
- Local path (not committed): ../data/part_1_neural_network_analysis/customer_churn_nn.csv
- Source: Shared Google Drive folder (synthetic dataset pack, Part 1)
- Dictionary: ../data/part_1_neural_network_analysis/data_dictionary.md

## Project structure

part-1-neural-network-analysis/
  README.md
  notebook.ipynb
  requirements.txt
  results/
    model_comparison_table.png or .csv
    evaluation_outputs.png

## Setup

pip install -r requirements.txt
jupyter notebook notebook.ipynb

## Approach

1. EDA: churn class balance, feature types, missing values.
2. Preprocessing: one-hot encoding for categoricals, StandardScaler on numeric columns, 80/20 stratified split.
3. Model: feed-forward network with hidden Dense layers (ReLU/tanh), sigmoid output, binary cross-entropy, Adam optimizer.
4. Evaluation: train/test loss and accuracy, confusion matrix, classification report; plots saved under results/.
5. Tuning: five experiments varying depth, learning rate, activation, and batch size; comparison table saved as CSV and PNG.

## Results (after running the notebook)

Artifacts are written to results/:

- evaluation_outputs.png: loss and accuracy curves, confusion matrix, train vs test accuracy
- model_comparison_table.csv and model_comparison_table.png: hyperparameter comparison