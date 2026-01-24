# Federated Learning



## Topic 3.1.2.4: Federated Learning, different aggregation methods 
There are several ways one can aggregate model parameters in Federated learning. In this task you 
will need to compare different aggregation methods for federated learning. 
You can take FedAvg (Federated averaging algorithm) as one of the most popular algorithms, also try weighted averaging and find 1-2 other aggregation algorithms.

The result work should include evaluation of different aggregation methods in 
the settings with different numbers of nodes. You can choose 2 datasets for 
this task and horizontally partitioned data (nodes have different instances in their data but with the 
same features).

You should fix the dataset size and distribute the data among the considered number 
of nodes. Try to create unequal and unbalanced data distribution to be more close to the real setting.  
For classification tasks use neural network algorithms. You can start searching for different 
aggregation methods in this paper: https://arxiv.org/pdf/1907.09693.pdf (pages 12-15)



## Requirements

### General
- We cannot reuse the datasets from them
- The code must be self contained
- Provide virtual environment.
- Provide commands to execute

### Task 
- Classification task using neural networks.
- 4 aggregation methods for federated learning where 2 are:
    - FedAvg
    - Weighted
    + 2
- Apply to 2 datasets
- Data is horizontally partitioned (different numbers of features)
- Distribute data among N nodes in an unbalanced way.

### Report
- Describe Solutions
- Results evaluated in different datasets and parameters
- Analysis of the results


# Choose algorithms

can be: (de)centralized, 


options:
    - FedML: horizontal/vertical, centrilized/decentralized


# Datasets
- Rice classification - https://www.kaggle.com/datasets/mssmartypants/rice-type-classification/data/code
- Banking Dataset Classification - https://www.kaggle.com/datasets/rashmiranu/banking-dataset-classification/data/code?select=new_train.csv - The test.csv is missing the target column ('y') as it's meant for Kaggle competitions where you submit predictions. For our project, we only use new_train.csv and split it into our own train/test sets.
- MNIST? Low complexity 