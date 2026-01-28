from sklearn.datasets import make_circles
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
import random

def set_seed(seed=12):
    np.random.seed(seed)
    random.seed(seed)

def random_partition(n, total=100):
    cuts = np.sort(np.random.choice(range(1, total), n-1, replace=False))
    cuts = np.concatenate(([0], cuts, [total]))
    parts = np.diff(cuts)
    return parts

def split_imbalanced(X, y, n_parts, part_sizes, class_distributions):
    indices = np.arange(len(y))
    parts = []
    # If y is one-hot encoded, get class labels
    if y.ndim > 1 and y.shape[1] > 1:
        y_labels = np.argmax(y, axis=1)
    else:
        y_labels = y
    for i in range(n_parts):
        part_indices = []
        for cls, frac in class_distributions[i].items():
            # print(f'cls: {cls}, frac: {frac}')
            cls_indices = indices[y_labels[indices] == cls]
            n_cls = min(int(part_sizes[i] * frac), len(cls_indices))
            chosen = np.random.choice(cls_indices, n_cls, replace=False)
            part_indices.extend(chosen)
            indices = np.setdiff1d(indices, chosen)
        parts.append((X[part_indices], y[part_indices]))
    return parts

def get_df_splits(df_size, proportions):
    return np.array(proportions)/np.array([100])*np.array([df_size])


def get_class_distributions(n_parts, n_classes=2):
    class_distributions = []
    for _ in range(n_parts):
        parts = random_partition(n_classes)
        distribution = {cls: parts[cls]/100 for cls in range(n_classes)}
        class_distributions.append(distribution)
    return class_distributions



def get_clients_subsets(X, y, n_clients, n_classes):

    parts_proportions = random_partition(n_clients)
    clients_sizes_proportions = parts_proportions/100

    df_splits = get_df_splits(len(X), parts_proportions)

    class_distributions = get_class_distributions(n_clients, n_classes)

    clients_subsets = split_imbalanced(
        X, y
        , n_clients, df_splits
        , class_distributions)
    
    return clients_subsets, clients_sizes_proportions