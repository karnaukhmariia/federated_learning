from fednova import FedNovaClient, FedNovaServer
from utils import make_circles, train_test_split
from utils import (
    random_partition
    , get_df_splits
    , get_class_distributions
    , split_imbalanced
)
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 


def main():

    X, y = make_circles(n_samples=10000, noise=0.05, factor=0.5, random_state=42)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    n_clients = 10
    n_classes = 2

    parts_proportions = random_partition(n_clients)
    clients_sizes_proportions = parts_proportions/100

    df_splits = get_df_splits(len(X_train), parts_proportions)

    class_distributions = get_class_distributions(n_clients, n_classes)

    clients_subsets = split_imbalanced(
        X_train, y_train
        , n_clients, df_splits
        , class_distributions)
    

    clients = [
        FedNovaClient(X_part, y_part, proportion)
        for (X_part, y_part), proportion in zip(clients_subsets, clients_sizes_proportions)
    ]

    server = FedNovaServer(clients)
    server.federated_learning(n_rounds=10)

    train_loss, train_acc = server.global_model.evaluate(X_train, y_train, verbose=0)
    test_loss, test_acc = server.global_model.evaluate(X_test, y_test, verbose=0)

    print(f'Train f1_score: {train_acc:.4f}')
    print(f'Train loss: {train_loss:.4f}')
    print(f'Test f1_score: {test_acc:.4f}')
    print(f'Test loss: {test_loss:.4f}')



    print('done')




if __name__ == "__main__":
    main()