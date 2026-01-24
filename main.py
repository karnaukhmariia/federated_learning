from fednova import FedNovaClient, FedNovaServer
from utils import get_clients_subsets, make_circles, train_test_split
import pandas as pd
import numpy as np


def load_dataset_npz(dataset_name):    
    if dataset_name == 'rice':
        npz_path = 'data/processed/preprocessed_rice.npz'
    elif dataset_name == 'bank':
        npz_path = 'data/processed/preprocessed_bank.npz'
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    data = np.load(npz_path)
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    
    print(f"{dataset_name}: Train={X_train.shape}, Test={X_test.shape}")
    
    return X_train, X_test, y_train, y_test

def main():

    # FETCH DATA
    X, y = make_circles(n_samples=10000, noise=0.05, factor=0.5, random_state=42)
    

    #dataset_name = 'rice'  # change to 'bank' for bank dataset
    #X_train, X_test, y_train, y_test = load_dataset_npz(dataset_name)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    n_classes = 2 # BINARY CLASSIFICATION
    clients_numbers = [2, 5, 10] # maybe try 5, 25, 50

    client_server_context = [
        # (FedAvgClient, FedAvgServer),
        # (FedWeightClient, FedWeightServer),
        (FedNovaClient, FedNovaServer)
    ]

    results = pd.DataFrame(columns=[
        'client_type', 'server_type', 'n_clients',
        'train_loss', 'train_acc',
        'test_loss', 'test_acc'
    ])

    for n_clients in clients_numbers:

        clients_subsets, clients_sizes_proportions = get_clients_subsets(
            X_train, y_train, n_clients, n_classes
        )

        for client_type, server_type in client_server_context:

            clients = [
                client_type(X_part, y_part, proportion)
                for (X_part, y_part), proportion 
                in zip(clients_subsets, clients_sizes_proportions)
            ]

            server = server_type(clients)
            server.federated_learning(n_rounds=10)

            train_loss, train_acc = server.evaluate(
                X_train, y_train)
            test_loss, test_acc = server.evaluate(
                X_test, y_test)
            
            results = pd.concat([results, pd.DataFrame([{
                'client_type': client_type.__name__,
                'server_type': server_type.__name__,
                'n_clients': n_clients,
                'train_loss': round(train_loss, 4),
                'train_acc': round(train_acc, 4),
                'test_loss': round(test_loss, 4),
                'test_acc': round(test_acc, 4)
            }])], ignore_index=True)

    results.to_csv('results.csv', index=False)
    print(results)
    print('done')




if __name__ == "__main__":
    main()