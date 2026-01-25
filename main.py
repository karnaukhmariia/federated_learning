import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf

from fedweight import FedWeightClient, FedWeightServer
from fednova import FedNovaClient, FedNovaServer
from fedrobust import FedRobustClient, FedRobustServer
from utils import get_clients_subsets, make_circles, train_test_split
import pandas as pd
import time

from hyperparams import N_ROUNDS
import numpy as np


def load_dataset_npz(dataset_name):    
    if dataset_name == 'rice':
        npz_path = 'data/processed/preprocessed_rice.npz'
    elif dataset_name == 'bank':
        npz_path = 'data/processed/preprocessed_bank.npz'
    else:
        X, y = make_circles(n_samples=5000, noise=0.05, factor=0.5, random_state=42)
        y_onehot = tf.keras.utils.to_categorical(y, num_classes=2)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_onehot, test_size=0.2, random_state=42, stratify=y
        )
        return X_train, X_test, y_train, y_test
        # raise ValueError(f"Unknown dataset: {dataset_name}")
    
    data = np.load(npz_path)
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    
    print(f"{dataset_name}: Train={X_train.shape}, Test={X_test.shape}")
    
    return X_train, X_test, y_train, y_test

def main(dataset_name):

    # FETCH DATA
    X_train, X_test, y_train, y_test = load_dataset_npz(dataset_name)


    n_classes = 2 # BINARY CLASSIFICATION
    clients_numbers = [5] # maybe try 5, 25, 50

    client_server_context = [
        # (FedAvgClient, FedAvgServer),
        (FedWeightClient, FedWeightServer),
        #(FedRobustClient, FedRobustServer),
        #(FedNovaClient, FedNovaServer),
    ]

    final_metrics_report = pd.DataFrame(columns=[
        'client_type', 'server_type', 'n_clients'
        , 'train_loss', 'train_accuracy', 'train_recall', 'train_precision'
        , 'test_loss', 'test_accuracy', 'test_recall', 'test_precision'
        , 'total_time'
    ])

    client_losses_report = pd.DataFrame(columns=[
        'client_type','client_id', 'loss'])
    
    rounds_losses_report = pd.DataFrame(columns=[
        'server_type','round', 'loss', 'recall'])

    for n_clients in clients_numbers:

        clients_subsets, clients_sizes_proportions = get_clients_subsets(
            X_train, y_train, n_clients, n_classes
        )

        for client_type, server_type in client_server_context:
            
            print(f'''
            Starting experiment 
                dataset: {dataset_name} 
                algorithm: {server_type.__name__}
                clients: {n_clients} clients
            ''')

            clients = [
                client_type(X_part, y_part, proportion)
                for (X_part, y_part), proportion 
                in zip(clients_subsets, clients_sizes_proportions)
            ]

            server = server_type(dataset_name,clients, X_train, y_train)
            start_time = time.time()
            server.global_train(n_rounds=N_ROUNDS)
            total_time = time.time() - start_time
            print(f'Experiment done in {total_time:.2f} seconds.')

            train_metrics = server.evaluate(
                X_train, y_train)
            test_metrics = server.evaluate(
                X_test, y_test)
            
            client_losses_report = pd.concat([
                client_losses_report
                , pd.DataFrame([{
                    'client_type': client_type.__name__,
                    'client_id': client.client_id,
                    'loss': client.losses
                    } for client in clients
                ])], ignore_index=True)
            client_losses_report = client_losses_report\
                .explode('loss').reset_index(drop=True)


            rounds_losses_report = pd.concat([
                rounds_losses_report
                , pd.DataFrame(server.rounds_report)
            ], ignore_index=True)


            final_metrics_report = pd.concat([
                final_metrics_report
                , pd.DataFrame([
                    get_metrics_dict(
                        client_type
                        , server_type
                        , n_clients
                        , train_metrics
                        , test_metrics
                        , total_time
                    )])
            ], ignore_index=True)

    print(final_metrics_report)
    
    final_metrics_report.to_csv(f'reports/{dataset_name}_final_metrics_report.csv', index=False)
    client_losses_report.to_csv(f'reports/{dataset_name}_client_losses_report.csv', index=False)
    rounds_losses_report.to_csv(f'reports/{dataset_name}_rounds_losses_report.csv', index=False)
    
    print('done')


def get_metrics_dict(client_type, server_type, n_clients, train_metrics, test_metrics, total_time):
    return {
        'client_type': client_type.__name__,
        'server_type': server_type.__name__,
        'n_clients': n_clients,
        'train_loss': round(train_metrics['loss'], 4),
        'train_accuracy': round(train_metrics['accuracy'], 4),
        'train_recall': round(train_metrics['recall'], 4),
        'train_precision': round(train_metrics['precision'], 4),
        'test_loss': round(test_metrics['loss'], 4),
        'test_accuracy': round(test_metrics['accuracy'], 4),
        'test_recall': round(test_metrics['recall'], 4),
        'test_precision': round(test_metrics['precision'], 4),
        'total_time': round(total_time, 2)
    }


if __name__ == "__main__":
    main('rice')
    # main('bank')