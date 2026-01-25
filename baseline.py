import os
import time
import pandas as pd
import tensorflow as tf
from main import load_dataset_npz
from base_classes import get_model_architecture

import os
import time
import pandas as pd
import tensorflow as tf
from main import load_dataset_npz
from base_classes import get_model_architecture

def run_baseline_experiment(dataset_name):
    # 1. Fetch Data using the shared utility
    X_train, X_test, y_train, y_test = load_dataset_npz(dataset_name)
    
    # 2. Setup Model
    model = get_model_architecture(dataset_name)
    model.compile(
        optimizer='sgd',
        loss='binary_crossentropy',
        metrics=['accuracy', 'recall', 'precision']
    )
    
    weights = {0:1.0, 1:5.0}
    # 3. Centralized Training
    print(f"\n--- Training Centralized Baseline: {dataset_name} ---")
    start_time = time.time()
    model.fit(X_train, y_train, epochs=20, batch_size=32, verbose=1, class_weight=weights)
    total_time = time.time() - start_time

    # 4. Evaluate (mimic main.py flow)
    train_metrics = model.evaluate(X_train, y_train, return_dict=True, verbose=0)
    test_metrics = model.evaluate(X_test, y_test, return_dict=True, verbose=0)

    # 5. Format using your specific dict structure
    return {
        'client_type': 'Centralized',
        'server_type': 'Baseline',
        'n_clients': 1,
        'train_loss': round(train_metrics['loss'], 4),
        'train_accuracy': round(train_metrics['accuracy'], 4),
        'train_recall': round(train_metrics['recall'], 4),
        'train_precision': round(train_metrics['precision'], 4),
        'test_loss': round(test_metrics['loss'], 4),
        'test_accuracy': round(test_metrics['accuracy'], 4),
        'test_recall': round(test_metrics['recall'], 4),
        'test_precision': round(test_metrics['precision'], 4),
        'total_time': round(total_time, 2),
        'dataset': dataset_name
    }

if __name__ == "__main__":
    os.makedirs('reports', exist_ok=True)
    all_baseline_results = []

    # Run for both datasets as requested
    for dataset in ['rice', 'bank']:
        result = run_baseline_experiment(dataset)
        all_baseline_results.append(result)

    # Save to CSV
    df = pd.DataFrame(all_baseline_results)
    df.to_csv('reports/centralized_baseline_report.csv', index=False)
    
    print("\n" + "="*30)
    print(df[['dataset', 'test_accuracy', 'test_recall', 'total_time']])
    print("Baseline report saved to reports/centralized_baseline_report.csv")