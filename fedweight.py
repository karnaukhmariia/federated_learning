import tensorflow as tf
from base_classes import Client, Server

class FedWeightClient(Client):
    def __init__(self, X, y, proportion, dataset_name=None):
            super().__init__(X, y, proportion)
            from base_classes import get_model_architecture
            
            self.client_id = f"client_{id(self)}"
            self.losses = []

            architecture = get_model_architecture(dataset_name)
            self.model = tf.keras.models.clone_model(architecture)
            
            self.model.compile(
                optimizer='sgd', 
                loss='sparse_categorical_crossentropy', 
                metrics=['accuracy']
            )

        
    def local_train(self, x_global, time_budget=None, epochs=10):
        self.model.set_weights(x_global)
        history = self.model.fit(self.X, self.y, epochs=epochs, verbose=0)
        self.losses.append(history.history['loss'][-1])
        return self.model.get_weights()
    

class FedWeightServer(Server):
    def federated_learning(self, n_rounds):
        self.initialize() # Global model and optimizer
        
        for r in range(n_rounds):
            local_updates = []
            
            global_weights = self._global_model.get_weights()
            
            for client in self.clients:
                weights = client.local_train(global_weights)
                local_updates.append((weights, client.proportion))
            
            new_global_weights = self.aggregate(local_updates)
            
            self._global_model.set_weights(new_global_weights)
            print(f"Round {r+1} complete.")

    def aggregate(self, local_updates):
        total_proportion = sum(proportion for _, proportion in local_updates)
        
        new_weights = []
        
        all_client_weights = [weights for weights, _ in local_updates]
        all_proportions = [p for _, p in local_updates]
        
        for layer_idx in range(len(all_client_weights[0])):
            layer_weighted_sum = sum(
                all_client_weights[client_idx][layer_idx] * (all_proportions[client_idx] / total_proportion)
                for client_idx in range(len(all_client_weights))
            )
            new_weights.append(layer_weighted_sum)
            
        return new_weights