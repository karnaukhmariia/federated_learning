import tensorflow as tf
from base_classes import Client, Server

class FedWeightClient(Client):
    def __init__(self, X, y, proportion, dataset_name=None):
            super().__init__(X, y, proportion)
            from base_classes import get_model_architecture
            
            self.client_id = f"client_{id(self)}"
            self.losses = []
            self.dataset_name = dataset_name

            # architecture = get_model_architecture(dataset_name)
            # self.model = tf.keras.models.clone_model(architecture)
            
            # self.model.compile(
            #     optimizer='sgd', 
            #     loss='binary_crossentropy', 
            #     metrics=['accuracy', tf.keras.metrics.Recall(name='recall'), tf.keras.metrics.Precision(name='precision')]
            # )


    def local_train(self, x_global, epochs=1):
        if not hasattr(self.model, '_is_compiled') or not self.model._is_compiled:
            self.model.compile(
        optimizer='sgd', 
        loss='binary_crossentropy', 
        metrics=['accuracy', tf.keras.metrics.Recall(name='recall'), tf.keras.metrics.Precision(name='precision')]
        )


        if not self.model.built:
            self.model.build(input_shape=self.X.shape)

        self.model.set_weights(x_global)
        history = self.model.fit(self.X, self.y, epochs=epochs, verbose=0)
        self.losses.append(history.history['loss'][-1])
        return self.model.get_weights()
    

class FedWeightServer(Server):
    # def __init__(self, dataset_name, clients, X_train, y_train):
    #     super().__init__(dataset_name, clients, X_train, y_train)

    #     self.X_train = X_train
    #     self.y_train = y_train
    #     self.dataset_name = dataset_name
        
    #     # self._global_model.compile(
    #     #     optimizer='sgd', 
    #     #     loss='binary_crossentropy', 
    #     #     metrics=['accuracy', tf.keras.metrics.Recall(name='recall'), tf.keras.metrics.Precision(name='precision')]
    #     # )

    def federated_learning(self, round_):
        
        local_updates = []
        global_weights = self._global_model.get_weights()
        
        for client in self.clients:
            weights = client.local_train(global_weights)
            local_updates.append((weights, client.proportion))
        
        new_global_weights = self.aggregate(local_updates)
        self._global_model.set_weights(new_global_weights)
        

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