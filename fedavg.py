import time
import tensorflow as tf
import numpy as np
from base_classes import Client, Server
from hyperparams import BATCH_SIZE, EPOCHS


class FedAvgClient(Client):
    def __init__(self, X, y, proportion):
        super().__init__(X, y, proportion)
        self.losses = []
        self.dataset = self.get_dataset()
    
    def get_dataset(self, batch_size=BATCH_SIZE):
            dataset = tf.data.Dataset.from_tensor_slices((self.X, self.y))
            dataset = dataset.shuffle(buffer_size=1000).batch(batch_size)
            return dataset
    def local_train(self):
        # cache global weights to calculate delta later
        x_global = self.model.get_weights()
        self.losses = []
        
        for epoch in range(EPOCHS):
            epoch_loss = tf.keras.metrics.Mean()
            for x_batch, y_batch in self.dataset:
                with tf.GradientTape() as tape:
                    y_pred = self.model(x_batch, training=True)
                    loss = self.loss_fn(y_batch, y_pred)
                
                grads = tape.gradient(loss, self.model.trainable_variables)
                self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
                epoch_loss.update_state(loss)
            
            self.losses.append(epoch_loss.result().numpy())
        
        x_local = self.model.get_weights()
        self.delta = [l - g for l, g in zip(x_local, x_global)]


class FedAvgServer(Server):
    def federated_learning(self, round_):
        client_deltas = []
        client_sizes = []
        
        for client in self.clients:
            client.local_train()
            client_deltas.append(client.delta)
            client_sizes.append(len(client.y))
        
        self._fedavg_aggregate(client_deltas, client_sizes)
    
    def _fedavg_aggregate(self, client_deltas, client_sizes):
        total_size = sum(client_sizes)
        x_global = self._global_model.get_weights()
        
        # compute weighted average of deltas
        aggregated_delta = [
            sum(delta[i] * (size / total_size) for delta, size in zip(client_deltas, client_sizes))
            for i in range(len(x_global))
        ]
        
        new_weights = [g + d for g, d in zip(x_global, aggregated_delta)]
        self._global_model.set_weights(new_weights)