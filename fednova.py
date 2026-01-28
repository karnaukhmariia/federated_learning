import time
import tensorflow as tf
import numpy as np
from dataclasses import dataclass

from base_classes import Client, Server
from hyperparams import EPOCHS
from concurrent.futures import ThreadPoolExecutor


@dataclass
class FedNovaContext:
    delta: list
    tau: int
    proportion: float


class FedNovaClient(Client):

    def __init__(self, X, y, proportion):
        super().__init__(X, y, proportion)

        self.delta = None
        self.tau = None
        self.losses = []

    def local_train(self):

        x_global = self.model.get_weights()

        tau = 0
        for epoch in range(3): # paper indicates 5
            for x_batch, y_batch in self.dataset:
                y_batch = tf.reshape(y_batch, (-1, 1))
                with tf.GradientTape() as tape:
                    y_pred = self.model(x_batch, training=True)
                    loss = self.weighted_loss(y_batch, y_pred)
                    self.losses.append(loss.numpy())

                grads = tape.gradient(loss, self.model.trainable_variables)
                self.optimizer.apply_gradients(zip(
                    grads, self.model.trainable_variables))
                tau += 1

        x_local = self.model.get_weights()

        self.delta = [
            w_local - w_global 
            for w_local, w_global in zip(x_local, x_global)]
        self.tau = tau


class FedNovaServer(Server):

    def __init__(self, dataset_name, clients, X_train, y_train):
        super().__init__(dataset_name, clients, X_train, y_train)

    def federated_learning(self, round_):

        def train_and_context(client):
            client.local_train()
            return FedNovaContext(
                delta=client.delta,
                tau=client.tau,
                proportion=client.proportion
            )

        x_global = self._global_model.get_weights()

        with ThreadPoolExecutor() as executor:
            nova_contexts = list(executor.map(train_and_context, self.clients))

         # compute effective step size

        tau_eff = sum(c.proportion * c.tau for c in nova_contexts)
        
        update = self._nova_aggregate(nova_contexts)
        x_global = [x + tau_eff * u for x, u in zip(x_global, update)]

        self._global_model.set_weights(x_global)


    def _nova_aggregate(self, nova_contexts):
        update = [np.zeros_like(d) for d in nova_contexts[0].delta]
        for ci in nova_contexts:
            layer_update = []
            for layer_delta in ci.delta:
                layer_update.append(ci.proportion * (layer_delta / (ci.tau + 1e-8)))  # epsilon to avoid division by zero
            update = [u + lu for u, lu in zip(update, layer_update)]
        return update




