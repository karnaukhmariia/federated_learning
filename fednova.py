import time
import tensorflow as tf
import numpy as np
from dataclasses import dataclass

from base_classes import Client, Server
from hyperparams import EPOCHS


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

        # right before this there's a broadcast of global weights
        x_global = self.model.get_weights()

        self.tau = 0
        for epoch in range(EPOCHS): # time budget loop
            self.step()

        x_local = self.model.get_weights()

        self.delta = [
            w_local - w_global 
            for w_local, w_global in zip(x_local, x_global)]

    def step(self):
        for x_batch, y_batch in self.dataset:
            with tf.GradientTape() as tape:
                y_pred = self.model(x_batch, training=True)
                loss = self.weighted_loss(y_batch, y_pred)
                self.losses.append(loss.numpy())

            grads = tape.gradient(loss, self.model.trainable_variables)
            self.optimizer.apply_gradients(zip(
                grads, self.model.trainable_variables))
            self.tau += 1


class FedNovaServer(Server):

    def __init__(self, dataset_name, clients, X_train, y_train):
        super().__init__(dataset_name, clients, X_train, y_train)

    def federated_learning(self, round_):

        x_global = self._global_model.get_weights()

        nova_contexts = []
        for client in self.clients:
            
            client.local_train()

            nova_contexts.append(FedNovaContext(
                delta=client.delta,
                tau=client.tau,
                proportion=client.proportion
            ))

        tau_eff = sum(c.proportion * c.tau for c in nova_contexts)
        update = self._nova_aggregate(nova_contexts, tau_eff)
        x_global = [x + tau_eff * u for x, u in zip(x_global, update)]

        self._global_model.set_weights(x_global)


    def _nova_aggregate(self, nova_contexts, tau_eff):
        update = [np.zeros_like(d) for d in nova_contexts[0].delta]
        for c_i in nova_contexts:
            update = self._nova_update(
                update, c_i.delta, c_i.proportion, c_i.tau, tau_eff)
        return update

    def _nova_update(self, x, delta_i, p_i, tau_i, tau_eff):
        update = [
            x_i + tau_eff * p_i * (d_i / tau_i)
            for x_i, d_i in zip(x, delta_i)
        ]
        return update



