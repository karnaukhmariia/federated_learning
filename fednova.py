from base_classes import Client, Server
from dataclasses import dataclass
# from pyexpat import model
import tensorflow as tf
import numpy as np
import time
from hyperparams import LEARNING_RATE, BATCH_SIZE, EPOCHS



@dataclass
class FedNovaContext:
    delta: list
    tau: int
    proportion: float



class FedNovaClient(Client):

    def __init__(self, X, y, proportion, time_budget=None):
        super().__init__(X, y, proportion)

        self.delta = None
        self.tau = None
        self.time_budget = time_budget

        self.model = None
        self.loss_fn = None
        self.optimizer = None

        self.delta = None
        self.tau = None

        self.dataset = self.get_dataset()

    def get_dataset(self, batch_size=BATCH_SIZE):
        dataset = tf.data.Dataset.from_tensor_slices((self.X, self.y))
        dataset = dataset.shuffle(buffer_size=1000).batch(batch_size)
        return dataset

    def local_train(self, x_global, time_budget=None, epochs=EPOCHS):

        self.model.set_weights(x_global)
        
        self.tau = 0

        if self.time_budget is not None:
            start = time.time()
            while time.time() - start < self.time_budget:
                self.step()
                self.tau += 1
        
        else:
            for epoch in range(epochs): # time budget loop
                self.step()
                self.tau += 1

        x_local = self.model.get_weights()

        self.delta = [
            w_local - w_global 
            for w_local, w_global in zip(x_local, x_global)]

        return

    def step(self):
        for x_batch, y_batch in self.dataset:
            with tf.GradientTape() as tape:
                y_pred = self.model(x_batch, training=True)
                loss = self.loss_fn(y_batch, y_pred)

            grads = tape.gradient(loss, self.model.trainable_variables)
            self.optimizer.apply_gradients(zip(
                grads, self.model.trainable_variables))


class FedNovaServer(Server):

    def __init__(self, clients, metric='accuracy', learning_rate=LEARNING_RATE):
        super().__init__(clients, metric, learning_rate)
        
        self._global_model = None
        self.loss_fn = None
        self.optimizer = None

        self.initialize()


    def initialize_clients(self):
        for client in self.clients:
            client.model = self._global_model
            client.loss_fn = self.loss_fn
            client.optimizer = self.optimizer

    def federated_learning(self, n_rounds):

        for round_ in range(n_rounds):
             
            x_global = self._global_model.get_weights()

            nova_contexts = []
            for client in self.clients:
                client.local_train(x_global)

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

    def _nova_update(self, x, delta_i, p_i, tau_i, tau):
        update = [
            x_i + tau * p_i * (d_i / tau_i)
            for x_i, d_i in zip(x, delta_i)
        ]
        return update



