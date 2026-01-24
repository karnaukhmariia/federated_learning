from abc import ABC, abstractmethod
# from pyexpat import model
import tensorflow as tf
import numpy as np
import uuid

class TrainContext:
    def __init__(self, model, loss_fn, optimizer):
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer


class Client(ABC):

    def __init__(self, X, y, proportion):
        self.client_id = uuid.uuid4()
        self.X = X
        self.y = y
        self.proportion = proportion

        self.delta = None
        self.tau = None

        self.model = None
        self.loss_fn = None
        self.optimizer = None

    def local_train(self, x_global, epochs=10):

        self.model.set_weights(x_global)
        
        tau = 0
        for epoch in range(epochs): # time budget loop
            with tf.GradientTape() as tape:
                y_pred = self.model(self.X, training=True)
                loss = self.loss_fn(self.y, y_pred)

            grads = tape.gradient(loss, self.model.trainable_variables)
            self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
            tau += 1

        x_local = self.model.get_weights()

        delta = [
            w_local - w_global 
            for w_local, w_global in zip(x_local, x_global)]
        tau = tau

        return delta, tau, self.proportion


class Server:

    def __init__(self, clients, metric='accuracy', learning_rate=0.01):
        self.clients = clients
        self.metric = metric    
        self.learning_rate = learning_rate
        
        self.global_model = None
        self.loss_fn = None
        self.optimizer = None

        self.initialize()

    def initialize(self):

        self.loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False)
        self.optimizer = tf.keras.optimizers.SGD(learning_rate=self.learning_rate)

        self.global_model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(2,)),
            tf.keras.layers.Dense(16, activation='relu'),
            tf.keras.layers.Dense(2, activation='softmax')
        ])

        self.initialize_clients()

        self.global_model.compile(
            loss=self.loss_fn,
            optimizer=self.optimizer,
            metrics=[self.metric]
        )
    
    def initialize_clients(self):
        for client in self.clients:
            client.model = self.global_model
            client.loss_fn = self.loss_fn
            client.optimizer = self.optimizer

    def federated_learning(self, n_rounds):

        for round_ in range(n_rounds):
             
            x_global = self.global_model.get_weights()

            p = [] # client sizes
            deltas = []
            taus = []
            for client in self.clients:

                delta, tau, proportion = client.local_train(x_global)

                p.append(proportion)
                deltas.append(delta)
                taus.append(tau)

            tau_eff = sum(p_i * tau_i for p_i, tau_i in zip(p, taus))

            # FedNova aggregation
            update = 0
            update = [np.zeros_like(d) for d in deltas[0]]
            for p_i, delta_i, tau_i in zip(p, deltas, taus):
                update = [u + p_i * (d / tau_i) for u, d in zip(update, delta_i)]

            x_global = [x + tau_eff * u for x, u in zip(x_global, update)]
            self.global_model.set_weights(x_global)

        



# start = time.time()
# while time.time() - start < time_budget:
#     batch = next(local_data)
#     x = optimizer_step(x)
#     tau += 1


