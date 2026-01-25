from base_classes import Client, Server
from dataclasses import dataclass
import tensorflow as tf
from hyperparams import LEARNING_RATE, BATCH_SIZE, EPOCHS


DTYPE = tf.float32  

class FedRobustClient(Client):

    def __init__(self, X, y, proportion):
        super().__init__(X, y, proportion)

        self.model = None
        self.loss_fn = None
        self.optimizer = None

        self.lambda_diag = tf.Variable(
            tf.ones([X.shape[-1]], dtype=DTYPE),
            trainable=True
        )
        self.delta = tf.Variable(
            tf.zeros([X.shape[-1]], dtype=DTYPE),
            trainable=True
        )

        self.lambda_penalty = 1.0
        self.affine_learning_rate = 1e-2
        self.learning_rate = LEARNING_RATE

        self.dataset = self.get_dataset()

    def get_dataset(self, batch_size=BATCH_SIZE):
        dataset = tf.data.Dataset.from_tensor_slices((tf.cast(self.X, DTYPE), self.y))
        dataset = dataset.shuffle(buffer_size=1000).batch(batch_size)
        return dataset
    
    def affine_transform(self, x):
        '''
        This thing distorts the input and adds bias!
        '''
        return x * self.lambda_diag + self.delta
    
    
    def ascend_affine_params(self, x, y):

        with tf.GradientTape() as tape:
            x_adv = self.affine_transform(x)
            y_pred = self.model(x_adv, training=True)
            loss = self.loss_fn(y, y_pred)

            # this is second and third term of the equation
            penalty = self.lambda_penalty * (
                tf.reduce_sum(tf.square(self.lambda_diag - 1.0)) +
                tf.reduce_sum(tf.square(self.delta))
            )

            adv_objective = loss - penalty

        grads_affine = tape.gradient(
            adv_objective,
            [self.lambda_diag, self.delta]
        )

        # Here we do ascent on affine params
        self.lambda_diag.assign_add(
            self.affine_learning_rate * grads_affine[0]
        )
        self.delta.assign_add(
            self.affine_learning_rate * grads_affine[1]
        )

    def descend_model_params(self, x, y):

        with tf.GradientTape() as tape:
            x_adv = self.affine_transform(x)
            y_pred = self.model(x_adv, training=True)
            loss = self.loss_fn(y, y_pred)

        grads_model = tape.gradient(
            loss,
            self.model.trainable_variables
        )

        for var, grad in zip(self.model.trainable_variables, grads_model):
            var.assign_sub(self.learning_rate * grad)

    def local_train(self, x_global, time_budget=None, epochs=EPOCHS):

        self.model.set_weights(x_global)

        for x, y in self.dataset:
            self.ascend_affine_params(x, y)
            self.descend_model_params(x, y)

        return
        


class FedRobustServer(Server):
    
    def __init__(self, clients, metric='accuracy', learning_rate=0.01):
        super().__init__(clients, metric, learning_rate)

        self.comm_period = 2

        self.initialize()


    def initialize_clients(self):
        for client in self.clients:
            client.model = self._global_model
            client.loss_fn = self.loss_fn
            client.optimizer = self.optimizer

    def federated_learning(self, n_rounds):

        for t in range(n_rounds):
            
            x_global = self._global_model.get_weights()

            for client in self.clients:
                client.local_train(x_global)

            if (t + 1) % self.comm_period == 0:
                self.aggregate() # same as fedavg


    def aggregate(self):
        new_weights = []

        for weights in zip(*[c.model.get_weights() for c in self.clients]):
            new_weights.append(
                tf.reduce_mean(weights, axis=0)
            )

        self._global_model.set_weights(new_weights)
