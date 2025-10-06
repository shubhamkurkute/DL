import numpy as np

class NeuralNetwork():
    def __init__(self):
        np.random.seed(2)
        self.synaptic_weights = 2 * np.random.random((3,1)) - 1

    def __tanh(self,x):
        return np.tanh(x)
    
    def __tanh_derivative(self, x):
        return 1 - np.tanh(x)**2
    
    def think(self, inputs):
        return self.__tanh(np.dot(inputs, self.synaptic_weights))
    
    def __train__(self, training_set, training_set_outputs, number_of_training_iter):
        for iteration in range(number_of_training_iter):
            output = self.think(training_set)
            error = training_set_outputs - output
            adjustment = np.dot(training_set.T, error * self.__tanh_derivative(output))
            self.synaptic_weights += adjustment

if __name__ == '__main__':
    neural_network = NeuralNetwork()
    
    print(f'Random Starting weights \n {neural_network.synaptic_weights}')
    training_set_inputs =  np.array([[0,0,1],[1,1,1],[1,0,1],[0,1,1]])
    training_set_outputs =  np.array([[0,1,1,0]]).T

    ## Train the network

    neural_network.__train__(training_set_inputs,training_set_outputs, 10000)
    print(f'New Synaptic Weights after training \n {neural_network.synaptic_weights}')

    # Test the neural network for a new input

    print(neural_network.think(np.array([0,1,1])))
    print(neural_network.think(np.array([1,1,0])))

    