import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

class NeuralNetworkRegression:
    def __init__(self, input_size, hidden_size, output_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.weights_input_hidden = np.random.randn(input_size, hidden_size)
        self.weights_hidden_output = np.random.randn(hidden_size, output_size)
        self.bias_hidden = np.zeros(hidden_size)
        self.bias_output = np.zeros(output_size)
        self.history_mse = []
        self.history_r2 = []
    
    def tanh(self, x):
        return np.tanh(x)
    
    def tanh_derivative(self, x):
        return 1 - np.tanh(x) ** 2
    
    def forward(self, X):
        self.hidden_input = np.dot(X, self.weights_input_hidden) + self.bias_hidden
        self.hidden_output = self.tanh(self.hidden_input)
        self.output_input = np.dot(self.hidden_output, self.weights_hidden_output) + self.bias_output
        return self.tanh(self.output_input)
    
    def backward(self, X, y, output, learning_rate, reg_lambda):
        output_error = y - output
        output_delta = output_error * self.tanh_derivative(self.output_input)
        
        hidden_error = np.dot(output_delta, self.weights_hidden_output.T)
        hidden_delta = hidden_error * self.tanh_derivative(self.hidden_input)

        gradient_hidden_output = np.dot(self.hidden_output.T, output_delta)
        gradient_input_hidden = np.dot(X.T, hidden_delta)
        
        self.weights_hidden_output += (gradient_hidden_output - reg_lambda * self.weights_hidden_output) * learning_rate
        self.weights_input_hidden += (gradient_input_hidden - reg_lambda * self.weights_input_hidden) * learning_rate
        self.bias_output += np.sum(output_delta, axis=0) * learning_rate
        self.bias_hidden += np.sum(hidden_delta, axis=0) * learning_rate
        
    def train(self, X, y, epochs, learning_rate, reg_lambda):
        print("Start training neural network with tanh activation")
        for epoch in range(1, epochs):
            output = self.forward(X)
            self.backward(X, y, output, learning_rate, reg_lambda)
            if epoch % (epochs // 10) == 0:
                print(f"[%] {epoch/epochs}")
            mse = mean_squared_error(y, output)
            r2 = r2_score(y, output)
            self.history_mse.append(mse)
            self.history_r2.append(r2)
            if r2 >= 0.95:
                print("Training stopped, R^2 score reached 0.95")
                break

# Pobieranie aktualnej daty i godziny
now = datetime.now()
XX = 7

# Wczytanie danych z pliku
with open(f"Dane/dane{XX}.txt", "r") as file:
    data = file.readlines()

x_data, y_data = zip(*[map(float, line.split()) for line in data])

# Normalizacja danych
scaler = MinMaxScaler()
X_data_normalized = scaler.fit_transform(np.array(x_data).reshape(-1, 1))
y_data_normalized = scaler.fit_transform(np.array(y_data).reshape(-1, 1))

# Podział danych na zbiór treningowy i testowy
X_train, X_test, y_train, y_test = train_test_split(X_data_normalized, y_data_normalized, test_size=0.2, random_state=42)

# Inicjalizacja i trenowanie sieci neuronowej
input_size = 1
hidden_size = 300
output_size = 1
epochs = 30000
learning_rate = 0.001
reg_lambda = 0.01
nn = NeuralNetworkRegression(input_size, hidden_size, output_size)
nn.train(X_train, y_train, epochs=epochs, learning_rate=learning_rate, reg_lambda=reg_lambda)

# Przewidywania
output_train = nn.forward(X_train)
output_test = nn.forward(X_test)

# Wyniki
final_mse = nn.history_mse[-1]
final_r2 = nn.history_r2[-1]

# Wykresy
plt.rcParams.update({'font.size': 16})
plt.figure(figsize=(15, 10))
plt.subplot(2, 2, 1)
plt.scatter(range(len(nn.history_mse)), nn.history_mse, marker='.')
plt.ylabel('MSE')
plt.title(f'MSE vs. Epochs, Final MSE: {round(final_mse, 3)}')
plt.ylim(0, 0.2)

plt.subplot(2, 2, 2)
plt.scatter(range(len(nn.history_r2)), nn.history_r2, marker='.')
plt.xlabel('Epochs')
plt.ylabel('R^2')
plt.title(f'R^2 vs. Epochs, Final R^2: {round(final_r2, 2)}')
plt.ylim(0, 1)

plt.subplot(2, 2, 3)
plt.scatter(X_train, y_train, color='blue', label='Training Data')
plt.scatter(X_test, y_test, color='red', label='Test Data')
plt.scatter(X_train, output_train, color='green', label='Predictions', marker='s')
plt.scatter(X_test, output_test, color='green', label='Predictions', marker='x')
plt.xlabel('X')
plt.ylabel('Y')
plt.title(f'Neurons={hidden_size}, Epochs={len(nn.history_r2)}, learn_r={learning_rate}, lambda={reg_lambda}')
plt.legend()

# Zapis wykresu
nazwa_pliku = now.strftime(f'DataSet_{XX}_tanh.png')
plt.savefig(nazwa_pliku)
plt.show()
