import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_data(file_path):
    data = np.loadtxt(file_path)
    X = data[:, :-1]
    y = data[:, -1:]
    return train_test_split(X, y, test_size=0.2, random_state=42)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.initializers import HeNormal, GlorotUniform
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers import Adam

def build_model(input_dim, activation='tanh', initializer='glorot_uniform', reg_lambda=0.01, learning_rate=0.01, hidden_neurons=10):
    model = Sequential()
    model.add(Dense(hidden_neurons, activation=activation,
                    kernel_initializer=initializer,
                    kernel_regularizer=l2(reg_lambda),
                    input_shape=(input_dim,)))
    model.add(Dense(1))  # Warstwa wyjściowa (regresja)
    
    model.compile(optimizer=Adam(learning_rate=learning_rate),
                  loss='mse')
    return model
from sklearn.metrics import r2_score, mean_squared_error

def evaluate_model(model, X_train, X_test, y_train, y_test, epochs=100):
    history = model.fit(X_train, y_train, epochs=epochs, verbose=0)
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    return r2, mse, history
from matplotlib.backends.backend_pdf import PdfPages

def save_report_to_pdf(results, filename='report.pdf'):
    with PdfPages(filename) as pdf:
        for result in results:
            fig, ax = plt.subplots()
            ax.plot(result['history'].history['loss'], label='Loss')
            ax.set_title(f"Dane{result['set_id']}.txt\n"
                         f"Activation: {result['activation']}, Init: {result['init']}\n"
                         f"LR: {result['lr']}, Reg: {result['reg']}, Epochs: {result['epochs']}, Neurons: {result['neurons']}\n"
                         f"R²: {result['r2']:.4f}, MSE: {result['mse']:.6f}")
            ax.legend()
            pdf.savefig(fig)
            plt.close()
