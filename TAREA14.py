import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, recall_score, f1_score
from sklearn.linear_model import LogisticRegression
# =========================
# 1. GENERAR DATASET
# =========================
def generar_dataset_medico(n_samples=1000):
    np.random.seed(42)

    n_sano = int(0.8 * n_samples)
    n_riesgo = int(0.15 * n_samples)
    n_critico = int(0.05 * n_samples)

    y = np.array([0]*n_sano + [1]*n_riesgo + [2]*n_critico)
    np.random.shuffle(y)

    data = []

    for clase in y:
        # Troponina
        if clase == 0:
            troponina = np.random.normal(8, 5)
        elif clase == 1:
            troponina = np.random.normal(30, 10)
        else:
            troponina = np.random.normal(120, 50)
        troponina = max(2, troponina)

        # Presión
        if clase == 0:
            presion = np.random.normal(120, 10)
        elif clase == 1:
            presion = np.random.normal(145, 15)
        else:
            presion = np.random.normal(180, 20)

        # Fibrilación
        fibrilacion = np.random.binomial(1, 0.05 if clase == 0 else (0.2 if clase == 1 else 0.6))

        # Diabetes
        diabetes = np.random.binomial(1, 0.1 if clase == 0 else (0.3 if clase == 1 else 0.5))

        # Tipo dolor
        if clase == 0:
            tipo_dolor = np.random.choice([1, 2], p=[0.7, 0.3])
        elif clase == 1:
            tipo_dolor = np.random.choice([2, 3], p=[0.5, 0.5])
        else:
            tipo_dolor = np.random.choice([3, 4], p=[0.4, 0.6])

        # Edad
        edad = np.random.normal(40 if clase == 0 else (60 if clase == 1 else 70), 10)
        edad = np.clip(edad, 18, 95)

        data.append([troponina, presion, fibrilacion, diabetes, tipo_dolor, edad])

    df = pd.DataFrame(data, columns=[
        "Troponina_T", "Presion_Arterial", "Fibrilacion_V",
        "Diabetes", "Tipo_Dolor", "Edad"
    ])

    return df, y


# =========================
# 2. PREPROCESAMIENTO
# =========================
df, y = generar_dataset_medico()

# One-hot encoding
df = pd.get_dummies(df, columns=["Tipo_Dolor"], drop_first=True)

X = df.values
X = df.values.astype(float)
# Normalización
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

X_mean = X_train.mean(axis=0)
X_std = X_train.std(axis=0) + 1e-8
X_train = (X_train - X_mean) / X_std
X_test = (X_test - X_mean) / X_std

# =========================
# 3. FUNCIONES BASE
# =========================
def softmax(z):
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

def one_hot(y, num_classes):
    return np.eye(num_classes)[y]


# =========================
# 4. LOSS Y GRADIENTE
# =========================
def compute_loss(X, y_onehot, W, reg_type=None, lambda_=0.01, alpha=0.5):
    m = X.shape[0]
    probs = softmax(X @ W)

    loss = -np.sum(y_onehot * np.log(probs + 1e-8)) / m

    if reg_type == "l2":
        loss += lambda_ * np.sum(W**2)
    elif reg_type == "l1":
        loss += lambda_ * np.sum(np.abs(W))
    elif reg_type == "elastic":
        loss += lambda_ * (alpha*np.sum(np.abs(W)) + (1-alpha)*np.sum(W**2))

    return loss


def compute_gradient(X, y_onehot, y, W, reg_type=None, lambda_=0.01, alpha=0.5, class_weights=None):
    m = X.shape[0]
    probs = softmax(X @ W)

    error = probs - y_onehot

    if class_weights is not None:
        weights = np.array([class_weights[yi] for yi in y])
        error = error * weights[:, np.newaxis]

    grad = (X.T @ error) / m

    # Regularización
    if reg_type == "l2":
        grad += 2 * lambda_ * W
    elif reg_type == "l1":
        grad += lambda_ * np.sign(W)
    elif reg_type == "elastic":
        grad += lambda_ * (alpha*np.sign(W) + 2*(1-alpha)*W)

    return grad

# =========================
# PESOS DE CLASE
# =========================
def compute_class_weights(y):
    classes, counts = np.unique(y, return_counts=True)
    total = len(y)

    weights = {}
    for c, count in zip(classes, counts):
        weights[c] = total / count

    return weights

class_weights = compute_class_weights(y_train)
print("Pesos de clase:", class_weights)

# =========================
# MATRIZ DE COSTOS
# =========================
cost_matrix = np.array([
    [0, 1, 2],    # real: sano
    [1, 0, 3],    # real: riesgo
    [50, 10, 0]   # real: crítico
])


# =========================
# 5. ENTRENAMIENTO
# =========================
def train_model(X, y, lr=0.01, epochs=1000, reg_type=None, class_weights=None):
    m, n = X.shape
    k = len(np.unique(y))

    W = np.zeros((n, k))
    y_onehot = one_hot(y, k)

    for i in range(epochs):
        grad = compute_gradient(X, y_onehot, y, W, reg_type, class_weights=class_weights)
        W -= lr * grad

    return W

# =========================
# 6. PREDICCIÓN
# =========================
def predict(X, W):
    probs = softmax(X @ W)
    return np.argmax(probs, axis=1)

def predict_cost_sensitive(X, W, cost_matrix):
    probs = softmax(X @ W)
    n_samples = probs.shape[0]
    n_classes = probs.shape[1]

    y_pred = []

    for i in range(n_samples):
        expected_costs = []

        for j in range(n_classes):  # clase predicha
            cost = 0
            for k in range(n_classes):  # clase real
                cost += probs[i, k] * cost_matrix[k, j]
            expected_costs.append(cost)

        y_pred.append(np.argmin(expected_costs))

    return np.array(y_pred)

# =========================
# COSTO ASIMÉTRICO
# =========================
def costo_total(y_true, y_pred):
    costo = 0

    for yt, yp in zip(y_true, y_pred):

        if yt == 2 and yp != 2:   # FN crítico
            costo += 10

        elif yt != 2 and yp == 2: # FP crítico
            costo += 2

        elif yt == 1 and yp != 1: # error en riesgo
            costo += 3

        elif yt != yp:
            costo += 1

    return costo


# =========================
# 7. MODELOS FROM SCRATCH
# =========================
print("\n===== MODELOS FROM SCRATCH =====\n")

models = {
    "RegLog": None,
    "RegLog-L1": "l1",
    "RegLog-L2": "l2",
    "RegLog-Elastic": "elastic"
}

feature_names = df.columns 

for name, reg in models.items():

    if name == "RegLog-Elastic":
        W = train_model(
            X_train,
            y_train,
            reg_type="elastic",
            class_weights=class_weights
        )

        y_pred = predict_cost_sensitive(X_test, W, cost_matrix)

        importance = np.mean(np.abs(W), axis=1)
        indices = np.argsort(importance)[::-1]

        print("\nImportancia de atributos:")
        for i in indices:
            print(feature_names[i], importance[i])

        import matplotlib.pyplot as plt

        plt.figure(figsize=(10,6))
        plt.barh(feature_names, importance)
        plt.xlabel("Importancia (|coeficientes|)")
        plt.title("Importancia de atributos - RegLog Elastic Net")
        plt.gca().invert_yaxis()
        plt.show()

    else:
        W = train_model(
            X_train,
            y_train,
            reg_type=reg
        )
        y_pred = predict(X_test, W)

    print(f"\n{name}")
    print(classification_report(y_test, y_pred))

    recall = recall_score(y_test, y_pred, average=None)
    f1 = f1_score(y_test, y_pred, average='weighted')
    cost = costo_total(y_test, y_pred)

    print("Recall por clase:", recall)
    print("F1 weighted:", f1)
    print("Costo total:", cost)

    cm = confusion_matrix(y_test, y_pred)
    print("Matriz de confusión:\n", cm)


# =========================
# 8. MODELOS SKLEARN
# =========================
print("\n===== MODELOS SKLEARN =====\n")

sk_models = {
    "RegLog-sk": (None, None),
    "RegLog-L1-sk": ("l1", None),
    "RegLog-L2-sk": ("l2", None),
    "RegLog-Elastic-sk": ("elasticnet", 0.5)
}

for name, (penalty, l1_ratio) in sk_models.items():

    model = LogisticRegression(
        solver="saga",
        penalty=penalty,
        l1_ratio=l1_ratio,
        max_iter=2000
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print(f"\n{name}")
    print(classification_report(y_test, y_pred))
    recall = recall_score(y_test, y_pred, average=None)
    f1 = f1_score(y_test, y_pred, average='weighted')
    cost = costo_total(y_test, y_pred)

    print("Recall por clase:", recall)
    print("F1 weighted:", f1)
    print("Costo total:", cost)

    cm = confusion_matrix(y_test, y_pred)
    print("Matriz de confusión:\n", cm)