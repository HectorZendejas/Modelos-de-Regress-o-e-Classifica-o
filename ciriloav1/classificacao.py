import numpy as np
import matplotlib.pyplot as plt


dados = np.loadtxt("ciriloav1/EMGsDataset.csv", delimiter=",")
dados = dados.T
X = dados[:, :2]   
y = dados[:, 2].astype(int)  

print("Dataset shape:", X.shape)
print("Classes encontradas:", np.unique(y))
print("Distribuição das classes:", np.bincount(y)[1:])  

plt.figure(figsize=(10, 6))
plt.scatter(X[:,0], X[:,1], c=y, cmap="tab10", alpha=0.5, s=10)
plt.xlabel("Sensor 1 - Corrugador do Supercílio")
plt.ylabel("Sensor 2 - Zigomático Maior")
plt.title("Dispersão dos sinais EMG por classe")
plt.colorbar(label='Classes: 1=Neutro, 2=Sorriso, 3=Sobrancelhas, 4=Surpreso, 5=Rabugento')
plt.show()


def split_train_test(X, y, test_size=0.2):
    """Divide os dados em treino (80%) e teste (20%)."""
    n = len(y)
    idx = np.random.permutation(n)
    split = int((1-test_size)*n)
    train_idx, test_idx = idx[:split], idx[split:]
    return X[train_idx], y[train_idx], X[test_idx], y[test_idx]

def acuracia(y_true, y_pred):
    """Calcula a acurácia (taxa de acerto)."""
    return np.mean(y_true == y_pred)


# 1) MQO Tradicional
def fit_mqo(X_train, y_train):
    classes = np.unique(y_train)
    Y = np.zeros((len(y_train), len(classes)))
    for i, c in enumerate(classes):
        Y[:, i] = (y_train == c).astype(int)

    Xb = np.column_stack((np.ones(len(X_train)), X_train))

    beta = np.linalg.pinv(Xb.T @ Xb) @ Xb.T @ Y
    return beta, classes

def predict_mqo(X_test, modelo):
    beta, classes = modelo
    Xb = np.column_stack((np.ones(len(X_test)), X_test))
    scores = Xb @ beta
    idx = np.argmax(scores, axis=1)
    return classes[idx]

#2) Gaussiano Tradicional
def fit_gaussiano(X_train, y_train):
    classes = np.unique(y_train)
    modelos = {}
    for c in classes:
        Xc = X_train[y_train == c]
        mu = np.mean(Xc, axis=0)
        cov = np.cov(Xc, rowvar=False)
        cov += np.eye(cov.shape[0]) * 1e-6
        pi = len(Xc) / len(X_train)
        modelos[c] = (mu, cov, pi)
    return modelos

def predict_gaussiano(X_test, modelos):
    preds = []
    for x in X_test:
        scores = {}
        for c, (mu, cov, pi) in modelos.items():
            try:
                det = np.linalg.det(cov)
                inv = np.linalg.inv(cov)
                diff = x - mu
                exponent = -0.5 * diff @ inv @ diff
                prob = pi * np.exp(exponent) / np.sqrt((2*np.pi)**len(x) * det)
                scores[c] = prob
            except:
                scores[c] = 0
        preds.append(max(scores, key=scores.get))
    return np.array(preds)

# 3) Gaussiano com covariâncias iguais
def fit_gaussiano_cov_igual(X_train, y_train):
    classes = np.unique(y_train)
    modelos = {}
    cov_sum = np.zeros((X_train.shape[1], X_train.shape[1]))
    for c in classes:
        Xc = X_train[y_train == c]
        mu = np.mean(Xc, axis=0)
        cov = np.cov(Xc, rowvar=False)
        cov_sum += cov * (len(Xc)-1)
        pi = len(Xc) / len(X_train)
        modelos[c] = (mu, pi)
    cov_eq = cov_sum / (len(X_train)-len(classes))
    cov_eq += np.eye(cov_eq.shape[0]) * 1e-6 
    return modelos, cov_eq

def predict_gaussiano_cov_igual(X_test, modelo):
    modelos, cov = modelo
    preds = []
    try:
        inv = np.linalg.inv(cov)
        det = np.linalg.det(cov)
        for x in X_test:
            scores = {}
            for c, (mu, pi) in modelos.items():
                diff = x - mu
                exponent = -0.5 * diff @ inv @ diff
                prob = pi * np.exp(exponent) / np.sqrt((2*np.pi)**len(x) * det)
                scores[c] = prob
            preds.append(max(scores, key=scores.get))
    except:
       
        preds = np.array([list(modelos.keys())[0]] * len(X_test))
    return np.array(preds)

# 4) Gaussiano com matriz agregada
def fit_gaussiano_agregado(X_train, y_train):
    mu = np.mean(X_train, axis=0)
    cov = np.cov(X_train, rowvar=False)
    cov += np.eye(cov.shape[0]) * 1e-6  # Regularização
    return mu, cov

def predict_gaussiano_agregado(X_test, modelo, y_train):
    mu, cov = modelo
    classes = np.unique(y_train)
    preds = []
    try:
        inv = np.linalg.inv(cov)
        det = np.linalg.det(cov)
        for x in X_test:
            scores = {}
            for c in classes:
                diff = x - mu
                exponent = -0.5 * diff @ inv @ diff
                prob = np.exp(exponent) / np.sqrt((2*np.pi)**len(x) * det)
                scores[c] = prob
            preds.append(max(scores, key=scores.get))
    except:
        preds = np.array([classes[0]] * len(X_test))
    return np.array(preds)

# 5) Naive Bayes
def fit_naive_bayes(X_train, y_train):
    classes = np.unique(y_train)
    modelos = {}
    for c in classes:
        Xc = X_train[y_train == c]
        mu = np.mean(Xc, axis=0)
        var = np.var(Xc, axis=0) + 1e-10  
        pi = len(Xc) / len(X_train)
        modelos[c] = (mu, var, pi)
    return modelos

def predict_naive_bayes(X_test, modelos):
    preds = []
    for x in X_test:
        scores = {}
        for c, (mu, var, pi) in modelos.items():
            prob = pi * np.prod(np.exp(-0.5*((x-mu)**2)/var) / np.sqrt(2*np.pi*var))
            scores[c] = prob
        preds.append(max(scores, key=scores.get))
    return np.array(preds)

# 6) Gaussiano Regularizado 
def fit_gaussiano_reg(X_train, y_train, lamb):
    classes = np.unique(y_train)
    modelos = {}
    for c in classes:
        Xc = X_train[y_train == c]
        mu = np.mean(Xc, axis=0)
        cov = np.cov(Xc, rowvar=False)
        cov_reg = (1-lamb)*cov + lamb*np.eye(cov.shape[0]) * np.trace(cov) / cov.shape[0]
        pi = len(Xc) / len(X_train)
        modelos[c] = (mu, cov_reg, pi)
    return modelos

def predict_gaussiano_reg(X_test, modelos):
    preds = []
    for x in X_test:
        scores = {}
        for c, (mu, cov, pi) in modelos.items():
            try:
                det = np.linalg.det(cov)
                inv = np.linalg.inv(cov)
                diff = x - mu
                exponent = -0.5 * diff @ inv @ diff
                prob = pi * np.exp(exponent) / np.sqrt((2*np.pi)**len(x) * det)
                scores[c] = prob
            except:
                scores[c] = 0
        preds.append(max(scores, key=scores.get))
    return np.array(preds)

def monte_carlo_classificacao(X, y, R=10, test_size=0.2, lambdas=[0, 0.25, 0.5, 0.75, 1]):
    resultados = {
        "mqo": [],
        "gauss_trad": [],
        "gauss_cov_igual": [],
        "gauss_agregado": [],
        "naive_bayes": []
    }
    for lamb in lambdas:
        resultados[f"gauss_reg_{lamb}"] = []

    for i in range(R):
        if i % 2 == 0:
            print(f"Rodada {i+1}/{R}")
            
        X_train, y_train, X_test, y_test = split_train_test(X, y, test_size)

        # MQO
        try:
            modelo = fit_mqo(X_train, y_train)
            y_pred = predict_mqo(X_test, modelo)
            resultados["mqo"].append(acuracia(y_test, y_pred))
        except Exception as e:
            resultados["mqo"].append(0)

        # Gaussiano Tradicional
        try:
            modelo = fit_gaussiano(X_train, y_train)
            y_pred = predict_gaussiano(X_test, modelo)
            resultados["gauss_trad"].append(acuracia(y_test, y_pred))
        except Exception as e:
            resultados["gauss_trad"].append(0)

        # Covariâncias iguais
        try:
            modelo = fit_gaussiano_cov_igual(X_train, y_train)
            y_pred = predict_gaussiano_cov_igual(X_test, modelo)
            resultados["gauss_cov_igual"].append(acuracia(y_test, y_pred))
        except Exception as e:
            resultados["gauss_cov_igual"].append(0)

        # Agregado
        try:
            modelo = fit_gaussiano_agregado(X_train, y_train)
            y_pred = predict_gaussiano_agregado(X_test, modelo, y_train)
            resultados["gauss_agregado"].append(acuracia(y_test, y_pred))
        except Exception as e:
            resultados["gauss_agregado"].append(0)

        # Naive Bayes
        try:
            modelo = fit_naive_bayes(X_train, y_train)
            y_pred = predict_naive_bayes(X_test, modelo)
            resultados["naive_bayes"].append(acuracia(y_test, y_pred))
        except Exception as e:
            resultados["naive_bayes"].append(0)

        # Regularizado (Friedman)
        for lamb in lambdas:
            try:
                modelo = fit_gaussiano_reg(X_train, y_train, lamb)
                y_pred = predict_gaussiano_reg(X_test, modelo)
                resultados[f"gauss_reg_{lamb}"].append(acuracia(y_test, y_pred))
            except Exception as e:
                resultados[f"gauss_reg_{lamb}"].append(0)

    return resultados


def resumo_classificacao_final(resultados):
    nomes = {
        "mqo": "MQO tradicional",
        "gauss_trad": "Classificador Gaussiano Tradicional", 
        "gauss_cov_igual": "Classificador Gaussiano (Cov. Iguais)",
        "gauss_agregado": "Classificador Gaussiano (Cov. Agregada)",
        "naive_bayes": "Classificador de Bayes Ingênuo",
        "gauss_reg_0": "Classificador Gaussiano Regularizado (λ=0)",
        "gauss_reg_0.25": "Classificador Gaussiano Regularizado (λ=0,25)",
        "gauss_reg_0.5": "Classificador Gaussiano Regularizado (λ=0,5)",
        "gauss_reg_0.75": "Classificador Gaussiano Regularizado (λ=0,75)",
        "gauss_reg_1": "Classificador Gaussiano Regularizado (λ=1)"
    }
    
    print(f"{'Modelos':<50} {'Média':>8} {'Desvio-Padrão':>14} {'Maior Valor':>12} {'Menor Valor':>12}")
    print("=" * 100)
    
    modelos_ordem = [
        "mqo", "gauss_trad", "gauss_cov_igual", "gauss_agregado", 
        "naive_bayes", "gauss_reg_0.25", "gauss_reg_0.5", "gauss_reg_0.75"
    ]
    
    for modelo in modelos_ordem:
        valores = np.array(resultados[modelo])
        if len(valores) > 0:
            print(f"{nomes[modelo]:<50} {np.mean(valores):8.4f} {np.std(valores):14.4f} {np.max(valores):12.4f} {np.min(valores):12.4f}")


if __name__ == "__main__":
    print("Dataset shape:", X.shape)
    print("Classes encontradas:", np.unique(y))
    print("Distribuição das classes:", np.bincount(y)[1:])
    
    resultados = monte_carlo_classificacao(X, y, R=500)  #  trocar para 500
    
    print("\nRESULTADOS FINAIS - CLASSIFICAÇÃO")
    resumo_classificacao_final(resultados)