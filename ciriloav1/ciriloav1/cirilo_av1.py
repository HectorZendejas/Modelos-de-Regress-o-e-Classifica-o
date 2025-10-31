import numpy as np
import matplotlib.pyplot as plt

dados = np.loadtxt("ciriloav1/aerogerador.dat")

X_raw = dados[:, 0]  
y = dados[:, 1]       

X = np.column_stack((np.ones(len(X_raw)), X_raw))

plt.scatter(X_raw, y, alpha=0.6)
plt.xlabel("Velocidade do vento")
plt.ylabel("Potência gerada")
plt.title("Dispersão dos dados do aerogerador")
plt.show()

def modelo_media(y_train):
    return np.mean(y_train)

def mqo(X_train, y_train):
    return np.linalg.inv(X_train.T @ X_train) @ (X_train.T @ y_train)

def mqo_ridge(X_train, y_train, lamb):
    p = X_train.shape[1]
    I = np.eye(p)
    I[0, 0] = 0  
    return np.linalg.inv(X_train.T @ X_train + lamb * I) @ (X_train.T @ y_train)

def rss(y_true, y_pred):
    return np.sum((y_true - y_pred) ** 2)

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def monte_carlo_regressao(X, y, R=500, test_size=0.2, lambdas=[0, 0.25, 0.5, 0.75, 1]):
    n = len(y)
    n_test = int(n * test_size)
    
    resultados_rss = {"media": [], "mqo": []}
    resultados_mse = {"media": [], "mqo": []}
    
    for lamb in lambdas:
        resultados_rss[f"ridge_{lamb}"] = []
        resultados_mse[f"ridge_{lamb}"] = []

    for i in range(R):
        if i % 50 == 0:
            print(f"Rodada {i+1}/{R}")
            
        idx = np.random.permutation(n)
        split = int((1-test_size)*n)
        train_idx, test_idx = idx[:split], idx[split:]
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        # Modelo média
        y_pred_media = np.full(len(y_test), modelo_media(y_train))
        resultados_rss["media"].append(rss(y_test, y_pred_media))
        resultados_mse["media"].append(mse(y_test, y_pred_media))

        # MQO
        beta = mqo(X_train, y_train)
        y_pred_mqo = X_test @ beta
        resultados_rss["mqo"].append(rss(y_test, y_pred_mqo))
        resultados_mse["mqo"].append(mse(y_test, y_pred_mqo))

        # MQO regularizado
        for lamb in lambdas:
            beta = mqo_ridge(X_train, y_train, lamb)
            y_pred_ridge = X_test @ beta
            resultados_rss[f"ridge_{lamb}"].append(rss(y_test, y_pred_ridge))
            resultados_mse[f"ridge_{lamb}"].append(mse(y_test, y_pred_ridge))
    
    return resultados_rss, resultados_mse

def resumo_resultados_completo(resultados_rss, resultados_mse, lambdas=[0, 0.25, 0.5, 0.75, 1]):
    print("=" * 100)
    print("DESEMPENHO DOS MODELOS DE REGRESSÃO")
    print("=" * 100)
    print(f"{'Modelo':<25} {'RSS Médio':>12} {'MSE Médio':>12} {'Desvio RSS':>12} {'Desvio MSE':>12} {'Max RSS':>12} {'Min RSS':>12}")
    print("-" * 100)
    
    modelos_ordem = ["media", "mqo"]
    for lamb in lambdas:
        modelos_ordem.append(f"ridge_{lamb}")
    
    nomes = {
        "media": "Média da variável dep.",
        "mqo": "MQO tradicional",
        "ridge_0": "MQO Reg. (λ=0)",
        "ridge_0.25": "MQO Reg. (λ=0.25)",
        "ridge_0.5": "MQO Reg. (λ=0.5)", 
        "ridge_0.75": "MQO Reg. (λ=0.75)",
        "ridge_1": "MQO Reg. (λ=1)"
    }
    
    for modelo in modelos_ordem:
        rss_vals = np.array(resultados_rss[modelo])
        mse_vals = np.array(resultados_mse[modelo])
        
        print(f"{nomes[modelo]:<25} {np.mean(rss_vals):12.2f} {np.mean(mse_vals):12.4f} "
              f"{np.std(rss_vals):12.2f} {np.std(mse_vals):12.4f} "
              f"{np.max(rss_vals):12.2f} {np.min(rss_vals):12.2f}")

resultados_rss, resultados_mse = monte_carlo_regressao(X, y, R=500)
print("\n" + "="*100)
print("RESULTADOS FINAIS - REGRESSÃO")
print("="*100)
resumo_resultados_completo(resultados_rss, resultados_mse)



nomes = {
    "media": "Média da variável dependente",
    "mqo": "MQO tradicional",
    "ridge_0": "MQO regularizado (0)",
    "ridge_0.25": "MQO regularizado (0,25)",
    "ridge_0.5": "MQO regularizado (0,5)",
    "ridge_0.75": "MQO regularizado (0,75)", 
    "ridge_1": "MQO regularizado (1)"
}

modelos_ordem = ["media", "mqo", "ridge_0", "ridge_0.25", "ridge_0.5", "ridge_0.75", "ridge_1"]

for modelo in modelos_ordem:
    valores = np.array(resultados_rss[modelo])
    print(f"{nomes[modelo]:<25} {np.mean(valores):12.2f} {np.std(valores):12.2f} {np.max(valores):12.2f} {np.min(valores):12.2f}")