import pandas as pd
import pickle

modelo = pickle.load(open('modelo_default.pkl', 'rb'))
colunas = pickle.load(open('colunas.pkl', 'rb'))

#Cria cliente para inferir
cliente = {
    'LIMIT_BAL': 120000,
    'SEX': 'M',
    'EDUCATION': 'Middle School ',
    'MARRIAGE': 'Widowed',
    'AGE': 26,

    'PAY_0': -1,
    'PAY_2': 2,
    'PAY_3': 0,
    'PAY_4': 0,
    'PAY_5': 0,
    'PAY_6': 2,

    'BILL_AMT1': 2682,
    'BILL_AMT2': 1725,
    'BILL_AMT3': 2682,
    'BILL_AMT4': 3272,
    'BILL_AMT5': 3455,
    'BILL_AMT6': 3261,

    'PAY_AMT1': 0,
    'PAY_AMT2': 1000,
    'PAY_AMT3': 1000,
    'PAY_AMT4': 1000,
    'PAY_AMT5': 0,
    'PAY_AMT6': 2000
}

categoricas = ['SEX', 'EDUCATION', 'MARRIAGE']
 
#Monta o vetor de entrada
entrada = {}
for col in colunas:
    #Verifica se é dummy
    coluna_origem = next((cat for cat in categoricas if col.startswith(cat + '_')), None)
    if coluna_origem:
        valor_categoria = col[len(coluna_origem) + 1:]  #Extrai valor após "CAT"
        entrada[col] = 1 if cliente[coluna_origem] == valor_categoria else 0
    else:
        entrada[col] = cliente.get(col, 0)
 
cliente_df = pd.DataFrame([entrada])
 
predicao = modelo.predict(cliente_df)
probabilidades = modelo.predict_proba(cliente_df)
 

#Resultado do cliente
print('Resultado:')
if predicao[0] == 1:
    print('Cliente com risco de inadimplência')
else:
    print('Cliente sem risco de inadimplência')
 
print('\nDistribuição de Probabilidade:')
print(f'Não Default: {probabilidades[0][0]:.4f}')
print(f'Default: {probabilidades[0][1]:.4f}')