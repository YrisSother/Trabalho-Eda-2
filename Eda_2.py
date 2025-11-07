import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import missingno as msno
import subprocess

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, LabelEncoder

plt.rcParams['figure.figsize'] = (10,6)
sns.set_style('whitegrid')
pd.set_option('display.max_columns', 200)
pd.set_option('display.width', 120)

file = 'data.csv'

try:
    df = pd.read_csv(file, low_memory=False)
except FileNotFoundError:
    print(f"ERRO: Arquivo '{file}' não encontrado. Certifique-se de que ele está no diretório correto.")
    exit()

df_original = df.copy()
print("Dimensão inicial:", df.shape)
display(df.head())

possible_ids = [c for c in df.columns if c.lower() in ['id','id_','idx','index']]
print("Possíveis Ids:", possible_ids)

if 'Id' in df.columns:
    print('Id é única?', df['Id'].is_unique)
    ids = df['Id'].copy()
    df.drop(columns=['Id'], inplace=True)
    
dup_count = df.duplicated().sum()
print("Duplicatas:", dup_count)
if dup_count>0:
    df = df.drop_duplicates().reset_index(drop=True)
    print("Removidas. Nova dimensão:", df.shape)

date_cols = [c for c in df.columns if 'date' in c.lower() or 'data' in c.lower()]
for c in date_cols:
    df[c] = pd.to_datetime(df[c], errors='coerce') 

num_cols = df.select_dtypes(include=['int64','float64']).columns.tolist()
cat_cols = df.select_dtypes(include=['object','category','bool']).columns.tolist()

for c in cat_cols:
    if df[c].nunique() <= 20 and df[c].dtype == 'object': 
        df[c] = df[c].astype('category')
        
num_cols = df.select_dtypes(include=['int64','float64']).columns.tolist()
cat_cols = df.select_dtypes(include=['object','category','bool']).columns.tolist()

print("\nIniciando Imputação de Nulos...")

num_imputer = SimpleImputer(strategy='median')
df[num_cols] = pd.DataFrame(num_imputer.fit_transform(df[num_cols]), columns=num_cols)

cat_imputer = SimpleImputer(strategy='most_frequent')
df[cat_cols] = pd.DataFrame(cat_imputer.fit_transform(df[cat_cols]), columns=cat_cols)
df[cat_cols] = df[cat_cols].astype('object') 

for col in [c for c in df_original.columns if c in df.columns and c not in date_cols]:
    if col == 'col_que_tem_significado': 
        df[f'{col}_was_missing'] = df_original[col].isnull().astype(int)

missing_after_impute = df.isnull().sum().sum()
print(f"Total de nulos após imputação: {missing_after_impute}")

stats = df[num_cols].describe().T
stats['skew'] = df[num_cols].skew()
stats['kurtosis'] = df[num_cols].kurtosis()
display(stats.sort_values('std', ascending=False).head(20))

def outlier_bounds(s):
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5*iqr, q3 + 1.5*iqr

outlier_info = {}
for col in num_cols:
    lo, hi = outlier_bounds(df[col])
    outlier_count = df[(df[col] < lo) | (df[col] > hi)].shape[0]
    outlier_info[col] = outlier_count

print("\nTop 10 Colunas com mais Outliers (pelo método IQR):")
print(sorted(outlier_info.items(), key=lambda x: x[1], reverse=True)[:10])

corr = df[num_cols].corr()
plt.figure(figsize=(12,10))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Mapa de Calor da Correlação')
plt.show()

target = 'target_col'

small_card = [c for c in cat_cols if df[c].nunique() <= 10]
big_card = [c for c in cat_cols if df[c].nunique() > 10]

df = pd.get_dummies(df, columns=small_card, drop_first=True)

for c in big_card:
    freq = df[c].value_counts(normalize=True)
    df[f'{c}_freq_enc'] = df[c].map(freq)
    df.drop(columns=[c], inplace=True) 

date_cols_present = [c for c in df.columns if df[c].dtype == 'datetime64[ns]']
if date_cols_present:
    for c in date_cols_present:
        if c != target: 
            df[f'{c}_year'] = df[c].dt.year
            df[f'{c}_month'] = df[c].dt.month
            df[f'{c}_weekday'] = df[c].dt.weekday
            df.drop(columns=[c], inplace=True) 

scaler = StandardScaler()
cols_to_scale = [c for c in df.select_dtypes(include=['int64','float64','uint8']).columns if c != target]

if cols_to_scale:
    df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])
    print("\nEscalonamento (StandardScaler) aplicado em colunas numéricas.")
else:
    print("\nNenhuma coluna numérica para escalonamento (além do target, se presente).")

from sklearn.decomposition import PCA
pca = PCA(n_components=0.95) 

numerical_cols_for_pca = df.select_dtypes(include=[np.number]).columns
features_for_pca = [c for c in numerical_cols_for_pca if c != target]

X = df[features_for_pca].fillna(0)
print(f"\nDimensões antes do PCA: {X.shape}")

if X.shape[0] > 0 and X.shape[1] > 0:
    X_pca = pca.fit_transform(X)
    print(f"Componentes após PCA (95% variância): {pca.n_components_}")
else:
    print("Dados insuficientes/vazios para PCA.")
    
df_sample = df.sample(n=20000, random_state=42) if df.shape[0] > 20000 else df.copy()

print(f"\nDataset Final: {df.shape}")
df.to_csv('dataset_limpo.csv', index=False)
print("Dataset limpo salvo em 'dataset_limpo.csv'")

try:
    subprocess.run(['jupyter', 'nbconvert', '--to', 'html', 'nome_do_notebook.ipynb'], check=True)
    print("Notebook convertido para HTML com sucesso.")
except Exception as e:
    printf ("A conversão do notebook")