import pandas as pd

xl = pd.ExcelFile('data/raw/alagamentos/Noticias Alagamentos Aju.xlsx')
df = pd.read_excel(xl, sheet_name='Planilha1')

# Descobrir nomes exatos das colunas
print('Nomes exatos das colunas:')
for c in df.columns:
    print(f'  {repr(c)}')

df.columns = df.columns.str.strip()

print('\nNomes depois de strip():')
for c in df.columns:
    print(f'  {repr(c)}')

# Agora tentar acesso
print('\n=== DADOS COMPLETOS ===')
for i, row in df.iterrows():
    tipo = row['Tipo / ocorrência']
    manchete = str(row['Manchete'])[:90]
    data = row['Data']
    print(f'Data: {data} | Tipo: {tipo} | Manchete: {manchete} | Fonte: {row["Fonte"]}')

print('\n\n=== RESUMO ===')
print(f'Total de linhas: {len(df)}')
print(f'Datas únicas: {df["Data"].nunique()}')
print(f'Tipos únicos: {df["Tipo / ocorrência"].nunique()}')
print(f'Fontes únicas: {df["Fonte"].nunique()}')

# Agrupar por tipo
print('\nTipos / ocorrência por data:')
for data in sorted(df['Data'].unique()):
    subset = df[df['Data'] == data]
    tipos = subset['Tipo / ocorrência'].unique()
    contagem = {t: int((subset['Tipo / ocorrência'] == t).sum()) for t in tipos}
    print(f'  {data}: {contagem}')