import pandas as pd

# 1. CSVファイルの読み込み（文字コードとタブ区切りの指定）
try:
    df = pd.read_csv('pokemon.csv', encoding='utf-16', sep='\t')
    
    # 万が一タブ区切りではなくカンマ区切りのUTF-16だった場合のフェイルセーフ
    if len(df.columns) == 1:
        df = pd.read_csv('pokemon.csv', encoding='utf-16', sep=',')
        
except FileNotFoundError:
    print("エラー: 'pokemon.csv' が見つかりません。")
    exit()

# 2. 列名の表記揺れを自動で吸収する処理
df.columns = df.columns.str.lower().str.replace('.', '', regex=False).str.replace(' ', '_')
if 'sp_atk' in df.columns:
    df = df.rename(columns={'sp_atk': 'sp_attack', 'sp_def': 'sp_defense'})

# 3. 6つの基本能力値の列を指定して抽出
target_columns = ['hp', 'attack', 'defense', 'sp_attack', 'sp_defense', 'speed']

try:
    X = df[target_columns]
except KeyError:
    print("【列名エラー】想定外の列名です。実際の列名一覧を確認してください:")
    print(df.columns.tolist())
    exit()

# 4. 欠損値の確認と処理
print("--- 欠損値の確認（処理前） ---")
print(X.isnull().sum())
X = X.dropna()

# 5. 完了報告とデータ確認
print(f"\n[判定] タスク1完了: 欠損値のない純粋な数値配列 (データ数: {X.shape[0]}件, 特徴量: {X.shape[1]}次元) を構築しました。")
print("\n--- 抽出データ（先頭5行） ---")
print(X.head())