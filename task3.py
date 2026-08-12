import pandas as pd
from sklearn.cluster import KMeans

# 1. データの準備（タスク1・2の処理を引き継ぎ）
df = pd.read_csv('pokemon.csv', encoding='utf-16', sep='\t')
if len(df.columns) == 1:
    df = pd.read_csv('pokemon.csv', encoding='utf-16', sep=',')

df.columns = df.columns.str.lower().str.replace('.', '', regex=False).str.replace(' ', '_')
if 'sp_atk' in df.columns:
    df = df.rename(columns={'sp_atk': 'sp_attack', 'sp_def': 'sp_defense'})

target_columns = ['hp', 'attack', 'defense', 'sp_attack', 'sp_defense', 'speed']
X = df[target_columns].dropna()

# 2. k-means法の適用 (タスク2と同じ条件)
kmeans = KMeans(n_clusters=18, random_state=42, n_init=10)
# 各データの所属クラスタIDを新しい列として追加
X['cluster_id'] = kmeans.fit_predict(X)

# 3. 各クラスタの能力値の平均を算出（統計的分析）
# 所属クラスタごとにグループ化し、各能力値の平均を計算（小数第1位で丸める）
cluster_means = X.groupby('cluster_id').mean().round(1)

# 全データを省略せずに表示するための設定
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)

print("--- 各クラスタの能力値平均（予備実験） ---")
print(cluster_means)
print("\n[判定] タスク3（前半）完了: 各クラスタの統計量を出力しました。")