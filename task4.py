import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# 1. データの準備
df = pd.read_csv('pokemon.csv', encoding='utf-16', sep='\t')
if len(df.columns) == 1:
    df = pd.read_csv('pokemon.csv', encoding='utf-16', sep=',')

df.columns = df.columns.str.lower().str.replace('.', '', regex=False).str.replace(' ', '_')
if 'sp_atk' in df.columns:
    df = df.rename(columns={'sp_atk': 'sp_attack', 'sp_def': 'sp_defense'})

target_columns = ['hp', 'attack', 'defense', 'sp_attack', 'sp_defense', 'speed']
X = df[target_columns].dropna()

# --- ここからタスク4の処理 ---

# 2. ノイズデータの除外（品質向上）
# 6つの能力値の合計（合計種族値）を計算
total_stats = X.sum(axis=1)
# 合計400未満（進化前などの実戦外データ）を除外し、洗練されたデータ群 X_filtered を作成
X_filtered = X[total_stats >= 400].copy()

print(f"ノイズ除外処理完了: {len(X)}件 -> {len(X_filtered)}件に絞り込みました。")

# 3. 前処理：データの標準化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_filtered)
X_scaled_df = pd.DataFrame(X_scaled, columns=target_columns)

# 4. k-means法の適用（パラメータ最適化: k=5）
# ノイズクラスタが1つ減るため、k=5で再学習
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
X_filtered['cluster_id'] = kmeans.fit_predict(X_scaled_df)

# 5. 最終的な統計量の出力
cluster_means = X_filtered.groupby('cluster_id').mean().round(1)
pd.set_option('display.max_columns', None)

print("\n--- 各クラスタの能力値平均（ノイズ除外・標準化・k=5） ---")
print(cluster_means)

# 6. 散布図の可視化
plt.figure(figsize=(10, 6))
cmap = plt.colormaps.get_cmap('tab10').resampled(5)

scatter = plt.scatter(X_filtered['attack'], X_filtered['speed'], c=X_filtered['cluster_id'], 
                        cmap=cmap, vmin=-0.5, vmax=4.5, 
                        alpha=0.8, edgecolors='w', linewidth=0.5)

plt.title('Pokemon Stats Clustering (k=5, Filtered, Standardized)')
plt.xlabel('Attack')
plt.ylabel('Speed')
plt.colorbar(scatter, ticks=range(5), label='Cluster ID')
plt.grid(True, linestyle='--', alpha=0.6)

plt.savefig('task4_scatter.png')
print("\n[判定] タスク4完了: ノイズを除外し、最終的な本実験2の結果を出力しました。")
plt.show()