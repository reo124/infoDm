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

# 2. 前処理：データの標準化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled_df = pd.DataFrame(X_scaled, columns=target_columns)

# 3. k-means法の適用（k=6）
kmeans = KMeans(n_clusters=6, random_state=42, n_init=10)
# X（元のデータフレーム）にクラスタIDを付与する
X['cluster_id'] = kmeans.fit_predict(X_scaled_df)

# 4. 新たな学習結果（統計量）の出力
cluster_means = X.groupby('cluster_id').mean().round(1)
pd.set_option('display.max_columns', None)

print("--- 各クラスタの能力値平均（標準化・k=6 調整後） ---")
print(cluster_means)

# 5. 散布図の可視化
plt.figure(figsize=(10, 6))
cmap = plt.colormaps.get_cmap('tab10').resampled(6)

scatter = plt.scatter(X['attack'], X['speed'], c=X['cluster_id'], 
                        cmap=cmap, vmin=-0.5, vmax=5.5, 
                        alpha=0.8, edgecolors='w', linewidth=0.5)

plt.title('Pokemon Stats Clustering (k=6, With Standardization)')
plt.xlabel('Attack')
plt.ylabel('Speed')
plt.colorbar(scatter, ticks=range(6), label='Cluster ID')
plt.grid(True, linestyle='--', alpha=0.6)

plt.savefig('task3_scatter.png')
print("\n[判定] タスク3完了: 標準化およびパラメータ最適化(k=6)を施した統計量と散布図を出力しました。")
plt.show()