import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# 1. データの準備
df = pd.read_csv('pokemon.csv', encoding='utf-16', sep='\t')
if len(df.columns) == 1:
    df = pd.read_csv('pokemon.csv', encoding='utf-16', sep=',')

df.columns = df.columns.str.lower().str.replace('.', '', regex=False).str.replace(' ', '_')
if 'sp_atk' in df.columns:
    df = df.rename(columns={'sp_atk': 'sp_attack', 'sp_def': 'sp_defense'})

target_columns = ['hp', 'attack', 'defense', 'sp_attack', 'sp_defense', 'speed']
X = df[target_columns].dropna()

# 2. k-means法の適用
kmeans = KMeans(n_clusters=18, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X)

# 3. 散布図の可視化（カラーバーと目盛りの厳密な調整）
plt.figure(figsize=(10, 6))

# tab20の中から正確に18色だけを抽出して使用する
cmap = plt.colormaps.get_cmap('tab20').resampled(18)

# vminとvmaxを設定し、0から17の値が正確に18色に割り当てられるようにする
scatter = plt.scatter(X['attack'], X['speed'], c=cluster_labels, 
                        cmap=cmap, vmin=-0.5, vmax=17.5, 
                        alpha=0.8, edgecolors='w', linewidth=0.5)

plt.title('Pokemon Stats Clustering (k=18, No Standardization)')
plt.xlabel('Attack')
plt.ylabel('Speed')

# カラーバーの目盛り（ticks）を0から17に強制指定する
cbar = plt.colorbar(scatter, ticks=range(18), label='Cluster ID')
plt.grid(True, linestyle='--', alpha=0.6)

plt.savefig('task2_scatter.png')
print("[判定] タスク2完了: 目盛りと色を18クラスタに完全一致させた散布図を出力しました。")
plt.show()