import numpy as np 
import torch
from tqdm import tqdm
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')




def mapping(data,plot):
    tsne=TSNE(n_components=3,random_state=42, perplexity=min(50,data.shape[0]-1))
    data_3d=tsne.fit_transform(data)

    fig=plt.figure(figsize=(10,6))
    ax=fig.add_subplot(111,projection='3d')


    colors=plt.cm.rainbow(np.linspace(0,1,len(data_3d)))
    for idx, point in zip(range(len(data_3d,data_3d))):
        ax.scatter(point[0],point[1],point[2],color=colors[idx],label=f'{plot}{idx+1}')
    ax.set_xlabel('Tsne component 1 ')
    ax.set_ylabel('Tsne component 2')
    ax.set_zlabel('Tsne component 3')
    plt.title('3D t-SNE Visualization of '+ plot +' Embeddings')
    plt.legend(title=plot +'Index',bbox_of_anchor=(1,05,1),loc='upper_left')
    plt.show()
     
