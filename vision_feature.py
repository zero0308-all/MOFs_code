import torch 
from torch.utils.data import Dataset, DataLoader
import dgl
from dgl.nn.pytorch.explain import HeteroGNNExplainer
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from captum.attr import IntegratedGradients
import matplotlib.pyplot as plt
import numpy as np
from tool import collate_fn,model_predict
from data import MultiModalDataset
from model import MultiModalModel
from config import Config
import pandas as pd

if __name__ == '__main__':
    opt = Config()
    df = pd.read_excel(opt.excel_path)
    # plt.figure(figsize=(8, 6))
    # sns.boxplot(x=df['Adsorption(mg/g)'])
    # plt.title('Boxplot of Adsorption')
    # plt.show()
    df_without_adsorbates = df.drop(columns=['Adsorbates'])
    correlation_matrix = df_without_adsorbates.corr()
    print(correlation_matrix.iloc[-1])
    # plt.figure(figsize=(12, 8))
    # sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f')
    # plt.title('Correlation Matrix')
    # plt.show()
    