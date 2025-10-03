import os 
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import dgl
from config import Config
from tool import parse_mol2,create_graph,collate_fn,smiles_to_atom_pair_fingerprint,smiles_to_maccs_fingerprint,smiles_to_morgan_fingerprint,smiles_to_rdkit_fingerprint,smiles_to_topological_fingerprint
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import dgl
import dgl.nn.pytorch as dglnn
from dgl.nn.pytorch.conv import GraphConv,GATConv
import numpy as np
import time
from sklearn.ensemble import RandomForestRegressor
from joblib import dump, load
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score,mean_absolute_percentage_error
from tool import collate_fn,model_predict,draw_loss,get_R2_RMSE,visualize_graph_bymodel
from RF import MyData
from data import MultiModalDataset
from model import MultiModalModel
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
import dgl.nn.pytorch as dglnn
from dgl.nn.pytorch.conv import GraphConv,GATConv
import numpy as np
import time
# 图神经网络（GNN）
class GNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(GNN, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, graph, feat):
        node_features = feat
        edge_features = graph.edata['feat']
        with graph.local_scope():
            graph.ndata['h'] = node_features
            graph.edata['h'] = edge_features
            graph.update_all(message_func=dgl.function.u_add_e('h', 'h', 'm'), reduce_func=dgl.function.sum('m', 'h'))
            h = graph.ndata['h']
        
        # 2. 使用线性层进行处理
        h = F.relu(self.fc1(h))
        h = self.fc2(h)

        return h

class GCNN(nn.Module):
    def __init__(self,input_dim, hidden_dim, output_dim) -> None:
        super(GCNN, self).__init__()
        self.conv1 = GraphConv(input_dim, hidden_dim)
        self.conv2 = GraphConv(hidden_dim, output_dim)

    def forward(self, graph, features):
        graph = dgl.add_self_loop(graph)
        # 第一层图卷积
        x = self.conv1(graph, features)
        x = torch.relu(x)
        # 第二层图卷积
        x = self.conv2(graph, x)
        return x
    
class GACNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_heads) -> None:
        super(GACNN,self).__init__()
        self.layer1 = GATConv(input_dim, hidden_dim, num_heads)
        self.layer2 = GATConv(hidden_dim * num_heads, output_dim, 1)

    def forward(self, graph, features):
        # 第一层 GAT
        graph = dgl.add_self_loop(graph)
        x = self.layer1(graph, features)
        # print(x.shape)
        x = torch.flatten(x, start_dim=1)  # 合并多头注意力的输出
        # print(x.shape)
        # 第二层 GAT
        x = self.layer2(graph, x)
        x = torch.squeeze(x, dim=1) 
        return x
class NN(nn.Module):
    def __init__(self, fc_input_dim, fc_hidden_dim, fc_output_dim) -> None:
        super(NN,self).__init__()
        self.fc1 = nn.Linear(fc_input_dim, fc_hidden_dim)
        self.fc2 = nn.Linear(fc_hidden_dim, fc_output_dim)
        pass
    def forward(self,x):
        # print("the shape of non_graph is", x.shape)
        x = F.relu(self.fc1(x))
        return self.fc2(x)
class MultimodalAttentionFusionWithResidual(nn.Module):
    def __init__(self, input_dim1, input_dim2, embed_dim=128, num_heads=4):
        """
        带残差连接的多模态多头注意力融合
        
        """
        super().__init__()
        input_dims = [input_dim1,input_dim2]
        self.num_modalities = len(input_dims)
        
        # 特征投影层
        self.projections = nn.ModuleList([
            nn.Linear(dim, embed_dim) for dim in input_dims
        ])
        
        # 多头注意力层
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=False
        )
        
        # 残差相关组件
        self.layer_norm_after_attn = nn.LayerNorm(embed_dim)  # 三维输入兼容
        self.final_layer_norm = nn.LayerNorm(embed_dim)
        self.fc = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(0.1)  # 可选dropout

    def forward(self, modality_features):
        # 1. 特征投影
        projected = [proj(feat) for proj, feat in zip(self.projections, modality_features)]
        
        # 2. 堆叠为序列格式 (num_modalities, batch_size, embed_dim)
        stacked = torch.stack(projected, dim=0)
        
        # 3. 应用多头注意力
        attn_output, _ = self.multihead_attn(
            query=stacked,
            key=stacked,
            value=stacked
        )
        
        # 4. 残差连接 + LayerNorm
        attn_output = self.layer_norm_after_attn(attn_output + stacked)
        
        # 5. 特征聚合（平均池化）
        fused = torch.mean(attn_output, dim=0)
        
        # 6. 最终处理（含残差）
        residual = fused  # 保存原始融合结果
        fused = self.fc(self.dropout(fused))
        fused = self.final_layer_norm(fused + residual)  # 残差连接
        
        return fused
    
# 多模态模型：图卷积网络 + 全连接神经网络,使用多头注意力机制融合
class GCNNNN(nn.Module):
    def __init__(self, graph_input_dim, graph_hidden_dim, graph_output_dim, fc_input_dim, fc_hidden_dim, fc_output_dim,embed_dim=128, num_heads=4):
        super(GCNNNN, self).__init__()
        
        # 图卷积网络部分
        self.gnn = GCNN(graph_input_dim, graph_hidden_dim, graph_output_dim)
        self.nn = NN(fc_input_dim, fc_hidden_dim, fc_output_dim)
        # # 全连接网络部分（用于非图数据：数值特征 + SMILES特征）
        # self.fc1 = nn.Linear(fc_input_dim, fc_hidden_dim)
        # self.fc2 = nn.Linear(fc_hidden_dim, fc_output_dim)
        
        # 最终的特征融合部分
        self.mulattfusion = MultimodalAttentionFusionWithResidual(input_dim1=graph_output_dim,input_dim2=fc_output_dim,embed_dim=embed_dim,num_heads=num_heads)
        self.fc3 = nn.Linear(embed_dim, 1)  # 预测目标值

    def forward(self, graph,  non_graph_features,atoms_type, node_indices=None):
        
        batched_graph = graph # 批处理多个图
        batched_graph_output = self.gnn(batched_graph, batched_graph.ndata['feat'])
        
        # 对于每个图，将其节点的特征进行平均（即池化）
        graph_output = batched_graph_output.split(batched_graph.batch_num_nodes().tolist()) # 按图划分
        graph_output = [g.mean(dim=0) for g in graph_output]  # 每个图的节点特征取平均
        graph_output = torch.stack(graph_output)  # 将所有图的输出合并成一个张量
        
        # 2. 处理非图数据：全连接网络
        
        non_graph_output = self.nn(non_graph_features)
        
        # print("the shape of graph is:",graph_output.shape)
        # print("the shape of non_graph is:", non_graph_output.shape)
        # 3. 特征融合：将图特征和非图特征拼接
        combined_features = self.mulattfusion([graph_output,non_graph_output])

        # 4. 最终输出：预测目标
        prediction = self.fc3(combined_features)

        return prediction, atoms_type, node_indices
    def save_gnn(self):
        name = time.strftime('checkpoints/'+ '%m_%d_%H-%M-%S_GCNN.pth')
        
        torch.save(self.gnn.state_dict(), name)
        pass
    def save_nn(self):
        name = time.strftime('checkpoints/'+ '%m_%d_%H-%M-%S_NN.pth')
        torch.save(self.nn.state_dict(), name)
        pass

# 多模态模型：图注意力网络 + 全连接神经网络,使用多头注意力机制融合
class GACNNNN(nn.Module):
    def __init__(self, graph_input_dim, graph_hidden_dim, graph_output_dim, fc_input_dim, fc_hidden_dim, fc_output_dim,embed_dim=128, num_heads=4):
        super(GACNNNN, self).__init__()
        
        # 图注意力网络部分
        # self.gnn = GCNN(graph_input_dim, graph_hidden_dim, graph_output_dim)
        self.gnn = GACNN(graph_input_dim, graph_hidden_dim, graph_output_dim,num_heads)
        self.nn = NN(fc_input_dim, fc_hidden_dim, fc_output_dim)
        # # 全连接网络部分（用于非图数据：数值特征 + SMILES特征）
        # self.fc1 = nn.Linear(fc_input_dim, fc_hidden_dim)
        # self.fc2 = nn.Linear(fc_hidden_dim, fc_output_dim)
        
        # 最终的特征融合部分
        self.mulattfusion = MultimodalAttentionFusionWithResidual(input_dim1=graph_output_dim,input_dim2=fc_output_dim,embed_dim=embed_dim,num_heads=num_heads)
        self.fc3 = nn.Linear(embed_dim, 1)  # 预测目标值
        # self.fc4 = nn.Linear(16,1)
        # self.drop = nn.Dropout(p=0.05)
        # self.relu = nn.ReLU()
    def forward(self, graph,  non_graph_features,atoms_type, node_indices=None):
        
        batched_graph = graph # 批处理多个图
        batched_graph_output = self.gnn(batched_graph, batched_graph.ndata['feat'])
        
        # 对于每个图，将其节点的特征进行平均（即池化）
        graph_output = batched_graph_output.split(batched_graph.batch_num_nodes().tolist()) # 按图划分
        graph_output = [g.mean(dim=0) for g in graph_output]  # 每个图的节点特征取平均
        graph_output = torch.stack(graph_output)  # 将所有图的输出合并成一个张量
        
        # 2. 处理非图数据：全连接网络
        
        non_graph_output = self.nn(non_graph_features)
        
        # print("the shape of graph is:",graph_output.shape)
        # print("the shape of non_graph is:", non_graph_output.shape)
        # 3. 特征融合：将图特征和非图特征拼接
        combined_features = self.mulattfusion([graph_output,non_graph_output])

        # 4. 最终输出：预测目标
        # x = self.fc3(combined_features)
        # x = self.drop(x)
        # x = self.relu(x)
        # prediction = self.fc4(x)
        prediction = self.fc3(combined_features)
        return prediction, atoms_type, node_indices
    def save_gnn(self):
        name = time.strftime('checkpoints/'+ '%m_%d_%H-%M-%S_GACNN.pth')
        
        torch.save(self.gnn.state_dict(), name)
        pass
    def save_nn(self):
        name = time.strftime('checkpoints/'+ '%m_%d_%H-%M-%S_NN.pth')
        torch.save(self.nn.state_dict(), name)
        pass

# 多模态模型：图神经网络 + 全连接神经网络,使用多头注意力机制融合
class GNNNN(nn.Module):
    def __init__(self, graph_input_dim, graph_hidden_dim, graph_output_dim, fc_input_dim, fc_hidden_dim, fc_output_dim,embed_dim=128, num_heads=4):
        super(GNNNN, self).__init__()
        
        # 网络部分
        
        self.gnn = GNN(graph_input_dim, graph_hidden_dim, graph_output_dim)
        self.nn = NN(fc_input_dim, fc_hidden_dim, fc_output_dim)
        
        
        # 最终的特征融合部分
        self.mulattfusion = MultimodalAttentionFusionWithResidual(input_dim1=graph_output_dim,input_dim2=fc_output_dim,embed_dim=embed_dim,num_heads=num_heads)
        self.fc3 = nn.Linear(embed_dim, 1)  # 预测目标值
        self.weight = nn.Parameter(torch.randn(1))
        self.fc3 = nn.Linear(embed_dim, 16)  # 预测目标值
        self.fc4 = nn.Linear(16,1)
        self.drop = nn.Dropout(p=0.05)
        self.relu = nn.ReLU()
    def forward(self, graph,  non_graph_features,atoms_type, node_indices=None):
        
        batched_graph = graph # 批处理多个图
        batched_graph_output = self.gnn(batched_graph, batched_graph.ndata['feat'])
        
        # 对于每个图，将其节点的特征进行平均（即池化）
        graph_output = batched_graph_output.split(batched_graph.batch_num_nodes().tolist()) # 按图划分
        graph_output = [g.mean(dim=0) for g in graph_output]  # 每个图的节点特征取平均
        graph_output = torch.stack(graph_output)  # 将所有图的输出合并成一个张量
        
        # 2. 处理非图数据：全连接网络
        
        non_graph_output = self.nn(non_graph_features)
        
        # print("the shape of graph is:",graph_output.shape)
        # print("the shape of non_graph is:", non_graph_output.shape)
        # 3. 特征融合：将图特征和非图特征拼接
        combined_features = self.mulattfusion([graph_output,non_graph_output])
        # combined_features = torch.cat([graph_output, non_graph_output], dim=-1)
        # combined_features = graph_output + non_graph_output
        # combined_features = self.weight * graph_output + (1-self.weight) * non_graph_output
        # 4. 最终输出：预测目标
        x = self.fc3(combined_features)
        x = self.drop(x)
        x = self.relu(x)
        prediction = self.fc4(x)

        return prediction, atoms_type, node_indices
    def save_gnn(self):
        name = time.strftime('checkpoints/'+ '%m_%d_%H-%M-%S_GNN.pth')
        
        torch.save(self.gnn.state_dict(), name)
        pass
    def save_nn(self):
        name = time.strftime('checkpoints/'+ '%m_%d_%H-%M-%S_NN.pth')
        torch.save(self.nn.state_dict(), name)
        pass

def get_predictions(model, dataloader, device):
    model.eval()  # Set the model to evaluation mode

    all_preds = []
    all_labels = []

    with torch.no_grad():  # No gradient computation for inference
        for graph, input_tensor, target_tensor, atoms_type, node_indices, mof_indexs in dataloader:
            
            # Forward pass
            outputs, _, _ = model(graph, input_tensor, atoms_type, node_indices)
            
            # Store predictions and labels
            all_preds.append(outputs.cpu().numpy())
            all_labels.append(target_tensor.cpu().numpy())
    
    # Flatten the lists into one array
    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    # Optionally, you can return them as numpy arrays
    return all_preds, all_labels

if __name__ == '__main__':
    
    opt = Config()
    
    # 读取数据
    df = pd.read_excel(opt.excel_path)

    # 随机划分数据集，训练集占80%，测试集占20%
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=110)

    # 从训练集和测试集中各随机抽取50个数据点
    sampled_train_df = train_df.sample(n=50, random_state=110)
    sampled_test_df = test_df.sample(n=50, random_state=110)

    # 重置索引
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    sampled_train_df = sampled_train_df.reset_index(drop=True)
    sampled_test_df = sampled_test_df.reset_index(drop=True)

    # 创建数据集实例
    train_dataset = MultiModalDataset(df=train_df, graph_file_dir=opt.graph_file_dir)
    test_dataset = MultiModalDataset(df=test_df, graph_file_dir=opt.graph_file_dir)
    rf_train_dataset = MyData(sampled_train_df)
    rf_test_dataset = MyData(sampled_test_df)
    rf_x_train, rf_y_train = rf_train_dataset.get_data()
    rf_x_test, rf_y_test = rf_test_dataset.get_data()
    # 用于后续实验的采样数据集
    sampled_train_dataset = MultiModalDataset(df=sampled_train_df, graph_file_dir=opt.graph_file_dir)
    sampled_test_dataset = MultiModalDataset(df=sampled_test_df, graph_file_dir=opt.graph_file_dir)
    # print("the size of train is:",len(train_subset))
    # print("the siae of test is:", len(test_subset))
    gnnnn = GNNNN(graph_input_dim=opt.graph_input_dim, graph_hidden_dim=opt.graph_hidden_dim, graph_output_dim=opt.graph_output_dim,
                                     fc_input_dim=opt.fc_input_dim, fc_hidden_dim=opt.fc_hidden_dim, fc_output_dim=opt.fc_output_dim,embed_dim=opt.embed_dim,
                                     num_heads=opt.num_heads)
    gnnnn.load_state_dict(torch.load('checkpoints/GNN_NN_mulattfusion.pth'))
    gcnnnn = GCNNNN(graph_input_dim=opt.graph_input_dim, graph_hidden_dim=opt.graph_hidden_dim, graph_output_dim=opt.graph_output_dim,
                                     fc_input_dim=opt.fc_input_dim, fc_hidden_dim=opt.fc_hidden_dim, fc_output_dim=opt.fc_output_dim,embed_dim=opt.embed_dim,
                                     num_heads=opt.num_heads)
    gcnnnn.load_state_dict(torch.load('checkpoints/2-16-14-02-43GCNN_NN_mulattfusion.pth'))
    
    gacnnnn = GACNNNN(graph_input_dim=opt.graph_input_dim, graph_hidden_dim=opt.graph_hidden_dim, graph_output_dim=opt.graph_output_dim,
                                     fc_input_dim=opt.fc_input_dim, fc_hidden_dim=opt.fc_hidden_dim, fc_output_dim=opt.fc_output_dim,embed_dim=opt.embed_dim,
                                     num_heads=opt.num_heads)
    gacnnnn.load_state_dict(torch.load('checkpoints/2-19-18-32GACNN_NN_mulattfusion.pth'))
    rf = load('checkpoints/random_forest_model.joblib')
    rf_y_train_pre = rf.predict(rf_x_train)
    rf_y_test_pre = rf.predict(rf_x_test)
    gnnnn_y_train_pre, gnnnn_y_train = get_predictions(model=gnnnn,dataloader=dgl.dataloading.GraphDataLoader(sampled_train_dataset,
                                                                                                                collate_fn=collate_fn,
                                                                                                                batch_size=opt.batch_size, 
                                                                                                                shuffle=True),device=opt.device)
    gnnnn_y_test_pre, gnnnn_y_test = get_predictions(model=gnnnn,dataloader=dgl.dataloading.GraphDataLoader(sampled_test_dataset,
                                                                                                                collate_fn=collate_fn,
                                                                                                                batch_size=opt.batch_size, 
                                                                                                                shuffle=True),device=opt.device)
    gcnnnn_y_train_pre, gcnnnn_y_train = get_predictions(model=gcnnnn,dataloader=dgl.dataloading.GraphDataLoader(sampled_train_dataset,
                                                                                                                collate_fn=collate_fn,
                                                                                                                batch_size=opt.batch_size, 
                                                                                                                shuffle=True),device=opt.device)
    gcnnnn_y_test_pre, gcnnnn_y_test = get_predictions(model=gcnnnn,dataloader=dgl.dataloading.GraphDataLoader(sampled_test_dataset,
                                                                                                                collate_fn=collate_fn,
                                                                                                                batch_size=opt.batch_size, 
                                                                                                                shuffle=True),device=opt.device)
    gacnnnn_y_train_pre, gacnnnn_y_train = get_predictions(model=gacnnnn,dataloader=dgl.dataloading.GraphDataLoader(sampled_train_dataset,
                                                                                                                collate_fn=collate_fn,
                                                                                                                batch_size=opt.batch_size, 
                                                                                                                shuffle=True),device=opt.device)
    gacnnnn_y_test_pre, gacnnnn_y_test = get_predictions(model=gacnnnn,dataloader=dgl.dataloading.GraphDataLoader(sampled_test_dataset,
                                                                                                                collate_fn=collate_fn,
                                                                                                                batch_size=opt.batch_size, 
                                                                                                                shuffle=True),device=opt.device)
    # 假设这是你的四个模型
    models = [
        {
            "name": "RF",
            
            "oy_train": rf_y_train,
            "oy_train_pre": rf_y_train_pre,
            
            "y_test": rf_y_test,
            "y_pred": rf_y_test_pre,
        },
        {
            "name": "GNN-NN",
            
            "oy_train": gnnnn_y_train,
            "oy_train_pre": gnnnn_y_train_pre,
            
            "y_test": gnnnn_y_test,
            "y_pred": gnnnn_y_test_pre,
        },
        {
            "name": "GCNN-NN",
            
            "oy_train": gcnnnn_y_train,
            "oy_train_pre": gcnnnn_y_train_pre,
            
            "y_test": gcnnnn_y_test,
            "y_pred": gcnnnn_y_test_pre,
        },
        {
            "name": "GACNN-NN",
            
            "oy_train": gacnnnn_y_train,
            "oy_train_pre": gacnnnn_y_train_pre,
            
            "y_test": gacnnnn_y_test,
            "y_pred": gacnnnn_y_test_pre,
        },
    ]

    def plot_model_performance(models, use_log_scale=False):
        """
        绘制多个模型的预测性能图。

        参数:
            models (list of dicts): 每个模型的预测结果。
            use_log_scale (bool): 是否使用对数尺度。
        """
        n_models = len(models)
        plt.figure(figsize=(12, 8))  # 图像大小可以根据需要调整
    
        for i, model in enumerate(models):
            plt.subplot(2, 2, i + 1)  # 创建子图
        
            y_test = model["y_test"]
            y_pred = model["y_pred"]
            oy_train = model["oy_train"]
            oy_train_pre = model["oy_train_pre"]
        
            # 绘制散点图
            plt.scatter(y_test, y_pred, marker='.', color='red', label='Test')
            plt.scatter(oy_train, oy_train_pre, marker='.', color='blue', label='Train')
            plt.plot(np.sort(y_test), np.sort(y_test), 'g-', label='y=x')

            # # 绘制误差带
            # x_min, x_max = np.min(y_test), np.max(y_test)
            # x_values = np.linspace(x_min, x_max, 400)
            # y_lower = x_values * (1 - 0.05)
            # y_upper = x_values * (1 + 0.05)
            # plt.fill_between(x_values, y_lower, y_upper, color='gray', alpha=0.3, label='5% Error Band')
        
            # 设置图表属性
            plt.title(f"{model['name']} Performance", fontdict={'fontsize': 18 + 2, 'family': 'Arial'})
            plt.xlabel('Actual rejection', fontdict={'fontsize': 18 + 2, 'family': 'Arial'})
            plt.ylabel('Predicted rejection', fontdict={'fontsize': 18 + 2, 'family': 'Arial'})
            plt.legend(loc='best')
            plt.grid(True)
        
            # 如果使用对数尺度
            if use_log_scale:
                plt.xscale('log')
                plt.yscale('log')
                plt.gca().set_aspect('equal', adjustable='box')
    
        plt.tight_layout()
        plt.show()

    # 绘制普通尺度下的性能比较
    plot_model_performance(models, use_log_scale=False)

    # 绘制对数尺度下的性能比较（如果数据范围很大）
    plot_model_performance(models, use_log_scale=True)