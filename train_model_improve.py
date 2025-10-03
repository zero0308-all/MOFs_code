import pandas as pd
import numpy as np
import torch
import dgl
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_percentage_error
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.preprocessing import LabelEncoder
import copy
import torch.nn as nn
import torch.optim as optim
from config import Config
from data import MultiModalDataset
from model import MultiModalModel
from tool import collate_fn,model_predict,draw_loss,get_R2_RMSE,visualize_graph_bymodel
# 设置随机种子，确保结果可复现
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

def train_val_split_stratified(df, test_size=0.1, random_state=165):
    df = pd.read_excel(opt.excel_path)
    df['combination'] = df['mof_id'].astype(str) + "_" + df['Adsorbates']
    # 计算每个 combination 的出现频次
    combination_counts = df['combination'].value_counts()

    # 将只出现一次的 combination 单独提取
    single_occurrence_combinations = combination_counts[combination_counts == 1].index
    df_single = df[df['combination'].isin(single_occurrence_combinations)]

    # 将剩下的 combination 提取出来
    df_remaining = df[~df['combination'].isin(single_occurrence_combinations)]

    # 对于只出现一次的组合，随机分配到训练集和测试集中
    train_single, test_single = train_test_split(df_single, test_size=0.1, random_state=165)

    # 使用 train_test_split 对其余组合进行分层划分
    train_remaining, test_remaining = train_test_split(df_remaining, test_size=0.1, random_state=165, stratify=df_remaining['combination'])

    # 重置索引
    df_single = df_single.reset_index(drop=True)
    df_remaining = df_remaining.reset_index(drop=True)

    # 合并数据
    train_df = pd.concat([train_remaining, train_single])
    test_df = pd.concat([test_remaining, test_single])

    # 再次重置索引，避免合并后的索引问题
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    return train_df, test_df



def train(model, train_loader, criterion, optimizer, device):
    """训练模型的一个epoch，修复atoms_type的设备转移问题"""
    model.train()
    total_loss = 0.0

    for graph, input_tensor, target_tensor, atoms_type, mof_indexs, smiles in train_loader:
        # 将数据移动到设备上
        graph = graph.to(device)
        input_tensor = input_tensor.to(device)
        target_tensor = target_tensor.to(device)
        
       

        # 通过模型进行预测，使用转换后的张量
        prediction, _, _ = model(graph, input_tensor, atoms_type)

        # 计算损失
        loss = criterion(prediction.view(-1), target_tensor)
        total_loss += loss.item()# * graph.batch_size  # 使用batch_size加权

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # 返回平均损失（按样本数计算）
    return total_loss / len(train_loader.dataset)


# 同时修改evaluate函数
def evaluate(model, val_loader, criterion, device):
    """在验证集上评估模型，同样修复atoms_type问题"""
    model.eval()
    total_loss = 0.0
    
    with torch.no_grad():
        for graph, input_tensor, target_tensor, atoms_type, mof_indexs, smiles in val_loader:
            # 将数据移动到设备上
            graph = graph.to(device)
            input_tensor = input_tensor.to(device)
            target_tensor = target_tensor.to(device)
            
           

            # 通过模型进行预测
            prediction, _, _ = model(graph, input_tensor, atoms_type)

            # 计算损失
            loss = criterion(prediction.view(-1), target_tensor)
            total_loss += loss.item() #* graph.batch_size  # 使用batch_size加权
    
    # 返回平均损失（按样本数计算）
    return total_loss / len(val_loader.dataset)
def train_model(dataset, val_dataset,
                graph_input_dim, graph_hidden_dim, graph_output_dim,
                fc_input_dim, fc_hidden_dim, fc_output_dim,
                embed_dim, num_heads,
                epochs=10, batch_size=32, learning_rate=0.001, device='cuda',
                weight_decay=1e-5, dropout_rate=0.05):
    """
    训练模型，支持验证集评估、正则化和早停机制
    """
    # 创建数据加载器
    train_loader = dgl.dataloading.GraphDataLoader(
        dataset, collate_fn=collate_fn,
        batch_size=batch_size, shuffle=True
    )
    
    val_loader = dgl.dataloading.GraphDataLoader(
        val_dataset, collate_fn=collate_fn,
        batch_size=batch_size, shuffle=False
    )
    
    # 初始化模型，添加dropout正则化参数
    model = MultiModalModel(
        graph_input_dim=graph_input_dim,
        graph_hidden_dim=graph_hidden_dim,
        graph_output_dim=graph_output_dim,
        fc_input_dim=fc_input_dim,
        fc_hidden_dim=fc_hidden_dim,
        fc_output_dim=fc_output_dim,
        embed_dim=embed_dim,
        num_heads=num_heads
    ).to(device)
    
    # 定义损失函数和优化器，添加权重衰减
    criterion = nn.MSELoss()  # 回归问题使用MSE损失
    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay  # 添加权重衰减正则化
    )
    
    # # 学习率调度器，当验证损失不再改善时降低学习率
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=150, verbose=True
    )
    
    # 记录损失
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    best_model_weights = None
    
    # 早停机制参数
    patience = 50
    counter = 0
    
    # 训练循环
    for epoch in range(epochs):
        # 训练一个epoch
        train_loss = train(model, train_loader, criterion, optimizer, device)
        train_losses.append(train_loss)
        
        # 在验证集上评估
        val_loss = evaluate(model, val_loader, criterion, device)
        val_losses.append(val_loss)
        
        # 更新学习率调度器
        # scheduler.step(val_loss)
        
        # 打印 epoch 信息
        if (epoch + 1) % 100 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], 训练损失: {train_loss:.6f}, 验证损失: {val_loss:.6f}')
        
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_weights = copy.deepcopy(model.state_dict())
            counter = 0  # 重置计数器
        else:
            counter += 1
            if counter >= patience:
                print(f"早停在第 {epoch+1} 轮，验证损失不再改善")
                break
    
    # 加载最佳模型权重
    model.load_state_dict(best_model_weights)
    
    return model, train_losses, val_losses
    


def k_fold_cross_validation(train_df, opt,n_splits=5):
    train_val_ratio=0.9
    set_seed(opt.random_state)
    df = train_df.copy()
    df['combination'] = df['mof_id'].astype(str) + "_" + df['Adsorbates']
    
    unique_combinations = df['combination'].unique()
    print(f"总共有 {len(unique_combinations)} 种独特的MOF-吸附质组合")
    
    # 确保有足够的组合进行多折划分
    assert len(unique_combinations) >= n_splits, \
        f"组合数量({len(unique_combinations)})少于折数({n_splits})，无法进行严格划分"
    
    # 随机打乱组合顺序
    np.random.seed(opt.random_state)
    shuffled_combinations = np.random.permutation(unique_combinations)
    
    # 计算每折验证集应包含的组合数量
    val_comb_count = len(shuffled_combinations) // n_splits
    
    # 存储每一折的结果
    fold_results = []
    all_train_losses = []
    all_val_losses = []
    all_models = []
    
    # 进行k折交叉验证
    for fold in range(n_splits):
        print(f"\n----- 第 {fold+1}/{n_splits} 折交叉验证 -----")
        
        # 计算当前折的验证集组合索引
        start_idx = fold * val_comb_count
        # 最后一折包含剩余的所有组合
        end_idx = (fold + 1) * val_comb_count if fold < n_splits - 1 else len(shuffled_combinations)
        
        # 划分训练集和验证集的组合
        val_combinations = shuffled_combinations[start_idx:end_idx]
        train_combinations = np.concatenate([
            shuffled_combinations[:start_idx],
            shuffled_combinations[end_idx:]
        ])
        
        print(f"训练集包含 {len(train_combinations)} 种组合，验证集包含 {len(val_combinations)} 种组合")
        
        # 根据组合划分训练集和验证集
        train_df_fold = df[df['combination'].isin(train_combinations)].copy()
        val_df_fold = df[df['combination'].isin(val_combinations)].copy()
        
        # 验证划分的严格性
        common = set(train_df_fold['combination']).intersection(set(val_df_fold['combination']))
        assert len(common) == 0, "训练集和验证集存在共同的MOF组合，划分不严格！"
        
        # 重置索引
        train_df_fold = train_df_fold.reset_index(drop=True)
        val_df_fold = val_df_fold.reset_index(drop=True)
        
        print(f"训练集样本数: {len(train_df_fold)}, 验证集样本数: {len(val_df_fold)}")
        
        # 创建数据集
        train_subset = MultiModalDataset(df=train_df_fold, graph_file_dir=opt.graph_file_dir)
        val_subset = MultiModalDataset(df=val_df_fold, graph_file_dir=opt.graph_file_dir)
        
        # 训练模型
        trained_model, train_losses, val_losses = train_model(
            dataset=train_subset,
            val_dataset=val_subset,
            graph_input_dim=opt.graph_input_dim,
            graph_hidden_dim=opt.graph_hidden_dim,
            graph_output_dim=opt.graph_output_dim,
            fc_input_dim=opt.fc_input_dim,
            fc_hidden_dim=opt.fc_hidden_dim,
            fc_output_dim=opt.fc_output_dim,
            embed_dim=opt.embed_dim,
            num_heads=opt.num_heads,
            epochs=opt.epochs,
            batch_size=opt.batch_size,
            learning_rate=opt.lr,
            device=opt.device,
            weight_decay=opt.weight_decay,
            dropout_rate=opt.dropout_rate
        )
        
        # 评估当前折的模型
        train_r2, train_rmse, train_mape = get_R2_RMSE(
            model=trained_model,
            dataloader=dgl.dataloading.GraphDataLoader(
                train_subset, collate_fn=collate_fn, 
                batch_size=opt.batch_size, shuffle=False
            ),
            device=opt.device
        )
        
        val_r2, val_rmse, val_mape = get_R2_RMSE(
            model=trained_model,
            dataloader=dgl.dataloading.GraphDataLoader(
                val_subset, collate_fn=collate_fn, 
                batch_size=opt.batch_size, shuffle=False
            ),
            device=opt.device
        )
        
        # 保存结果 - 包含fold字段
        fold_results.append({
            'fold': fold + 1,  # 添加fold字段，解决KeyError
            'train_r2': train_r2,
            'train_rmse': train_rmse,
            'train_mape': train_mape,
            'val_r2': val_r2,
            'val_rmse': val_rmse,
            'val_mape': val_mape,
            'train_combination_count': len(train_combinations),
            'val_combination_count': len(val_combinations)
        })
        
        all_train_losses.append(train_losses)
        all_val_losses.append(val_losses)
        all_models.append(copy.deepcopy(trained_model))
        
        print(f"折 {fold+1} 结果:")
        print(f"训练集 - R2: {train_r2:.4f}, RMSE: {train_rmse:.4f}, MAPE: {train_mape:.4f}")
        print(f"验证集 - R2: {val_r2:.4f}, RMSE: {val_rmse:.4f}, MAPE: {val_mape:.4f}")
    
    # 绘制交叉验证的学习曲线
    plot_cv_learning_curves(all_train_losses, all_val_losses, n_splits)
    
    # 转换为DataFrame并计算平均结果
    results_df = pd.DataFrame(fold_results)
    mean_results = results_df.mean(numeric_only=True)
    std_results = results_df.std(numeric_only=True)
    
    print("\n----- 交叉验证平均结果 -----")
    print(f"平均训练 R2: {mean_results['train_r2']:.4f} ± {std_results['train_r2']:.4f}")
    print(f"平均训练 RMSE: {mean_results['train_rmse']:.4f} ± {std_results['train_rmse']:.4f}")
    print(f"平均训练 MAPE: {mean_results['train_mape']:.4f} ± {std_results['train_mape']:.4f}")
    print(f"平均验证 R2: {mean_results['val_r2']:.4f} ± {std_results['val_r2']:.4f}")
    print(f"平均验证 RMSE: {mean_results['val_rmse']:.4f} ± {std_results['val_rmse']:.4f}")
    print(f"平均验证 MAPE: {mean_results['val_mape']:.4f} ± {std_results['val_mape']:.4f}")
    
    # 选择性能最好的模型
    best_fold = results_df['val_r2'].idxmax()
    best_model = all_models[best_fold]
    print(f"\n选择第 {best_fold+1} 折的模型作为最佳模型")
    
    return best_model, results_df

def plot_cv_learning_curves(all_train_losses, all_val_losses, n_splits):
    """
    绘制交叉验证的平均损失变化曲线，确保数据对齐与信息完整显示
    
    参数:
        all_train_losses: 所有折的训练损失列表，每个元素是一折的损失列表
        all_val_losses: 所有折的验证损失列表，每个元素是一折的损失列表
        n_splits: 交叉验证的折数
    """
    plt.figure(figsize=(10, 6))  # 设定图像尺寸，保证显示空间
    
    # --------------------- 步骤1：统一各折数据长度，避免维度不匹配 ---------------------
    # 找到训练集和验证集中，每折损失列表的最小长度（确保所有折“截断”到相同轮次）
    min_train_len = min(len(losses) for losses in all_train_losses)
    min_val_len = min(len(losses) for losses in all_val_losses)
    # 最终取训练和验证的“最小公共长度”，保证两者完全对齐
    min_common_length = min(min_train_len, min_val_len)
    
    # 截断所有训练/验证损失到相同长度
    truncated_train = [losses[:min_common_length] for losses in all_train_losses]
    truncated_val = [losses[:min_common_length] for losses in all_val_losses]
    
    # --------------------- 步骤2：计算平均训练/验证损失 ---------------------
    mean_train_loss = np.mean(truncated_train, axis=0)
    mean_val_loss = np.mean(truncated_val, axis=0)
    # 生成与平均损失长度匹配的“轮次数组”（从1开始）
    mean_epochs = range(1, min_common_length + 1)
    
    # --------------------- 步骤3：绘制平均损失曲线 ---------------------
    plt.plot(mean_epochs, mean_train_loss, color='blue', label='train_loss')
    plt.plot(mean_epochs, mean_val_loss, color='orange', label='val_loss')
    
    # --------------------- 步骤4：完善图像标注与显示 ---------------------
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'{n_splits}fold loss curve')
    plt.legend()  # 显示图例
    plt.grid(True, alpha=0.3)  # 显示网格，增强可读性
    
    # 保存图像（替代plt.show()，避免交互环境下的显示问题）
    plt.savefig('cv_learning_curves.tif', bbox_inches='tight')  # bbox_inches='tight' 自动调整边界，防止标签截断
    plt.close()


def plot_performance_comparison(results_df):
    """绘制各折性能比较图"""
    metrics = ['train_r2', 'val_r2', 'train_rmse', 'val_rmse', 'train_mape', 'val_mape']
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    
    for i, metric in enumerate(metrics):
        axes[i].bar(results_df['fold'], results_df[metric])
        axes[i].set_title(metric.replace('_', ' ').upper())
        axes[i].set_xlabel('k')
        axes[i].set_ylabel(metric)
        axes[i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('plots/cv_performance_comparison.tif', dpi=300, bbox_inches='tight')
    plt.close()

def main(opt):
    # 加载数据
    df = pd.read_excel(opt.excel_path)
    print(f"总数据集大小: {len(df)}")
    
    # 1. 严格的训练/测试划分，确保MOF和污染物组合不重叠
    train_df, test_df = train_val_split_stratified(df, test_size=0.1, random_state=opt.random_state)
    print(f"训练集大小: {len(train_df)}")
    # 2. 执行k折交叉验证
    best_model, cv_results = k_fold_cross_validation(train_df, opt, n_splits=opt.n_folds)
    # best_model, cv_results = k_fold_cross_validation(df, opt, n_splits=opt.n_folds)
    
    # 绘制交叉验证性能比较图
    plot_performance_comparison(cv_results)
    
    # 3. 使用最佳模型在测试集上进行评估
    test_subset = MultiModalDataset(df=test_df, graph_file_dir=opt.graph_file_dir)
    print(f"\n测试集大小: {len(test_subset)}")
    
    test_r2, test_rmse, test_mape = get_R2_RMSE(
        model=best_model,
        dataloader=dgl.dataloading.GraphDataLoader(
            test_subset, collate_fn=collate_fn, 
            batch_size=opt.batch_size, shuffle=False
        ),
        device=opt.device
    )
    
    print("\n----- 最佳模型在测试集上的结果 -----")
    print(f"测试集 R2: {test_r2:.4f}")
    print(f"测试集 RMSE: {test_rmse:.4f}")
    print(f"测试集 MAPE: {test_mape:.4f}")
    
    # 4. 保存模型和结果
    if not os.path.exists('checkpoints'):
        os.makedirs('checkpoints')
    
    torch.save(best_model.state_dict(), 'checkpoints/GCNN_NN_mulattfusion_best_0928.pth')
    best_model.save_gnn()
    best_model.save_nn()
    
    # 保存交叉验证结果
    cv_results.to_excel('checkpoints/cv_results.xlsx', index=False)
    
    # 保存最终评估结果
    final_results = pd.DataFrame({
        'metric': ['R2', 'RMSE', 'MAPE'],
        'test_set': [test_r2, test_rmse, test_mape],
        'cv_mean_train': [cv_results['train_r2'].mean(), cv_results['train_rmse'].mean(), cv_results['train_mape'].mean()],
        'cv_mean_val': [cv_results['val_r2'].mean(), cv_results['val_rmse'].mean(), cv_results['val_mape'].mean()]
    })
    final_results.to_excel('checkpoints/final_results.xlsx', index=False)
    
    return best_model, final_results



# 执行主函数
if __name__ == "__main__":
    opt = Config()
    print(f"使用设备: {opt.device}")
    model, results = main(opt)
    print("\n模型训练和评估完成！")
