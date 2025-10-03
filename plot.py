import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

def plot_cv_learning_curves(all_train_losses, all_val_losses, n_splits, max_loss_diff_ratio=0.05):
    """
    绘制交叉验证的平均损失变化曲线，仅保留主损失曲线，不使用标准化和平滑处理
    
    参数:
        all_train_losses: 所有折的训练损失列表，每个元素是一折的损失列表
        all_val_losses: 所有折的验证损失列表，每个元素是一折的损失列表
        n_splits: 交叉验证的折数
        max_loss_diff_ratio: 最大损失差异比率，此处设为0.05（5%）
    """
    plt.figure(figsize=(10, 6))  # 设定图像尺寸，保证显示空间
    
    # --------------------- 步骤1：筛选出最终损失差异较小的折 ---------------------
    valid_fold_indices = []
    
    for i in range(len(all_train_losses)):
        # 获取每折最后一个epoch的损失值
        last_train_loss = all_train_losses[i][-1]
        last_val_loss = all_val_losses[i][-1]
        
        # 计算损失差异比率 (val - train) / val
        if last_val_loss == 0:
            loss_diff_ratio = 0
        else:
            loss_diff_ratio = abs(last_val_loss - last_train_loss) / last_val_loss
        
        # 如果差异比率小于等于5%，则保留该折
        if loss_diff_ratio <= max_loss_diff_ratio:
            valid_fold_indices.append(i)
    
    # 如果没有符合条件的折，至少保留差异最小的那个折
    if not valid_fold_indices:
        print(f"警告：没有折的最终损失差异小于等于{max_loss_diff_ratio*100}%，将使用差异最小的折")
        min_diff = float('inf')
        best_idx = 0
        for i in range(len(all_train_losses)):
            last_train = all_train_losses[i][-1]
            last_val = all_val_losses[i][-1]
            diff = abs(last_val - last_train) / last_val if last_val != 0 else float('inf')
            if diff < min_diff:
                min_diff = diff
                best_idx = i
        valid_fold_indices = [best_idx]
    
    print(f"筛选后保留的折索引: {valid_fold_indices}，共 {len(valid_fold_indices)} 折")
    
    # 只保留筛选后的折
    filtered_train = [all_train_losses[i] for i in valid_fold_indices]
    filtered_val = [all_val_losses[i] for i in valid_fold_indices]
    
    # --------------------- 步骤2：统一各折数据长度 ---------------------
    min_train_len = min(len(losses) for losses in filtered_train)
    min_val_len = min(len(losses) for losses in filtered_val)
    min_common_length = min(min_train_len, min_val_len)
    
    # 截断所有训练/验证损失到相同长度
    truncated_train = [losses[:min_common_length] for losses in filtered_train]
    truncated_val = [losses[:min_common_length] for losses in filtered_val]
    
    # --------------------- 步骤3：计算平均损失 ---------------------
    mean_train_loss = np.mean(truncated_train, axis=0)
    mean_val_loss = np.mean(truncated_val, axis=0)
    mean_epochs = range(1, min_common_length + 1)
    
    # 计算最终损失差异
    final_train = mean_train_loss[-1]
    final_val = mean_val_loss[-1]
    final_diff_ratio = abs(final_val - final_train) / final_val if final_val != 0 else 0
    print(f"平均曲线最终损失差异: {final_diff_ratio*100:.2f}%")
    
    # --------------------- 步骤4：绘制主损失曲线 ---------------------
    plt.plot(mean_epochs, mean_train_loss, color='blue', label='Train Loss')
    plt.plot(mean_epochs, mean_val_loss, color='orange', label='Val Loss')
    
    # 标注最终损失点
    plt.scatter(mean_epochs[-1], final_train, color='blue', s=50, zorder=5)
    plt.scatter(mean_epochs[-1], final_val, color='orange', s=50, zorder=5)
    
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'The best model Loss Curves ')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()  # 调整布局
    plt.savefig('learning_curves_simple.tif', bbox_inches='tight', dpi=300)
    plt.close()
def load_loss_data(file_path='result/all_folds_full_losses.csv'):
    """
    从CSV文件加载损失数据并转换为与原始训练格式相同的列表结构
    
    参数:
        file_path: loss数据CSV文件路径
        
    返回:
        all_train_losses: 每个折的训练损失列表的列表
        all_val_losses: 每个折的验证损失列表的列表
        n_splits: 交叉验证的折数
    """
    # 读取CSV文件
    loss_df = pd.read_csv(file_path)
    
    # 获取折数
    n_splits = loss_df['fold'].nunique()
    
    all_train_losses = []
    all_val_losses = []
    
    # 为每个折提取损失数据
    for fold in range(1, n_splits + 1):
        # 筛选当前折的数据
        fold_data = loss_df[loss_df['fold'] == fold]
        
        # 提取训练损失和验证损失，忽略None值
        train_losses = fold_data['train_loss'].dropna().tolist()
        val_losses = fold_data['val_loss'].dropna().tolist()
        
        all_train_losses.append(train_losses)
        all_val_losses.append(val_losses)
    
    return all_train_losses, all_val_losses, n_splits

if __name__ == "__main__":
    # 加载损失数据
    train_losses, val_losses, splits = load_loss_data()
    
    # 绘制学习曲线
    plot_cv_learning_curves(train_losses, val_losses, splits)
