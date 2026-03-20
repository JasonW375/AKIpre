import os  
import torch  
import numpy as np  
import nibabel as nib  
from tqdm import tqdm  
import wandb  
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score 

def train_one_epoch(train_loader, model, criterion, optimizer, scheduler, epoch, step, logger, device, output_dir=None):  
    model.train()  
    loss_list = []  
    pred_list = []  
    label_list = []  
    
    logger.info(f"Current epoch {epoch}")  

    # 创建保存CT图像的目录（如果epoch是50的倍数且提供了output_dir）  
    if epoch % 50 == 0 and output_dir is not None:  
        save_dir = os.path.join(output_dir, f'epoch_{epoch}_ct_images')  
        os.makedirs(save_dir, exist_ok=True)  
        logger.info(f"Will save 3D CT images to {save_dir} for epoch {epoch}")  
        images_to_save_count = 0  # 用于跟踪已保存的图像数量  

    train_loader = tqdm(train_loader, desc=f"Epoch {epoch} Training", leave=True)  
    
    for iter, data in enumerate(train_loader):  
        optimizer.zero_grad()  

        images, labels, _ = data  # 忽略time数据，仅使用images和labels  
        images = images.to(device)  
        labels = labels.to(device).float()  # 确保标签为浮点类型  
      
        # 前向传播  
        logits = model(images)  # 输出形状: [batch_size, 1]  
        
        # 计算分类损失  
        original_loss = criterion(logits, labels)  
        loss = original_loss  
        
        # 反向传播  
        loss.backward()  
        optimizer.step()  

        # 记录损失  
        loss_list.append(loss.item())  
        
        # 计算分类指标(不影响梯度计算)  
        with torch.no_grad():  
            probs = torch.sigmoid(logits)  
            preds = (probs > 0.5).float()  
            
            # 收集预测和标签用于计算整体指标  
            pred_list.extend(preds.cpu().numpy())  
            label_list.extend(labels.cpu().numpy())  
            
            # 计算当前批次的准确率  
            batch_acc = (preds == labels).float().mean().item()  
            
            # 保存CT图像（如果是epoch%50==0且尚未保存满20个）  
            if epoch % 50 == 0 and output_dir is not None and 'images_to_save_count' in locals() and images_to_save_count < 20:  
                # 获取要保存的图像数量（确保不超过20个）  
                batch_size = images.shape[0]  
                num_to_save = min(batch_size, 20 - images_to_save_count)  
                
                for i in range(num_to_save):  
                    # 获取当前样本的CT图像、标签和预测  
                    current_ct = images[i].cpu().numpy()  # 形状应为 [C, D, H, W]  
                    current_label = int(labels[i].cpu().item())  # 0 或 1  
                    current_pred = int(preds[i].cpu().item())    # 0 或 1  
                    
                    # 创建仿射矩阵（对于医学图像，这个很重要）  
                    affine = np.eye(4)  
                    
                    # 保存CT图像，文件名包含样本索引、标签和预测信息  
                    ct_filename = os.path.join(  
                        save_dir,   
                        f"ct_sample_{images_to_save_count}_label_{current_label}_pred_{current_pred}.nii.gz"  
                    )  
                    
                    # 提取CT体积数据（通常为单通道）  
                    ct_volume = current_ct[0]  # 提取第一个通道，形状为 [D, H, W]  
                    
                    # 记录CT体积尺寸  
                    logger.info(f"CT volume shape: {ct_volume.shape} for sample {images_to_save_count}")  
                    
                    # 创建nii对象并保存  
                    nii_image = nib.Nifti1Image(ct_volume, affine)  
                    nib.save(nii_image, ct_filename)  
                    
                    logger.info(f"Saved CT image {images_to_save_count+1}/20: {ct_filename} (Label: {current_label}, Pred: {current_pred})")  
                    images_to_save_count += 1  
                    
                    # 如果已保存20张图像，跳出循环  
                    if images_to_save_count >= 20:  
                        break  
            
        # 更新进度条显示当前batch的loss和准确率  
        train_loader.set_postfix({  
            'loss': loss.item(),   
            'acc': batch_acc  
        })  

    # 转换为numpy数组以便计算指标  
    y_pred = np.array(pred_list)  
    y_true = np.array(label_list)  
    
    # 计算平均指标  
    avg_loss = np.mean(loss_list)  
    accuracy = accuracy_score(y_true, y_pred)  
    precision = precision_score(y_true, y_pred, zero_division=0)  
    recall = recall_score(y_true, y_pred, zero_division=0)  
    f1 = f1_score(y_true, y_pred, zero_division=0)  
    
    # 使用wandb记录训练指标  
    wandb_metrics = {  
        "train/loss": avg_loss,  
        "train/accuracy": accuracy,  
        "train/precision": precision,  
        "train/recall": recall,  
        "train/f1_score": f1,  
        "learning_rate": optimizer.param_groups[0]['lr']  
    }  

    # 使用wandb记录所有指标  
    wandb.log(wandb_metrics, step=epoch)  

    if scheduler is not None:  
        scheduler.step()  

    step += len(train_loader)  
    
    # 打印训练信息到日志  
    logger.info(f"Epoch {epoch} - Avg Loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}, F1: {f1:.4f}")  
    
    # 如果保存了CT图像，记录信息  
    if epoch % 50 == 0 and output_dir is not None and 'images_to_save_count' in locals():  
        logger.info(f"Saved {min(images_to_save_count, 20)} CT images to {save_dir}")  
    
    return step  


def valid_one_epoch(val_loader, model, criterion, epoch, logger, device, output_dir=None):  
    """验证函数，用于在每个epoch后评估模型，并可选保存三维CT图像"""  
    model.eval()  
    val_loss_list = []  
    pred_list = []  
    label_list = []  
    prob_list = []  # 保存概率用于计算AUC  
    
    logger.info(f"Validating after epoch {epoch}")  
    
    # 创建保存验证集CT图像的目录（如果epoch是50的倍数且提供了output_dir）  
    if epoch % 50 == 0 and output_dir is not None:  
        save_dir = os.path.join(output_dir, f'epoch_{epoch}_val_ct_images')  
        os.makedirs(save_dir, exist_ok=True)  
        logger.info(f"Will save validation 3D CT images to {save_dir} for epoch {epoch}")  
        images_to_save_count = 0  # 用于跟踪已保存的图像数量  
    
    with torch.no_grad():  
        val_loader = tqdm(val_loader, desc=f"Epoch {epoch} Validation", leave=True)  
        
        for iter, data in enumerate(val_loader):  
            images, labels, _ = data  # 忽略time数据  
            images = images.to(device)  
            labels = labels.to(device).float()  
            
            # 前向传播  
            logits = model(images)  
            
            # 计算损失  
            val_loss = criterion(logits, labels)  
            val_loss_list.append(val_loss.item())  
            
            # 计算分类指标  
            probs = torch.sigmoid(logits)  
            preds = (probs > 0.5).float()  

            # 收集数据用于计算整体指标  
            pred_list.extend(preds.cpu().numpy())  
            label_list.extend(labels.cpu().numpy())  
            prob_list.extend(probs.cpu().numpy())  
            
            # 计算当前批次的准确率  
            batch_acc = (preds == labels).float().mean().item()  
            
            # 保存CT图像（如果是epoch%50==0且尚未保存满20个）  
            if epoch % 50 == 0 and output_dir is not None and 'images_to_save_count' in locals() and images_to_save_count < 20:  
                # 获取要保存的图像数量（确保不超过20个）  
                batch_size = images.shape[0]  
                num_to_save = min(batch_size, 20 - images_to_save_count)  
                
                for i in range(num_to_save):  
                    # 获取当前样本的CT图像、标签和预测  
                    current_ct = images[i].cpu().numpy()  # 形状应为 [C, D, H, W]  
                    current_label = int(labels[i].cpu().item())  # 0 或 1  
                    current_pred = int(preds[i].cpu().item())    # 0 或 1  
                    current_prob = float(probs[i].cpu().item())  # 预测概率值  
                    
                    # 创建仿射矩阵  
                    affine = np.eye(4)  
                    
                    # 保存CT图像，文件名包含样本索引、标签、预测和概率信息  
                    ct_filename = os.path.join(  
                        save_dir,   
                        f"val_ct_{images_to_save_count}_label_{current_label}_pred_{current_pred}_prob_{current_prob:.4f}.nii.gz"  
                    )  
                    
                    # 提取CT体积数据（通常为单通道）  
                    ct_volume = current_ct[0]  # 提取第一个通道，形状为 [D, H, W]  
                    
                    # 记录CT体积尺寸  
                    logger.info(f"Validation CT volume shape: {ct_volume.shape} for sample {images_to_save_count}")  
                    
                    # 创建nii对象并保存  
                    nii_image = nib.Nifti1Image(ct_volume, affine)  
                    nib.save(nii_image, ct_filename)  
                    
                    logger.info(f"Saved validation CT image {images_to_save_count+1}/20: {ct_filename}")  
                    images_to_save_count += 1  
                    
                    # 如果已保存20张图像，跳出循环  
                    if images_to_save_count >= 20:  
                        break  
            
            # 更新进度条  
            val_loader.set_postfix({  
                'val_loss': val_loss.item(),  
                'val_acc': batch_acc  
            })  
    
    # 转换为numpy数组以便计算指标  
    y_pred = np.array(pred_list)  
    y_true = np.array(label_list)  
    y_prob = np.array(prob_list)  
    
    # 计算平均指标  
    avg_val_loss = np.mean(val_loss_list)  
    accuracy = accuracy_score(y_true, y_pred)  
    precision = precision_score(y_true, y_pred, zero_division=0)  
    recall = recall_score(y_true, y_pred, zero_division=0)  
    f1 = f1_score(y_true, y_pred, zero_division=0)  
    
    # 只有当正负样本都存在时才计算AUC  
    auc = 0.0  
    if len(np.unique(y_true)) > 1:  
        auc = roc_auc_score(y_true, y_prob)  
    
    # 使用wandb记录验证指标  
    wandb_metrics = {  
        "val/loss": avg_val_loss,  
        "val/accuracy": accuracy,  
        "val/precision": precision,  
        "val/recall": recall,  
        "val/f1_score": f1,  
        "val/auc": auc  
    }  
    
    # 记录指标  
    wandb.log(wandb_metrics, step=epoch)  
    
    # 打印验证信息到日志  
    logger.info(f"Validation - Epoch {epoch}, Avg Loss: {avg_val_loss:.4f}, Accuracy: {accuracy:.4f}, F1: {f1:.4f}, AUC: {auc:.4f}")  
    
    # 如果保存了CT图像，记录信息  
    if epoch % 50 == 0 and output_dir is not None and 'images_to_save_count' in locals():  
        logger.info(f"Saved {images_to_save_count} validation CT images to {save_dir}")  
    
    return auc, avg_val_loss  # 返回F1分数作为主要评估指标  

# ==============================================================================
# 【新增】OOD 测试函数
# ==============================================================================
def test_ood_one_epoch(ood_loader, model, epoch, logger, device):
    """
    在OOD测试集上评估模型，并记录到wandb/swanlab
    此函数基于 3_test_ood.py 中的逻辑
    """
    model.eval() # 切换到评估模式
    all_labels, all_preds_probs = [], []
    
    logger.info(f"Running OOD Test after epoch {epoch}")
    
    with torch.no_grad():
        ood_loader_tqdm = tqdm(ood_loader, desc=f"Epoch {epoch} OOD Testing", leave=True)
        
        for iter, data in enumerate(ood_loader_tqdm):
            # OOD_Dataset 返回 (CT图像, 标签, patient_id)
            images, labels, _ = data 
            images, labels = images.to(device), labels.to(device).float()
            
            outputs = model(images)
            preds_probs = torch.sigmoid(outputs).squeeze(1)
            
            all_labels.extend(labels.cpu().numpy())
            all_preds_probs.extend(preds_probs.cpu().numpy())
    
    all_labels = np.array(all_labels)
    all_preds_probs = np.array(all_preds_probs)
    
    # --- 计算指标 ---
    auc = 0.0
    if len(np.unique(all_labels)) < 2:
        logger.warning(f"OOD 测试集在 Epoch {epoch} 只有一个类别, 无法计算 AUC。")
        auc = 0.0
    else:
        auc = roc_auc_score(all_labels, all_preds_probs)
    
    all_preds_binary = (all_preds_probs >= 0.5).astype(int)
    accuracy = accuracy_score(all_labels, all_preds_binary)
    precision = precision_score(all_labels, all_preds_binary, zero_division=0)
    recall = recall_score(all_labels, all_preds_binary, zero_division=0)
    f1 = f1_score(all_labels, all_preds_binary, zero_division=0)
    
    # --- 记录到 Wandb (Swanlab会自动同步) ---
    wandb_metrics = {
        "ood/auc": auc,
        "ood/accuracy": accuracy,
        "ood/precision": precision,
        "ood/recall": recall,
        "ood/f1_score": f1,
    }
    # 使用 step=epoch 来确保日志按 epoch 对齐
    wandb.log(wandb_metrics, step=epoch)
    
    # --- 打印到日志 ---
    logger.info(f"OOD Test - Epoch {epoch}, AUC: {auc:.4f}, Accuracy: {accuracy:.4f}, F1: {f1:.4f}")
    
    # 注意：不需要在这里调回 model.train()
    # 主循环在下一轮 train_one_epoch 的开头会自动设置
    
    return auc # 返回OOD AUC，以备将来使用