import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset 
import timm
from datasets.dataset import NW_datasets, OOD_Dataset
from tensorboardX import SummaryWriter
from models.ymamba.ymamba import ClassifierMambaV1

from engine import *
import os
import sys

from utils import *
from configs.config import setting_config
import random
import warnings
import swanlab
from datetime import datetime
swanlab.sync_wandb()

warnings.filterwarnings("ignore")



def main(config):

    print('#----------Creating logger----------#')
    wandb.init(project="NW", config={"epochs": config.epochs, "batch_size": config.batch_size, "learning_rate": config.lr})
    sys.path.append(config.work_dir + '/')
    log_dir = os.path.join(config.work_dir, 'log')
    checkpoint_dir = os.path.join(config.work_dir, 'checkpoints')
    # resume_model = os.path.join(checkpoint_dir, 'latest.pth')
    resume_model='/path/to/checkpoints.pth'
    outputs = os.path.join(config.work_dir, 'outputs')
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)
    if not os.path.exists(outputs):
        os.makedirs(outputs)

    global logger
    logger = get_logger('train', log_dir)
    global writer
    writer = SummaryWriter(config.work_dir + 'summary')

    log_config_info(config, logger)





    print('#----------GPU init----------#')
    os.environ["CUDA_VISIBLE_DEVICES"] = config.gpu_id
    set_seed(config.seed)
    torch.cuda.empty_cache()
    print("CUDA_VISIBLE_DEVICES:", os.environ["CUDA_VISIBLE_DEVICES"])


    print('#----------Checking available GPUs----------#')
    num_gpus = torch.cuda.device_count()
    print(f'Number of available GPUs: {num_gpus}')

    # 打印每个 GPU 的信息
    for i in range(num_gpus):
        gpu_properties = torch.cuda.get_device_properties(i)
        print(f'GPU {i}: {gpu_properties.name}, Memory: {gpu_properties.total_memory / (1024 ** 2):.2f} MB')


    print('#----------Preparing dataset----------#')
    DATA_SPLIT_SEED = 607
    print(f"数据划分种子: {DATA_SPLIT_SEED}")
    # [新增] 自动生成带时间戳的可视化目录
    # 例如: ./check_data/segmamba__Friday_14_November_...
    current_time_str = datetime.now().strftime('%A_%d_%B_%Y_%Hh_%Mm_%Ss')
    experiment_id = f"{config.network}__{current_time_str}"
    viz_root_dir = os.path.join('./check_data', experiment_id)
    
    # 定义子目录
    train_viz_dir = os.path.join(viz_root_dir, 'train')
    val_viz_dir = os.path.join(viz_root_dir, 'val')
    ood_viz_dir = os.path.join(viz_root_dir, 'ood')
    
    logger.info(f"数据检查可视化将保存至: {viz_root_dir}")

    # 1. 训练集 (传入 train_viz_dir)
    train_dataset = NW_datasets(config.train_data_path, 
                                train=True, 
                                time_based_split=False,  
                                seed=DATA_SPLIT_SEED,
                                visualize_samples=True,         # <--- 开启可视化
                                num_viz_samples=20,             # <--- 保存前20张
                                viz_save_dir=train_viz_dir      # <--- 传入带时间戳的子目录
                                )
    train_loader = DataLoader(train_dataset,
                                batch_size=config.batch_size, 
                                shuffle=True,
                                pin_memory=True,
                                num_workers=config.num_workers)
    
    # 2. 验证集 (传入 val_viz_dir)
    val_dataset = NW_datasets(config.train_data_path, 
                              val=True, 
                              time_based_split=False,
                              seed=DATA_SPLIT_SEED,
                              visualize_samples=True,           # <--- 开启可视化
                              num_viz_samples=20,
                              viz_save_dir=val_viz_dir          # <--- 传入带时间戳的子目录
                              )
    val_loader = DataLoader(val_dataset,
                                batch_size=1,
                                shuffle=False,
                                pin_memory=True, 
                                num_workers=config.num_workers,
                                drop_last=True)
    
    # 测试集 (不需要可视化，保持原样)
    test_dataset = NW_datasets(config.test_data_path, test=True)  
    test_loader = DataLoader(test_dataset,
                            batch_size=1,
                            shuffle=False,
                            pin_memory=True, 
                            num_workers=config.num_workers,
                            drop_last=False)

    print('#----------Preparing OOD dataset----------#')
    # 硬编码加载 OOD 测试集路径
    ood_data_path = '/path/to/masked_aki_dataset_new.h5'

    try:
        # 3. OOD 数据集 (传入 ood_viz_dir)
        ood_dataset = OOD_Dataset(h5_path=ood_data_path,
                                  visualize_samples=True,       # <--- 开启可视化
                                  num_viz_samples=20,
                                  viz_save_dir=ood_viz_dir      # <--- 传入带时间戳的子目录
                                  )
        ood_loader = DataLoader(ood_dataset,
                                batch_size=config.batch_size, # 可以复用训练的batch_size
                                shuffle=False,
                                pin_memory=True,
                                num_workers=config.num_workers)
        logger.info(f"OOD 测试集加载成功: {ood_data_path}, 共 {len(ood_dataset)} 个样本。")
    except FileNotFoundError:
        logger.error(f"OOD 测试集文件未找到: {ood_data_path}。将跳过OOD测试。")
        ood_loader = None
    except Exception as e:
        logger.error(f"加载OOD测试集时出错: {e}。将跳过OOD测试。")
        ood_loader = None
    

    

    print('#----------Preparing Model----------#')  
    model_cfg = {  
        'num_classes': 1,  # 修改为1，表示单通道输出的二分类  
        'input_channels': config.input_channels,  
        'depths': config.model_depth,  
        'feat_size': [48, 96, 192, 384],  # 特征通道配置  
        'batch_normalization': True,  
        'load_ckpt_path': None  
    }  

    # 实例化分类模型 - 使用新的ClassifierMamba代替SegMamba  
    model = ClassifierMambaV1(  
        # 基础参数  
        in_chans=model_cfg['input_channels'],  # 输入通道数  
        num_classes=model_cfg['num_classes'],  # 分类输出类别数（1表示单通道输出二分类）  
        
        # 架构参数  
        depths=[2, 2, 2, 2],                  # 每个stage的TSMamba block数量  
        feat_size=model_cfg['feat_size'],     # 特征通道数配置  
        
        # 其他可选参数  
        drop_path_rate=0,                     # dropout率  
        layer_scale_init_value=1e-6,          # 层缩放初始值  
        hidden_size=768,                      # 隐藏层大小  
        norm_name="instance",                 # 归一化类型  
        conv_block=True,                      # 是否使用卷积块  
        res_block=True,                       # 是否使用残差块  
        spatial_dims=3,                       # 空间维度(3D)  
        dropout_rate=0.2,                     # 分类器中的dropout比率（新增）  
    )  

    # print(model)  # 打印基本结构 
    # model = torch.nn.DataParallel(model,device_ids=[0, 1, 2, 3])  # 包裹在DataParallel中
    # model = model.cuda()  # 将模型移到GPU上
    # 使用DataParallel
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    if torch.cuda.device_count() > 1:
        print("Using", torch.cuda.device_count(), "GPUs!")
        model = nn.DataParallel(model)  # 包裹模型，实现数据并行
        # print(model)

    # 检查模型是否在多卡模式下运行
    if isinstance(model, torch.nn.DataParallel):
        print("Model is wrapped in DataParallel.")
        logger.info("Model is using DataParallel for multi-GPU training.")
    else:
        print("Model is NOT wrapped in DataParallel, running on a single GPU.")
        logger.info("Model is running on a single GPU.")




    print('#----------Prepareing loss, opt, sch and amp----------#')
    # criterion = config.criterion
    criterion= config.abnormal_criterion.to(device)  # 异常检测任务损失函数
    # 确保传入 pos_weight（如果原先没有传入）
    val_criterion = config.val_criterion.to(device)

    optimizer = get_optimizer(config, model)
    scheduler = get_scheduler(config, optimizer)

    # 加载预训练权重（如果存在）  
    if os.path.exists(resume_model):  
        print('\n=== Loading Checkpoint ===')  
        checkpoint = torch.load(resume_model, map_location=torch.device('cpu'))  
        state_dict = checkpoint['model_state_dict']  
        
        # 获取当前模型的状态字典  
        model_dict = model.state_dict()  
        
        # 创建新的状态字典来存储匹配的权重  
        new_state_dict = {}  
        matched_vit = 0  
        matched_encoder = 0  
        
        # 处理DataParallel的情况  
        if list(state_dict.keys())[0].startswith('module.'):  
            state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}  
        
        # 特别注意：编码器部分的权重匹配
        encoder_mappings = {
            'vit': 'vit',
            'encoder1': 'encoder1',
            'encoder2': 'encoder2', 
            'encoder3': 'encoder3',
            'encoder4': 'encoder4',
            'encoder5': 'encoder5'
        }
        
        # 匹配权重  
        for model_key, checkpoint_key in encoder_mappings.items():
            for k in model_dict.keys():
                if checkpoint_key in k:
                    checkpoint_k = k
                    if checkpoint_k in state_dict and state_dict[checkpoint_k].shape == model_dict[k].shape:
                        new_state_dict[k] = state_dict[checkpoint_k]
                        
                        if 'vit' in k:
                            matched_vit += 1
                        elif 'encoder' in k:
                            matched_encoder += 1
        
        # 更新模型权重  
        if len(new_state_dict) > 0:  
            try:  
                # 只更新匹配的权重  
                model.load_state_dict(new_state_dict, strict=False)
                print(f"\nSuccessfully loaded encoder weights")
                print(f"Matched ViT parameters: {matched_vit}")
                print(f"Matched Encoder parameters: {matched_encoder}")
                print(f"Total matched parameters: {len(new_state_dict)}")
            except Exception as e:  
                print(f"\nError loading weights: {str(e)}")  
                traceback.print_exc()  
        else:  
            print("\nWARNING: No encoder weights were loaded!")  
        
        # 冻结编码器  
        if config.freeze_encoder:  
            try:  
                # 冻结 vit 和 encoder 参数
                for name, param in model.named_parameters():
                    if any(x in name for x in ['vit', 'encoder1', 'encoder2', 'encoder3', 'encoder4', 'encoder5']):
                        param.requires_grad = False
                print("Encoder has been frozen for transfer learning")
            except Exception as e:  
                print(f"Error freezing encoder: {str(e)}")  
                traceback.print_exc()  
        
        log_info = f'Loaded pretrained weights from {resume_model}'
        logger.info(log_info)


    print('#----------Set other params----------#')
    min_loss = 999
    start_epoch = 1
    min_epoch = 1



    # 加载预训练权重（如果存在）  
    if os.path.exists(resume_model):  
        print('\n=== Loading Checkpoint ===')  
        checkpoint = torch.load(resume_model, map_location=torch.device('cpu'))
        
        # 根据你的检查点结构选择正确的键
        state_dict = checkpoint['model_state_dict']  # 或 checkpoint['state_dict']
        
        # 获取模型的状态字典
        model_dict = model.state_dict()
        
        # 创建新的状态字典
        new_state_dict = {}
        matched_keys = []
        unmatched_checkpoint_keys = []
        unmatched_model_keys = []
        
        # 匹配可以直接使用的权重
        # 先处理检查点中的键
        for k, v in state_dict.items():
            # 为检查点的键添加 module. 前缀
            new_k = f'module.{k}' if not k.startswith('module.') else k
            
            if new_k in model_dict and model_dict[new_k].shape == v.shape:
                new_state_dict[new_k] = v
                matched_keys.append(k)
            else:
                unmatched_checkpoint_keys.append(k)
        
        # 检查模型中未匹配的键
        for k in model_dict.keys():
            if k not in new_state_dict:
                unmatched_model_keys.append(k)
        
        # 打印匹配信息
        print("\n=== Weight Loading Summary ===")
        print(f"Total matched parameters: {len(matched_keys)}")
        print(f"Total unmatched checkpoint parameters: {len(unmatched_checkpoint_keys)}")
        print(f"Total unmatched model parameters: {len(unmatched_model_keys)}")
        
        print("\n=== Unmatched Checkpoint Keys (Full List) ===")
        for k in unmatched_checkpoint_keys:
            print(f"  {k}")
        
        print("\n=== Unmatched Model Keys (Full List) ===")
        for k in unmatched_model_keys:
            print(f"  {k}")
        
        # 加载匹配的权重
        try:
            # 使用strict=False，允许部分权重加载
            model.load_state_dict(new_state_dict, strict=False)
            print("\nSuccessfully loaded partial weights")
        except Exception as e:
            print(f"\nError loading weights: {str(e)}")
            traceback.print_exc()
        
        # 打印模型参数可训练状态
        print("\n=== Parameter Trainability ===")
        total_params = 0
        trainable_params = 0
        
        for name, param in model.named_parameters():
            total_params += param.numel()
            
            # 根据不同模块设置可训练状态
            if 'vit' in name or 'encoder' in name:
                # 编码器：根据配置决定是否冻结
                param.requires_grad = not config.freeze_encoder
                print(f"{name}: {'Frozen' if not param.requires_grad else 'Trainable'}")
            elif 'decoder' in name or 'classifier' in name:
                # 解码器和分类器：始终保持可训练
                param.requires_grad = True
                print(f"{name}: Trainable")
            
            # 统计可训练参数
            if param.requires_grad:
                trainable_params += param.numel()
        
        # 打印参数统计
        print(f"\nTotal Parameters: {total_params}")
        print(f"Trainable Parameters: {trainable_params}")
        print(f"Trainable Percentage: {trainable_params/total_params*100:.2f}%")
        
        log_info = f'Loaded pretrained weights from {resume_model}'
        logger.info(log_info)




    step = 0  
    best_auc = 0  # 使用F1分数作为主要评估指标  
    best_epoch = 0  
    print('#   ----------Training----------#')  

    # 创建CT图像保存目录  
    ct_images_dir = os.path.join(outputs, 'ct_images')  
    os.makedirs(ct_images_dir, exist_ok=True)  
    logger.info(f"CT images will be saved to: {ct_images_dir}")  

    for epoch in range(start_epoch, config.epochs + 1):  

        torch.cuda.empty_cache()  

        # 训练阶段  
        step = train_one_epoch(  
            train_loader,  
            model,  
            criterion,  # 分类任务损失函数  
            optimizer,  
            scheduler,  
            epoch,  
            step,  
            logger,  
            device,  
            output_dir=ct_images_dir  # 添加输出目录参数  
        )  

        # 验证阶段  
        val_auc, val_loss = valid_one_epoch(  
            val_loader,  
            model,  
            val_criterion,  # 分类任务损失函数  
            epoch,  
            logger,  
            device,  
            output_dir=ct_images_dir  # 添加输出目录参数  
        )  
        # OOD 测试阶段
        if ood_loader is not None:
            test_ood_one_epoch(
                ood_loader=ood_loader,
                model=model,
                epoch=epoch,
                logger=logger,
                device=device
            )
        else:
            logger.info(f"Epoch {epoch} - 跳过 OOD 测试 (Loader 未成功初始化)。")

        # 保存最佳模型（基于验证集F1分数）  
        if val_auc > best_auc:  
            best_auc = val_auc  
            best_epoch = epoch  
            # 保存最佳模型  
            torch.save(  
                {  
                    'epoch': epoch,  
                    'best_f1': best_auc,  
                    'best_epoch': best_epoch,  
                    'val_loss': val_loss,  
                    'model_state_dict': model.module.state_dict() if torch.cuda.device_count() > 1 else model.state_dict(),  
                    'optimizer_state_dict': optimizer.state_dict(),  
                    'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,  
                },   
                os.path.join(checkpoint_dir, 'best.pth')  
            )  
            logger.info(f"New best model saved with auc score: {best_auc:.4f}")  
        
        # 定期保存检查点  
        if epoch % config.save_interval == 0:  
            torch.save(  
                {  
                    'epoch': epoch,  
                    'best_f1': best_auc,  
                    'val_f1': val_auc,  
                    'val_loss': val_loss,  
                    'model_state_dict': model.module.state_dict() if torch.cuda.device_count() > 1 else model.state_dict(),  
                    'optimizer_state_dict': optimizer.state_dict(),  
                    'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,  
                },   
                os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch}.pth')  
            )  
            logger.info(f"Checkpoint saved at epoch {epoch}")  

        # 保存最新模型  
        torch.save(  
            {  
                'epoch': epoch,  
                'best_f1': best_auc,  
                'best_epoch': best_epoch,  
                'val_f1': val_auc,  
                'val_loss': val_loss,  
                'model_state_dict': model.module.state_dict() if torch.cuda.device_count() > 1 else model.state_dict(),  
                'optimizer_state_dict': optimizer.state_dict(),  
                'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,  
            },   
            os.path.join(checkpoint_dir, 'latest.pth')  
        )  

        # 记录当前训练状态  
        logger.info(  
            f"Epoch {epoch} - "  
            f"Val F1: {val_auc:.4f}, "  
            f"Val Loss: {val_loss:.4f}, "  
            f"Best F1: {best_auc:.4f} (Epoch {best_epoch})"  
        )  


if __name__ == '__main__':
    config = setting_config
    main(config)