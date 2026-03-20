from torch.utils.data import Dataset
import os
import torch
import h5py
import numpy as np
import nibabel as nib
from datetime import datetime
import random
from scipy import ndimage
from scipy.ndimage import zoom
import matplotlib.pyplot as plt  # [新增] 必须导入这个


def visualize_ct_slices_func(ct_img, info_text, save_path, num_slices=5, save_nifti=True):
    """
    可视化CT图像的三个正交平面的多个切片，并可选保存为nii.gz格式
    
    Args:
        ct_img: CT图像数据
        info_text: 标题信息
        save_path: 保存路径（图片）
        num_slices: 每个方向显示的切片数量，默认5个
        save_nifti: 是否保存为nii.gz文件，默认False
    """
    # 转换为numpy数组
    if isinstance(ct_img, torch.Tensor):
        ct_img = ct_img.numpy()
    
    # 适配维度: 如果是 [C, D, H, W] 或 [1, D, H, W]，取第一个通道
    if ct_img.ndim == 4:
        ct_img = ct_img[0]
    
    # 此时应为 [D, H, W]
    d0, d1, d2 = ct_img.shape
    
    # ========== 保存nii.gz文件 ==========
    if save_nifti and save_path:
        try:
            # 生成nifti文件路径
            nifti_path = save_path.replace('.png', '.nii.gz').replace('.jpg', '.nii.gz')
            if not nifti_path.endswith('.nii.gz'):
                nifti_path = save_path + '.nii.gz'
            
            # 创建affine矩阵（单位矩阵，表示体素间距为1mm）
            # 如果你有真实的spacing信息，可以修改这里
            affine = np.eye(4)
            # affine[0, 0] = spacing[0]  # 如果有真实spacing
            # affine[1, 1] = spacing[1]
            # affine[2, 2] = spacing[2]
            
            # 创建Nifti图像对象
            # 注意：nibabel期望的维度顺序通常是 [W, H, D]，需要转置
            ct_img_nifti = np.transpose(ct_img, (2, 1, 0))  # [D, H, W] -> [W, H, D]
            
            nifti_img = nib.Nifti1Image(ct_img_nifti, affine)
            
            # 保存为nii.gz
            nib.save(nifti_img, nifti_path)
            print(f"✓ 已保存Nifti文件: {nifti_path}")
            print(f"  - 原始shape: {ct_img.shape} [D, H, W]")
            print(f"  - Nifti shape: {ct_img_nifti.shape} [W, H, D]")
            print(f"  - 数据范围: [{ct_img.min():.2f}, {ct_img.max():.2f}]")
            
        except Exception as e:
            print(f"✗ 保存Nifti文件失败: {e}")
    
    # ========== 可视化部分 ==========
    # 计算每个方向的切片索引（均匀分布）
    indices_0 = np.linspace(d0 // 4, d0 * 3 // 4, num_slices, dtype=int)  # Axial
    indices_1 = np.linspace(d1 // 4, d1 * 3 // 4, num_slices, dtype=int)  # Coronal
    indices_2 = np.linspace(d2 // 4, d2 * 3 // 4, num_slices, dtype=int)  # Sagittal
    
    # 创建子图: 3行(3个方向) x num_slices列
    fig, axes = plt.subplots(3, num_slices, figsize=(3*num_slices, 9))
    fig.suptitle(f'{info_text}\nShape: {ct_img.shape}, Range: [{ct_img.min():.2f}, {ct_img.max():.2f}]', 
                 fontsize=12, y=0.995)
    
    directions = ['Axial (D)', 'Coronal (H)', 'Sagittal (W)']
    
    # 绘制Axial切片
    for col, idx in enumerate(indices_0):
        slice_img = ct_img[idx, :, :]
        im = axes[0, col].imshow(slice_img, cmap='gray', aspect='auto')
        axes[0, col].set_title(f'{directions[0]}\nSlice {idx}/{d0}', fontsize=9)
        axes[0, col].axis('off')
        if col == num_slices - 1:  # 只在最后一列添加colorbar
            plt.colorbar(im, ax=axes[0, col], fraction=0.046, pad=0.04)
    
    # 绘制Coronal切片
    for col, idx in enumerate(indices_1):
        slice_img = ct_img[:, idx, :]
        im = axes[1, col].imshow(slice_img, cmap='gray', aspect='auto')
        axes[1, col].set_title(f'{directions[1]}\nSlice {idx}/{d1}', fontsize=9)
        axes[1, col].axis('off')
        if col == num_slices - 1:
            plt.colorbar(im, ax=axes[1, col], fraction=0.046, pad=0.04)
    
    # 绘制Sagittal切片
    for col, idx in enumerate(indices_2):
        slice_img = ct_img[:, :, idx]
        im = axes[2, col].imshow(slice_img, cmap='gray', aspect='auto')
        axes[2, col].set_title(f'{directions[2]}\nSlice {idx}/{d2}', fontsize=9)
        axes[2, col].axis('off')
        if col == num_slices - 1:
            plt.colorbar(im, ax=axes[2, col], fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    
    if save_path:
        try:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ 已保存可视化图片: {save_path}")
        except Exception as e:
            print(f"✗ 保存图片失败: {e}")
        plt.close()
    else:
        plt.show()


class NW_datasets(Dataset):   
    def __init__(self, h5_path, train=False, val=False, test=False, seed=42, time_based_split=True,
                 visualize_samples=False, num_viz_samples=20, viz_save_dir='./check_data/train'):  
        """  
        初始化数据集 
        :param visualize_samples: [新增] 是否开启可视化
        :param num_viz_samples: [新增] 可视化多少个样本
        :param viz_save_dir: [新增] 图片保存路径
        """  
        super(NW_datasets, self).__init__()  
        self.h5_path = h5_path  
        self.is_test = test  # 记录是否为测试集  
        self.time_based_split = time_based_split  # 记录分割方式  

        # [新增] 可视化配置
        self.visualize_samples = visualize_samples
        self.num_viz_samples = num_viz_samples
        self.viz_save_dir = viz_save_dir

        # 验证 HDF5 文件是否存在  
        if not os.path.exists(self.h5_path):  
            raise FileNotFoundError(f"HDF5 文件未找到: {self.h5_path}")  

        # 打开 HDF5 文件，记录所有样本的名称、时间和标签  
        self.data_keys = []  
        self.time_dict = {}  
        self.label_dict = {}  # 记录每个样本的标签  
        
        with h5py.File(self.h5_path, 'r') as f:  
            for key in f.keys():  
                # 检查是否有label数据集  
                if 'label' in f[key]:  
                    # 提取标签信息  
                    label = f[key]['label'][()]  
                    if isinstance(label, np.ndarray):  
                        label = label[0]  
                    label = int(label)  
                    
                    # 提取时间信息并将其保存  
                    time_str = f[key]['time'][()]  
                    if isinstance(time_str, bytes):  
                        time_str = time_str.decode('utf-8')  
                    
                    # 将时间字符串转换为datetime对象以便排序  
                    try:  
                        time_obj = datetime.strptime(time_str, "%Y-%m-%d")  
                        
                        self.data_keys.append(key)  
                        self.time_dict[key] = time_obj  
                        self.label_dict[key] = label  # 保存标签  
                    except ValueError:  
                        print(f"警告: 无法解析时间 '{time_str}' 对于样本 '{key}'，将跳过该样本")  

        # 确保只有一个模式被激活  
        modes = sum([train, val, test])  
        if modes != 1:  
            raise ValueError("必须且只能指定 train, val 或 test 中的一个为 True")  

        # 设置随机种子以确保可重复性  
        random.seed(seed)  
        
        # 创建训练集和验证集的索引列表，用于后续计算阳性率  
        self.train_indices = []  
        self.val_indices = []  

        if test:  
            # 测试模式：使用所有测试数据  
            self.subset_indices = list(range(len(self.data_keys)))  
        else:  
            total_size = len(self.data_keys)  
            train_size = int(total_size * 0.8)  # 80%用于训练  
            
            if time_based_split:  
                # 基于时间顺序的8:2分割  
                # 按时间排序数据  
                sorted_items = sorted(self.time_dict.items(), key=lambda x: x[1])  
                sorted_keys = [item[0] for item in sorted_items]  
                
                # 建立从key到原始索引的映射  
                key_to_index = {key: i for i, key in enumerate(self.data_keys)}  
                
                # 创建训练集和验证集的索引  
                self.train_indices = [key_to_index[key] for key in sorted_keys[:train_size]]  
                self.val_indices = [key_to_index[key] for key in sorted_keys[train_size:]]  
                
                # 根据模式选择对应的索引  
                if train:  
                    self.subset_indices = self.train_indices  
                else:  # val  
                    self.subset_indices = self.val_indices  
            else:  
                # 随机8:2分割  
                all_indices = list(range(len(self.data_keys)))  
                random.shuffle(all_indices)  # 随机打乱索引  
                
                self.train_indices = all_indices[:train_size]  
                self.val_indices = all_indices[train_size:]  
                
                # 根据模式选择对应的索引  
                if train:  
                    self.subset_indices = self.train_indices  
                else:  # val  
                    self.subset_indices = self.val_indices  
        
        # 计算并打印阳性率  
        if train or val:  
            self._compute_positive_rate(train)  

        # [新增] 初始化结束时执行可视化
        if self.visualize_samples:
            self._run_visualization()
    
    def _compute_positive_rate(self, is_train):  
        """计算并打印训练集和验证集的阳性率"""  
        # 计算训练集的阳性率  
        train_total = len(self.train_indices)  
        train_positive = sum(1 for i in self.train_indices if self.label_dict[self.data_keys[i]] == 1)  
        train_positive_rate = (train_positive / train_total * 100) if train_total > 0 else 0  
        
        # 计算验证集的阳性率  
        val_total = len(self.val_indices)  
        val_positive = sum(1 for i in self.val_indices if self.label_dict[self.data_keys[i]] == 1)  
        val_positive_rate = (val_positive / val_total * 100) if val_total > 0 else 0  
        
        # 计算当前数据集的统计信息  
        current_set = "训练集" if is_train else "验证集"  
        current_total = len(self.subset_indices)  
        current_positive = sum(1 for i in self.subset_indices if self.label_dict[self.data_keys[i]] == 1)  
        current_positive_rate = (current_positive / current_total * 100) if current_total > 0 else 0  
        
        # 打印所有结果  
        split_method = "时间顺序" if self.time_based_split else "随机"  
        print(f"\n按{split_method}8:2分割数据集的阳性率统计:")  
        print(f"训练集: {train_total}例, 阳性{train_positive}例, 阳性率 {train_positive_rate:.2f}%")  
        print(f"验证集: {val_total}例, 阳性{val_positive}例, 阳性率 {val_positive_rate:.2f}%")  
        print(f"当前{current_set}: {current_total}例, 阳性{current_positive}例, 阳性率 {current_positive_rate:.2f}%")  
        
        # 计算训练集和验证集的年份范围 
        if len(self.train_indices) > 0: 
            train_years = [self.time_dict[self.data_keys[i]].year for i in self.train_indices]  
            print(f"训练集年份范围: {min(train_years)} - {max(train_years)}")  
        if len(self.val_indices) > 0:
            val_years = [self.time_dict[self.data_keys[i]].year for i in self.val_indices]  
            print(f"验证集年份范围: {min(val_years)} - {max(val_years)}")  


    def reorient_image(self, img_data, affine):  
        """  
        使用nibabel重新定向图像  
        :param img_data: 图像数据 [H,W,D]  
        :param affine: 仿射矩阵  
        :return: 重新定向后的图像数据  
        """  
        # 创建nifti对象  
        nii_img = nib.Nifti1Image(img_data, affine)  
        
        # 获取当前方向  
        current_orientation = nib.aff2axcodes(affine)  
        
        # 目标方向 (RAS方向是医学影像的标准方向)  
        target_orientation = ('R', 'A', 'S')  
        
        # 仅当方向不同时才进行重新定向  
        if current_orientation != target_orientation:  
            try:
                # 使用nibabel重新定向到RAS  
                ras_nii = nib.as_closest_canonical(nii_img)  
                # 获取重新定向后的数据和仿射矩阵  
                reoriented_data = ras_nii.get_fdata()  
                return reoriented_data  
            except Exception as e:
                # print(f"Reorient failed: {e}")
                return img_data
            
        return img_data  

    def __getitem__(self, index):  
        """  
        根据索引获取数据项  
        :param index: 数据索引  
        :return: 测试集模式：(CT图像, 文件名)；训练/验证集模式：(CT图像, 标签, 时间)  
        """  
        # 获取样本的键  
        data_index = self.subset_indices[index]  
        sample_key = self.data_keys[data_index]  
        file_name = sample_key  

        # 从 HDF5 文件加载数据  
        with h5py.File(self.h5_path, 'r') as f:  
            # 加载CT图像 - 形状为 [1,H,W,D]  
            ct_img = f[sample_key]['ct'][:]  
            
            # 加载标签和时间信息  
            label_data = f[sample_key]['label'][()]  
            time_data = f[sample_key]['time'][()]  
            
            # 字节类型转换为字符串  
            if isinstance(time_data, bytes):  
                time_data = time_data.decode('utf-8')  
            
            # 如果存在仿射矩阵，应用仿射变换  
            if 'affine_ct' in f[sample_key]:  
                affine = f[sample_key]['affine_ct'][:]  
                
                # 去除通道维度，转换为 [H,W,D]  
                ct_data = np.squeeze(ct_img, axis=0)  
                
                # 应用重新定向  
                try:  
                    reoriented_ct = self.reorient_image(ct_data, affine)  
                    # 添加通道维度，变回 [1,H,W,D]  
                    ct_img = np.expand_dims(reoriented_ct, axis=0)  
                except Exception as e:  
                    print(f"重新定向CT图像时出错: {e}")  
                    # 保持原样  
                    pass  

        # 转换为 PyTorch 张量  
        ct_img = torch.tensor(ct_img, dtype=torch.float32)  
        
        # 确保标签是张量  
        if isinstance(label_data, np.ndarray):  
            label = torch.tensor(label_data, dtype=torch.long)  
        else:  
            # 如果是单个值，确保它是长整型的张量  
            label = torch.tensor([label_data], dtype=torch.long)  
        
        # 测试集模式下返回 CT 图像和文件名  
        if self.is_test:  
            return ct_img, file_name  
        else:  
            # 训练/验证模式下返回 CT 图像、标签和时间  
            return ct_img, label, time_data  

    def __len__(self):  
        """  
        返回数据集的大小  
        """  
        return len(self.subset_indices)   

    # [新增] 执行可视化
    def _run_visualization(self):
        """执行可视化保存"""
        if not os.path.exists(self.viz_save_dir):
            os.makedirs(self.viz_save_dir)
        
        print(f"--- 可视化 {self.viz_save_dir} 中... ---")
        # 确保不超过数据集大小
        count = min(self.num_viz_samples, len(self.subset_indices))
        
        for i in range(count):
            # 调用 __getitem__ 获取真正进入网络的数据
            result = self.__getitem__(i)
            
            # --- 修改开始：获取真实的 Patient ID ---
            if self.is_test:
                # 测试模式下 __getitem__ 返回 (ct_img, file_name)
                ct_img, key = result
                patient_id = key  # 直接使用返回的文件名/ID
                info = f"ID: {key}"
            else:
                # 训练/验证模式下 __getitem__ 返回 (ct_img, label, time_data)
                ct_img, label, time_d = result
                
                # 通过当前的索引找到原始的 key (即病人ID)
                data_index = self.subset_indices[i]
                patient_id = self.data_keys[data_index]
                
                # label 可能是 tensor
                lbl_val = label.item() if isinstance(label, torch.Tensor) else label
                info = f"ID: {patient_id} | L: {lbl_val} | T: {time_d}"
            
            # 使用真实的 patient_id 作为文件名
            # visualize_ct_slices_func 会自动根据这个路径生成 .png 和 .nii.gz
            save_path = os.path.join(self.viz_save_dir, f"{patient_id}.png")
            # --- 修改结束 ---

            visualize_ct_slices_func(ct_img, info, save_path)
        print(f"--- 可视化完成 ---")


def random_rot_flip(image, label):
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    return image, label


def random_rotate(image, label):
    angle = np.random.randint(-20, 20)
    image = ndimage.rotate(image, angle, order=0, reshape=False)
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    return image, label


class RandomGenerator(object):
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample['image'], sample['label']

        if random.random() > 0.5:
            image, label = random_rot_flip(image, label)
        elif random.random() > 0.5:
            image, label = random_rotate(image, label)
        x, y = image.shape
        if x != self.output_size[0] or y != self.output_size[1]:
            image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=3)  # why not 3?
            label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        label = torch.from_numpy(label.astype(np.float32))
        sample = {'image': image, 'label': label.long()}
        return sample


class Synapse_dataset(Dataset):
    def __init__(self, base_dir, list_dir, split, transform=None):
        self.transform = transform  # using transform in torch!
        self.split = split
        self.sample_list = open(os.path.join(list_dir, self.split+'.txt')).readlines()
        self.data_dir = base_dir

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        if self.split == "train":
            slice_name = self.sample_list[idx].strip('\n')
            data_path = os.path.join(self.data_dir, slice_name+'.npz')
            data = np.load(data_path)
            image, label = data['image'], data['label']
        else:
            vol_name = self.sample_list[idx].strip('\n')
            filepath = self.data_dir + "/{}.npy.h5".format(vol_name)
            data = h5py.File(filepath)
            image, label = data['image'][:], data['label'][:]

        sample = {'image': image, 'label': label}
        if self.transform:
            sample = self.transform(sample)
        sample['case_name'] = self.sample_list[idx].strip('\n')
        return sample
        


class NW_datasets_5fold(Dataset):   
    def __init__(self, h5_path, train=True, seed=41):  
        """  
        初始化数据集，加载所有数据以供5折交叉验证使用  
        :param h5_path: HDF5 文件路径  
        :param train: 是否为训练数据（保留此参数是为了兼容性）  
        :param seed: 随机种子，用于一致性  
        """  
        super(NW_datasets_5fold, self).__init__()  
        self.h5_path = h5_path  
        
        # 验证 HDF5 文件是否存在  
        if not os.path.exists(self.h5_path):  
            raise FileNotFoundError(f"HDF5 文件未找到: {self.h5_path}")  

        # 打开 HDF5 文件，记录所有样本的名称、时间和标签  
        self.data_keys = []  
        self.time_dict = {}  
        self.label_dict = {}  # 记录每个样本的标签  
        
        with h5py.File(self.h5_path, 'r') as f:  
            for key in f.keys():  
                # 检查是否有label数据集  
                if 'label' in f[key]:  
                    # 提取标签信息  
                    label = f[key]['label'][()]  
                    if isinstance(label, np.ndarray):  
                        label = label[0]  
                    label = int(label)  
                    
                    # 提取时间信息并将其保存  
                    time_str = f[key]['time'][()]  
                    if isinstance(time_str, bytes):  
                        time_str = time_str.decode('utf-8')  
                    
                    # 将时间字符串转换为datetime对象以便排序  
                    try:  
                        time_obj = datetime.strptime(time_str, "%Y-%m-%d")  
                        
                        self.data_keys.append(key)  
                        self.time_dict[key] = time_obj  
                        self.label_dict[key] = label  # 保存标签  
                    except ValueError:  
                        print(f"警告: 无法解析时间 '{time_str}' 对于样本 '{key}'，将跳过该样本")  

        # 设置随机种子以确保可重复性  
        random.seed(seed)  
        
        # 所有的数据索引  
        self.all_indices = list(range(len(self.data_keys)))  
        
        # 计算并打印数据集统计信息  
        self._compute_dataset_stats()  
    
    def _compute_dataset_stats(self):  
        """计算并打印整个数据集的统计信息"""  
        total = len(self.data_keys)  
        positive = sum(1 for key in self.data_keys if self.label_dict[key] == 1)  
        positive_rate = (positive / total * 100) if total > 0 else 0  
        
        # 获取年份信息  
        years = [self.time_dict[key].year for key in self.data_keys]  
        min_year = min(years) if years else None  
        max_year = max(years) if years else None  
        
        # 打印数据集信息  
        print(f"\n完整数据集统计:")  
        print(f"总样本数: {total}例, 阳性{positive}例, 阳性率 {positive_rate:.2f}%")  
        if min_year and max_year:  
            print(f"数据集年份范围: {min_year} - {max_year}")  

    def reorient_image(self, img_data, affine):  
        """  
        使用nibabel重新定向图像  
        :param img_data: 图像数据 [H,W,D]  
        :param affine: 仿射矩阵  
        :return: 重新定向后的图像数据  
        """  
        # 创建nifti对象  
        nii_img = nib.Nifti1Image(img_data, affine)  
        
        # 获取当前方向  
        current_orientation = nib.aff2axcodes(affine)  
        
        # 目标方向 (RAS方向是医学影像的标准方向)  
        target_orientation = ('R', 'A', 'S')  
        
        # 仅当方向不同时才进行重新定向  
        if current_orientation != target_orientation:  
            # 使用nibabel重新定向到RAS  
            ras_nii = nib.as_closest_canonical(nii_img)  
            
            # 获取重新定向后的数据和仿射矩阵  
            reoriented_data = ras_nii.get_fdata()  
            return reoriented_data  
            
        return img_data  

    def __getitem__(self, index):  
        """  
        根据索引获取数据项  
        :param index: 数据索引  
        :return: (CT图像, 标签, 时间)  
        """  
        # 获取样本的键  
        sample_key = self.data_keys[index]  
        file_name = sample_key  

        # 从 HDF5 文件加载数据  
        with h5py.File(self.h5_path, 'r') as f:  
            # 加载CT图像 - 形状为 [1,H,W,D]  
            ct_img = f[sample_key]['ct'][:]  
            
            # 加载标签和时间信息  
            label_data = f[sample_key]['label'][()]  
            time_data = f[sample_key]['time'][()]  
            
            # 字节类型转换为字符串  
            if isinstance(time_data, bytes):  
                time_data = time_data.decode('utf-8')  
            
            # 如果存在仿射矩阵，应用仿射变换  
            if 'affine_ct' in f[sample_key]:  
                affine = f[sample_key]['affine_ct'][:]  
                
                # 去除通道维度，转换为 [H,W,D]  
                ct_data = np.squeeze(ct_img, axis=0)  
                
                # 应用重新定向  
                try:  
                    reoriented_ct = self.reorient_image(ct_data, affine)  
                    # 添加通道维度，变回 [1,H,W,D]  
                    ct_img = np.expand_dims(reoriented_ct, axis=0)  
                except Exception as e:  
                    print(f"重新定向CT图像时出错: {e}")  
                    # 保持原样  
                    pass  

        # 转换为 PyTorch 张量  
        ct_img = torch.tensor(ct_img, dtype=torch.float32)  
        
        # 确保标签是张量  
        if isinstance(label_data, np.ndarray):  
            label = torch.tensor(label_data, dtype=torch.long)  
        else:  
            # 如果是单个值，确保它是长整型的张量  
            label = torch.tensor([label_data], dtype=torch.long)  
        
        # 返回 CT 图像、标签和时间（还有文件名，这对于交叉验证跟踪很有用）  
        return ct_img, label, time_data  

    def __len__(self):  
        """  
        返回数据集的大小  
        """  
        return len(self.data_keys)  
    
    def get_time_dict(self):  
        """返回时间字典，可用于按时间划分折"""  
        return self.time_dict  
    
    def get_label_dict(self):  
        """返回标签字典，可用于分层抽样"""  
        return self.label_dict  
    



class NW_datasets_random(Dataset):   
    def __init__(self, h5_path, train=False, val=False, test=False, seed=42):  
        """  
        初始化数据集  
        :param h5_path: HDF5 文件路径  
        :param train: 是否为训练集  
        :param val: 是否为验证集  
        :param test: 是否为测试集  
        :param seed: 随机种子，用于划分一致性  
        """  
        super(NW_datasets_random, self).__init__()  
        self.h5_path = h5_path  
        self.is_test = test  # 记录是否为测试集  

        # 验证 HDF5 文件是否存在  
        if not os.path.exists(self.h5_path):  
            raise FileNotFoundError(f"HDF5 文件未找到: {self.h5_path}")  

        # 打开 HDF5 文件，记录所有样本的名称和时间  
        self.data_keys = []  
        self.time_dict = {}  
        
        with h5py.File(self.h5_path, 'r') as f:  
            for key in f.keys():  
                try:  
                    # 提取时间信息并将其保存  
                    time_str = f[key]['time'][()]  
                    if isinstance(time_str, bytes):  
                        time_str = time_str.decode('utf-8')  
                    
                    # 将时间字符串转换为datetime对象以便排序  
                    time_obj = datetime.strptime(time_str, "%Y-%m-%d")  
                    
                    self.data_keys.append(key)  
                    self.time_dict[key] = time_obj  
                except Exception as e:  
                    print(f"处理样本{key}的时间时出错: {e}")  
                    continue  

        # 确保只有一个模式被激活  
        modes = sum([train, val, test])  
        if modes != 1:  
            raise ValueError("必须且只能指定 train, val 或 test 中的一个为 True")  

        if test:  
            # 测试模式：使用所有测试数据  
            self.subset_indices = list(range(len(self.data_keys)))  
        else:  
            # 设置随机种子，确保可重复性
            random.seed(seed)
            
            all_indices = list(range(len(self.data_keys)))
            random.shuffle(all_indices)  # 使用固定种子打乱 
            
            # 训练或验证模式：按8:2比例划分（随机）  
            total_size = len(self.data_keys)  
            train_size = int(total_size * 0.8)  # 80%用于训练  
            
            # 根据模式选择对应的索引  
            if train:  
                # 使用随机的80%数据作为训练集  
                self.subset_indices = all_indices[:train_size]  
            else:  # val  
                # 使用随机的20%数据作为验证集  
                self.subset_indices = all_indices[train_size:]  

    def reorient_image(self, img_data, affine):  
        """  
        使用nibabel重新定向图像  
        
        :param img_data: 图像数据 [H,W,D]  
        :param affine: 仿射矩阵  
        :return: 重新定向后的图像数据  
        """  
        # 创建nifti对象  
        nii_img = nib.Nifti1Image(img_data, affine)  
        
        # 获取当前方向  
        current_orientation = nib.aff2axcodes(affine)  
        
        # 目标方向 (RAS方向是医学影像的标准方向)  
        target_orientation = ('R', 'A', 'S')  
        
        # 仅当方向不同时才进行重新定向  
        if current_orientation != target_orientation:  
            # 使用nibabel重新定向到RAS  
            ras_nii = nib.as_closest_canonical(nii_img)  
            
            # 获取重新定向后的数据和仿射矩阵  
            reoriented_data = ras_nii.get_fdata()  
            return reoriented_data  
            
        return img_data  

    def __getitem__(self, index):  
        """  
        根据索引获取数据项  
        :param index: 数据索引  
        :return: 测试集模式：(CT图像, 文件名)；训练/验证集模式：(CT图像, 标签, 时间)  
        """  
        # 获取样本的键  
        data_index = self.subset_indices[index]  
        sample_key = self.data_keys[data_index]  
        file_name = sample_key  

        # 从 HDF5 文件加载数据  
        with h5py.File(self.h5_path, 'r') as f:  
            # 加载CT图像 - 形状为 [1,H,W,D]  
            ct_img = f[sample_key]['ct'][:]  
            
            # 加载标签和时间信息  
            label_data = f[sample_key]['label'][()]  
            time_data = f[sample_key]['time'][()]  
            
            # 字节类型转换为字符串  
            if isinstance(time_data, bytes):  
                time_data = time_data.decode('utf-8')  
            
            # 如果存在仿射矩阵，应用仿射变换  
            if 'affine_ct' in f[sample_key]:  
                affine = f[sample_key]['affine_ct'][:]  
                
                # 去除通道维度，转换为 [H,W,D]  
                ct_data = np.squeeze(ct_img, axis=0)  
                
                # 应用重新定向  
                try:  
                    reoriented_ct = self.reorient_image(ct_data, affine)  
                    # 添加通道维度，变回 [1,H,W,D]  
                    ct_img = np.expand_dims(reoriented_ct, axis=0)  
                except Exception as e:  
                    print(f"重新定向CT图像时出错: {e}")  
                    # 保持原样  
                    pass  

        # 转换为 PyTorch 张量  
        ct_img = torch.tensor(ct_img, dtype=torch.float32)  
        
        # 确保标签是张量  
        if isinstance(label_data, np.ndarray):  
            label = torch.tensor(label_data, dtype=torch.long)  
        else:  
            # 如果是单个值，确保它是长整型的张量  
            label = torch.tensor([label_data], dtype=torch.long)  
        
        # 测试集模式下返回 CT 图像和文件名  
        if self.is_test:  
            return ct_img, file_name  
        else:  
            # 训练/验证模式下返回 CT 图像、标签和时间  
            return ct_img, label, time_data  

    def __len__(self):  
        """  
        返回数据集的大小  
        """  
        return len(self.subset_indices)  
# ==============================================================================
# 【新增】OOD 数据集类 (来自 3_test_ood.py)
# ==============================================================================
class OOD_Dataset(Dataset):
    """
    一个专为测试HDF5文件设计的独立数据集类。
    【重要】: 此版本已包含与训练时NW_datasets完全一致的图像方向重定向处理。
    """
    def __init__(self, h5_path, visualize_samples=False, num_viz_samples=20, viz_save_dir='./check_data/ood'):
        super(OOD_Dataset, self).__init__()
        self.h5_path = h5_path
        
        # [新增] 可视化配置
        self.visualize_samples = visualize_samples
        self.num_viz_samples = num_viz_samples
        self.viz_save_dir = viz_save_dir

        if not os.path.exists(self.h5_path):
            raise FileNotFoundError(f"HDF5 文件未找到: {self.h5_path}")

        # 【修改】初始化计数器和 ID 列表
        total_count = 0
        positive_count = 0
        self.patient_ids = [] 

        # 打开文件，获取所有 ID，并计算阳性率
        with h5py.File(self.h5_path, 'r') as f:
            self.patient_ids = list(f.keys()) # 先获取所有 keys
            total_count = len(self.patient_ids)

            # 遍历 keys 来获取标签并计数
            for patient_id in self.patient_ids: 
                try:
                    # 检查 'label' 是否存在
                    if 'label' in f[patient_id]:
                        label_data = f[patient_id]['label'][()]
                        # 处理可能的 numpy 数组形式
                        if isinstance(label_data, np.ndarray):
                            label_data = label_data[0]
                        # 计数阳性样本
                        if int(label_data) == 1:
                            positive_count += 1
                    else:
                        # 如果某个样本没有 label, 打印警告但不中断
                        print(f"警告: OOD 样本 '{patient_id}' 缺少 'label' 数据集。")
                except Exception as e:
                     # 处理读取标签时可能发生的其他错误
                     print(f"警告: 读取 OOD 样本 '{patient_id}' 标签时出错: {e}。")

        # 打印加载信息 (保持原有语句)
        print(f"在 {h5_path} 中成功加载 {len(self.patient_ids)} 个 OOD 测试样本。")

        # 【新增】计算并打印阳性率
        positive_rate = (positive_count / total_count * 100) if total_count > 0 else 0
        print(f"\nOOD 数据集阳性率统计:") # 添加换行符以分隔
        print(f"总样本数: {total_count}例, 阳性{positive_count}例, 阳性率 {positive_rate:.2f}%")
        
        # [新增] 如果开启可视化，则执行
        if self.visualize_samples:
            self._run_visualization()

    # --- reorient_image, __getitem__, __len__ 方法保持不变 ---
    def reorient_image(self, img_data, affine):
        # ... (此方法代码不变) ...
        # 创建nifti对象
        nii_img = nib.Nifti1Image(img_data, affine)
        
        # 目标方向 (RAS是医学影像的标准方向)
        target_orientation = ('R', 'A', 'S')
        # 获取当前方向
        current_orientation = nib.aff2axcodes(affine)
        # 仅当方向不同时才进行重新定向
        if current_orientation != target_orientation:
            ras_nii = nib.as_closest_canonical(nii_img)
            reoriented_data = ras_nii.get_fdata()
            return reoriented_data

        return img_data

    def __getitem__(self, index):
        # ... (此方法代码不变) ...
        patient_id = self.patient_ids[index]
        
        with h5py.File(self.h5_path, 'r') as f:
            patient_group = f[patient_id]
            
            ct_img_original = patient_group['ct'][:] # 原始形状 [1,H,W,D]
            
            # 【核心修改】执行与训练时一致的方向重定向处理
            if 'affine_ct' in patient_group:
                affine = patient_group['affine_ct'][:]
                # 去除通道维度，送入重定向函数
                ct_data_squeezed = np.squeeze(ct_img_original, axis=0)
                try:
                    reoriented_ct = self.reorient_image(ct_data_squeezed, affine)
                    # 添加通道维度，变回 [1,H,W,D]
                    ct_img = np.expand_dims(reoriented_ct, axis=0)
                except Exception as e:
                    print(f"\n警告: 样本 {patient_id} 重定向失败，将使用原始图像。错误: {e}")
                    ct_img = ct_img_original # 出错时回退到原始图像
            else:
                # 如果没有仿射矩阵，无法进行方向矫正，使用原始图像并发出警告
                print(f"\n警告: 样本 {patient_id} 缺少 'affine_ct'，无法进行方向矫正。")
                ct_img = ct_img_original

            ct_tensor = torch.tensor(ct_img, dtype=torch.float32)

            label = patient_group['label'][()]
            label_tensor = torch.tensor(label, dtype=torch.float)
            
            # 返回图像、标签和病人ID
            return ct_tensor, label_tensor, patient_id

    def __len__(self):
        # ... (此方法代码不变) ...
        return len(self.patient_ids)

    # [新增] OOD 可视化逻辑
    def _run_visualization(self):
        """执行OOD可视化保存"""
        if not os.path.exists(self.viz_save_dir):
            os.makedirs(self.viz_save_dir)
        
        print(f"--- 可视化 OOD 数据 {self.viz_save_dir} 中... ---")
        # 确保不超过数据集大小
        count = min(self.num_viz_samples, len(self.patient_ids))
        
        for i in range(count):
            # 调用 __getitem__ 获取真正进入网络的数据
            # OOD dataset returns: ct_tensor, label_tensor, patient_id
            ct_img, label, pid = self.__getitem__(i)
            
            # label 是 tensor
            lbl_val = label.item() if isinstance(label, torch.Tensor) else label
            info = f"OOD ID: {pid} | Label: {lbl_val}"
            
            # --- 修改开始：使用 pid 作为文件名 ---
            # 这样保存出来的就是 真实名字.png 和 真实名字.nii.gz
            save_path = os.path.join(self.viz_save_dir, f"{pid}.png")
            # --- 修改结束 ---

            visualize_ct_slices_func(ct_img, info, save_path)
        print(f"--- OOD 可视化完成 ---")