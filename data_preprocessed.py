import os
import sys
import glob
import h5py
import nibabel as nib
import numpy as np
import torchio as tio
import pandas as pd
from pypinyin import pinyin, Style
from multiprocessing import Pool, Manager
from tqdm import tqdm
import torch
import argparse
import re

# ==============================================================================
# 辅助函数：保存NIfTI文件 (新增，用于可视化)
# ==============================================================================
def save_nifti(image, save_path, affine=None):
    """保存为NIFTI文件，用于中间结果可视化"""
    if affine is None:
        affine = np.eye(4)
        
    # 确保图像数据是干净的
    img_data = image.copy()
    
    # 如果图像是4D的（带有channel维度 [C, H, W, D]），去掉channel维度
    if img_data.ndim == 4:
        img_data = np.squeeze(img_data, axis=0)
    
    # 创建并保存nifti对象
    nifti_image = nib.Nifti1Image(img_data, affine)
    nib.save(nifti_image, save_path)

# ==============================================================================
# 辅助函数：重定向到RAS坐标系
# ==============================================================================
def reorient_to_ras(nifti_image):
    """
    使用nibabel将NIfTI图像重定向到最接近的RAS+标准方向。
    返回重定向后的图像数据和新的仿射矩阵。
    """
    # as_closest_canonical() 会返回一个方向为RAS, 轴向为 最近似的标准轴向的nifti图像
    reoriented_nifti = nib.as_closest_canonical(nifti_image)
    reoriented_data = reoriented_nifti.get_fdata(caching='unchanged', dtype=np.float32)
    reoriented_affine = reoriented_nifti.affine
    return reoriented_data, reoriented_affine

# ==============================================================================
# 核心处理函数
# ==============================================================================

def find_bounding_box(mask):
    """找到掩码的边界框"""
    nonzero_indices = np.nonzero(mask)
    if len(nonzero_indices[0]) == 0:
        return None
    
    x_min, x_max = np.min(nonzero_indices[0]), np.max(nonzero_indices[0])
    y_min, y_max = np.min(nonzero_indices[1]), np.max(nonzero_indices[1])
    z_min, z_max = np.min(nonzero_indices[2]), np.max(nonzero_indices[2])
    
    return {
        'x_range': (x_min, x_max + 1),
        'y_range': (y_min, y_max + 1),
        'z_range': (z_min, z_max + 1)
    }

def custom_crop(image, crop_ranges, padding=5, affine=None):
    """根据指定的范围剪切图像"""
    H, W, D = image.shape
    x_min, x_max = crop_ranges['x_range']
    y_min, y_max = crop_ranges['y_range']
    z_min, z_max = crop_ranges['z_range']
    
    x_min = max(0, x_min - padding)
    x_max = min(H, x_max + padding)
    y_min = max(0, y_min - padding)
    y_max = min(W, y_max + padding)
    z_min = max(0, z_min - padding)
    z_max = min(D, z_max + padding)
    
    cropped = image[x_min:x_max, y_min:y_max, z_min:z_max]
    
    if affine is not None:
        new_affine = affine.copy()
        offset = [x_min, y_min, z_min]
        for i in range(3):
            new_affine[:3, 3] += offset[i] * new_affine[:3, i]
        return cropped, new_affine
    
    return cropped, None

def pad_to_size(image, target_size, affine=None):
    """将图像填充到指定大小"""
    current_size = image.shape
    pad_before = [0, 0, 0]
    pad_after = [0, 0, 0]
    
    for i in range(3):
        if current_size[i] < target_size[i]:
            total_pad = target_size[i] - current_size[i]
            pad_before[i] = total_pad // 2
            pad_after[i] = total_pad - pad_before[i]
    
    pad_width = ((pad_before[0], pad_after[0]),
                 (pad_before[1], pad_after[1]),
                 (pad_before[2], pad_after[2]))
    
    # 【注意】这里保持您之前确认过的 constant_values=0
    padded = np.pad(image, pad_width, mode='constant', constant_values=0) 
    
    if affine is not None:
        new_affine = affine.copy()
        for i in range(3):
            new_affine[:3, 3] -= pad_before[i] * new_affine[:3, i]
        return padded, new_affine
    
    return padded, None

def normalize_data(image):
    """简单标准化图像数据"""
    return image.astype(np.float32) / 1000.0

def create_torchio_image(image_data, affine):
    """将numpy数组转换为TorchIO图像对象"""
    if len(image_data.shape) == 3:
        image_data = np.expand_dims(image_data, axis=0)
    tensor = torch.from_numpy(image_data.copy()).float()
    return tio.ScalarImage(tensor=tensor, affine=affine)

def process_torchio_result(tio_result):
    """从TorchIO结果提取数据"""
    result_data = tio_result.data.numpy()
    result_data = np.squeeze(result_data, axis=0)
    return result_data, tio_result.affine

surname_corrections = { "Ceng": "Zeng" }
def to_pinyin_name(chinese_name):
    if not isinstance(chinese_name, str): return None
    pinyin_list = pinyin(chinese_name, style=Style.NORMAL)
    pascal_pinyin = "".join([part[0].capitalize() for part in pinyin_list])
    for incorrect, correct in surname_corrections.items():
        if pascal_pinyin.startswith(incorrect):
            return correct + pascal_pinyin[len(incorrect):]
    return pascal_pinyin

def process_single_file(args):
    """处理单个病人数据的函数"""
    # 【更新】参数解包，增加了 viz_dir 和 save_viz
    patient_id, ct_path, mask_path, aki_label, time_str, output_h5_path, viz_dir, save_viz, process_lock = args
    
    try:
        # 如果需要保存可视化，先创建目录
        patient_viz_dir = None
        if save_viz and viz_dir:
            patient_viz_dir = os.path.join(viz_dir, patient_id)
            os.makedirs(patient_viz_dir, exist_ok=True)

        # 1. 加载原始NIfTI对象
        ct_nifti_orig = nib.load(ct_path)
        mask_nifti_orig = nib.load(mask_path)

        # 2. 立刻将CT和Mask都重定向到RAS坐标系
        ct_data, ct_affine = reorient_to_ras(ct_nifti_orig)
        mask_data, _ = reorient_to_ras(mask_nifti_orig)

        if ct_data.ndim == 4: ct_data = ct_data[..., 0]
        if mask_data.ndim == 4: mask_data = mask_data[..., 0]

        if ct_data.ndim != 3:
            return (patient_id, "失败", f"CT文件不是3D图像 (维度 {ct_data.ndim})")
        if mask_data.ndim != 3:
            return (patient_id, "失败", f"Mask文件不是3D图像 (维度 {mask_data.ndim})")

        # 3. 应用线性变换
        slope = getattr(ct_nifti_orig.header, 'scl_slope', 1.0)
        intercept = getattr(ct_nifti_orig.header, 'scl_inter', 0.0)
        if not np.isnan(slope) and not np.isnan(intercept) and (slope != 1.0 or intercept != 0.0):
            ct_data = ct_data * slope + intercept

        # 4. 裁剪HU值
        ct_data = np.clip(ct_data, -1000, 1000)

        # 【可视化 1】保存HU截断后的原始RAS图像
        if save_viz:
            save_nifti(ct_data, os.path.join(patient_viz_dir, f"{patient_id}_1_hu_clipped.nii.gz"), ct_affine)

        # 5. 应用Mask (Masking)
        mask_data = (mask_data > 0).astype(np.float32)
        ct_data = ct_data * mask_data
        
        # 6. 找到掩码的边界框
        mask_bbox = find_bounding_box(mask_data)
        if mask_bbox is None:
            return (patient_id, "失败", "掩码为空，跳过")

        # 7. 根据边界框裁剪CT图像
        cropped_img, cropped_affine = custom_crop(ct_data, mask_bbox, padding=5, affine=ct_affine)

        # 【可视化 2】保存Masking+Cropping后的图像
        if save_viz:
            save_nifti(cropped_img, os.path.join(patient_viz_dir, f"{patient_id}_2_cropped.nii.gz"), cropped_affine)

        # 8. 重采样到 0.7mm 分辨率
        tio_img = create_torchio_image(cropped_img, cropped_affine)
        resample_transform = tio.Resample((0.7, 0.7, 0.7))
        tio_resampled_img = resample_transform(tio_img)
        resampled_img, resampled_affine = process_torchio_result(tio_resampled_img)

        # 9. 归一化
        normalized_img = normalize_data(resampled_img)

        # 【可视化 3】保存归一化后的图像 (值在 -1 到 1 之间)
        if save_viz:
            save_nifti(normalized_img, os.path.join(patient_viz_dir, f"{patient_id}_3_normalized.nii.gz"), resampled_affine)

        # 10. 填充到统一尺寸
        padded_img, padded_affine = pad_to_size(normalized_img, (364, 253, 608), resampled_affine)
        
        # 11. 调整大小到最终尺寸
        tio_padded_img = create_torchio_image(padded_img, padded_affine)
        resize_transform = tio.Resize((128, 128, 256))
        tio_resized_img = resize_transform(tio_padded_img)
        resized_img, final_affine = process_torchio_result(tio_resized_img)

        # 【可视化 4】保存最终进入模型的图像
        if save_viz:
            save_nifti(resized_img, os.path.join(patient_viz_dir, f"{patient_id}_4_final.nii.gz"), final_affine)

        # 12. 添加通道维度并保存到HDF5
        resized_img_with_channel = np.expand_dims(resized_img, axis=0)

        with process_lock:
            with h5py.File(output_h5_path, "a") as h5f:
                if patient_id not in h5f:
                    grp = h5f.create_group(patient_id)
                    grp.create_dataset("ct", data=resized_img_with_channel.astype(np.float32), compression="gzip")
                    grp.create_dataset("label", data=int(aki_label))
                    grp.create_dataset("affine_ct", data=final_affine)
                    grp.create_dataset("time", data=time_str.encode('utf-8'))
                    grp.attrs['original_ct_path'] = ct_path
        
        return (patient_id, "成功", f"成功处理: {patient_id}")

    except Exception as e:
        import traceback
        return (patient_id, "失败", f"处理时出错: {e}\n{traceback.format_exc()}")

# ==============================================================================
# 主函数
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description='CT图像预处理工具 (Masked ROI & RAS & Viz)')
    parser.add_argument('--excel_path', type=str, default='/path/to/data_labeled.xlsx', help='带标签的Excel文件路径')
    parser.add_argument('--ct_dir', type=str, default='/path/to/data_nii/', help='原始CT图像目录')
    parser.add_argument('--mask_dir', type=str, default='/path/to/combined_masks/', help='合并后的掩码目录')
    parser.add_argument('--output_h5', type=str, default='/path/to/masked_aki_dataset_new.h5', help='输出HDF5文件路径')
    # 【新增】可视化输出目录参数
    parser.add_argument('--viz_dir', type=str, default='/path/to/viz_debug', help='保存中间处理结果的目录 (用于调试)')
    parser.add_argument('--processes', type=int, default=8, help='使用的进程数量')
    args = parser.parse_args()

    # 1. 读取并筛选Excel数据
    print(f"--- 1. 读取Excel文件: {args.excel_path} ---")
    try:
        df = pd.read_excel(args.excel_path)
        df_labeled = df[df['AKI'].isin([0, 1])].copy()
        if df_labeled.empty:
            print("错误: Excel文件中没有找到任何带有0或1标签的有效行。"); sys.exit(1)
        df_labeled['PinyinName'] = df_labeled['姓名'].apply(to_pinyin_name)
        print(f"找到 {len(df_labeled)} 个带有效标签的样本。")
    except Exception as e:
        print(f"读取Excel文件时出错: {e}"); sys.exit(1)

    # 2. 查找并匹配文件
    print(f"\n--- 2. 匹配图像、掩码和标签 ---")
    all_ct_files = {os.path.basename(p): p for p in glob.glob(os.path.join(args.ct_dir, '*.nii.gz'))}
    all_mask_files = {os.path.basename(p): p for p in glob.glob(os.path.join(args.mask_dir, '*.nii.gz'))}
    
    tasks = []
    skipped_matching = []
    for _, row in df_labeled.iterrows():
        pinyin_name, aki_label, chinese_name = row['PinyinName'], row['AKI'], row['姓名']
        
        pattern = re.compile(f"^{pinyin_name}-\d{{8}}\.nii\.gz$")
        found_ct = next(((fname, fpath) for fname, fpath in all_ct_files.items() if pattern.match(fname)), None)

        if found_ct:
            ct_fname, ct_fpath = found_ct
            expected_mask_fname = ct_fname.replace('.nii.gz', '_mask.nii.gz')
            if expected_mask_fname in all_mask_files:
                patient_id = ct_fname.replace('.nii.gz', '')
                date_match = re.search(r'-(\d{8})$', patient_id)
                time_str = "1900-01-01"
                if date_match:
                    date_part = date_match.group(1)
                    time_str = f"{date_part[:4]}-{date_part[4:6]}-{date_part[6:]}"
                tasks.append((patient_id, ct_fpath, all_mask_files[expected_mask_fname], aki_label, time_str))
            else:
                print(f"警告: 找到 '{chinese_name}' 的CT '{ct_fname}'，但未找到对应mask '{expected_mask_fname}'，跳过。")
                skipped_matching.append((chinese_name, pinyin_name, f"找到CT但未找到Mask '{expected_mask_fname}'"))
        else:
            print(f"警告: 在CT目录中未找到与 '{chinese_name}' ({pinyin_name}) 严格匹配的CT文件，跳过。")
            skipped_matching.append((chinese_name, pinyin_name, "未找到严格匹配的CT文件"))
            
    print(f"成功匹配到 {len(tasks)} 个完整的样本。")

    # 3. 筛选掉已处理过的文件
    if os.path.exists(args.output_h5):
        try:
            with h5py.File(args.output_h5, 'r') as h5f:
                processed_ids = set(h5f.keys())
            tasks_to_run = [t for t in tasks if t[0] not in processed_ids]
            print(f"检测到已存在的HDF5文件，其中包含 {len(processed_ids)} 个样本。")
            print(f"本次需要处理 {len(tasks_to_run)} 个新样本。")
        except Exception as e:
            print(f"警告：无法读取现有的HDF5文件'{args.output_h5}' ({e})。将重新处理所有文件。")
            tasks_to_run = tasks
    else:
        tasks_to_run = tasks

    if not tasks_to_run:
        print("没有新样本需要处理，程序退出。"); return

    # 4. 使用多进程处理
    print(f"\n--- 3. 开始使用 {args.processes} 个进程进行数据预处理 ---")
    if args.viz_dir:
        print(f"注意：中间结果可视化已开启。前 10 个样本的调试文件将保存在: {args.viz_dir}")
        os.makedirs(args.viz_dir, exist_ok=True)

    manager = Manager()
    process_lock = manager.Lock()
    
    # 【更新】构建参数列表，加入 viz_dir 和 save_viz 标志
    full_args = []
    for i, t in enumerate(tasks_to_run):
        # 这里的逻辑是：只对前10个文件保存可视化结果，避免磁盘爆炸
        save_this_sample = (i < 10) 
        # t 是 (patient_id, ct_path, mask_path, aki_label, time_str)
        full_args.append((t[0], t[1], t[2], t[3], t[4], args.output_h5, args.viz_dir, save_this_sample, process_lock))

    results = []
    with Pool(processes=args.processes) as pool:
        for result in tqdm(pool.imap_unordered(process_single_file, full_args), total=len(full_args), desc="处理进度"):
            results.append(result)

    # 5. 生成最终报告
    successful_runs = [res for res in results if res[1] == "成功"]
    failed_runs = [res for res in results if res[1] == "失败"]
    print("\n\n" + "="*60 + "\n======         所有任务已完成 - 总结报告         ======\n" + "="*60)
    print(f"\n--- ✅ 本次成功处理: {len(successful_runs)} 个 ---")
    if failed_runs:
        print(f"\n--- ❌ 本次处理失败: {len(failed_runs)} 个 ---")
        for p_id, _, msg in failed_runs:
            print(f"  - {p_id}\n    原因: {msg}")
    
    if skipped_matching:
        print(f"\n--- ⚠️ 因文件不匹配而跳过的样本列表 ({len(skipped_matching)} 个) ---")
        for name, p_name, reason in skipped_matching:
            print(f"  - 姓名: {name} (拼音: {p_name})\n    原因: {reason}")
    else:
        print(f"\n--- ⚠️ 因文件不匹配而跳过的样本列表 (0 个) ---")


    final_count = 0
    if os.path.exists(args.output_h5):
        with h5py.File(args.output_h5, 'r') as h5f: final_count = len(h5f.keys())
    print("\n" + "-"*60 + "\n最终统计:")
    print(f"  HDF5文件中最终总样本数: {final_count} 个")
    print(f"\n最终处理好的数据集已保存至: {args.output_h5}")

if __name__ == '__main__':
    main()