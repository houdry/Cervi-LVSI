import os
import argparse
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch

from nets.segformer import SegFormer as SegFormer_Segmentation
# 修正：补上缺失的工具函数导入
from utils.utils import cvtColor, preprocess_input, resize_image

class Evaluator:
    """
    一个用于计算和管理分割指标的类。
    """
    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.confusion_matrix = np.zeros((self.num_classes,) * 2)

    def _fast_hist(self, label_true, label_pred):
        """
        快速计算混淆矩阵。
        """
        mask = (label_true >= 0) & (label_true < self.num_classes)
        hist = np.bincount(
            self.num_classes * label_true[mask].astype(int) + label_pred[mask],
            minlength=self.num_classes**2,
        ).reshape(self.num_classes, self.num_classes)
        return hist

    def add_batch(self, gt_image, pred_image):
        """
        处理一对真值图和预测图，并更新指标。
        gt_image: numpy array, 真实标签
        pred_image: numpy array, 预测结果
        """
        assert gt_image.shape == pred_image.shape, "预测图和真值图的尺寸必须相同"
        self.confusion_matrix += self._fast_hist(gt_image.flatten(), pred_image.flatten())

    def get_metrics(self):
        """
        从累计的混淆矩阵和分数中计算最终指标。
        """
        hist = self.confusion_matrix
        
        # --- 新增指标计算 ---
        # 全局像素准确率
        acc = np.diag(hist).sum() / hist.sum()
        
        # 计算 TP, FP, FN, TN
        tp = np.diag(hist)
        fp = hist.sum(axis=0) - tp
        fn = hist.sum(axis=1) - tp
        tn = hist.sum() - (tp + fp + fn)

        # 计算每个类别的Accuracy
        per_class_acc = (tp + tn) / (tp + tn + fp + fn)
        
        # 计算每个类别的IoU
        # iou = tp / (tp + fp + fn) # 为了避免除以0，下面使用更鲁棒的写法
        with np.errstate(divide='ignore', invalid='ignore'):
            iou = tp / (tp + fp + fn)
        iou[np.isnan(iou)] = 0

        # 计算每个类别的Dice
        # dice = 2 * tp / (2 * tp + fp + fn)
        with np.errstate(divide='ignore', invalid='ignore'):
            dice = 2 * tp / (2 * tp + fp + fn)
        dice[np.isnan(dice)] = 0
        
        # 计算每个类别的Sensitivity (Recall)
        # sen = tp / (tp + fn)
        with np.errstate(divide='ignore', invalid='ignore'):
            sen = tp / (tp + fn)
        sen[np.isnan(sen)] = 0
        
        # 计算每个类别的Specificity
        # spe = tn / (tn + fp)
        with np.errstate(divide='ignore', invalid='ignore'):
            spe = tn / (tn + fp)
        spe[np.isnan(spe)] = 0

        return {
            "overall_acc"     : acc,
            "per_class_acc"   : per_class_acc,
            "per_class_iou"   : iou,
            "per_class_dice"  : dice,
            "per_class_sen"   : sen,
            "per_class_spe"   : spe,
        }

def detect_image(model, image, input_shape, cuda):
    """ 封装的单图预测函数 """
    image = cvtColor(image)
    image_data, nw, nh = resize_image(image, (input_shape[1], input_shape[0]))
    
    # 添加 batch_size 维度
    image_data = np.expand_dims(np.transpose(preprocess_input(np.array(image_data, np.float32)), (2, 0, 1)), 0)

    with torch.no_grad():
        images = torch.from_numpy(image_data)
        if cuda:
            images = images.cuda()

        pr, _ = model(images)
        pr = pr[0]
        pr = pr.permute(1, 2, 0).cpu().numpy().argmax(axis=-1)
        # 裁剪掉灰条
        pr = pr[int((input_shape[0]-nh)//2):int((input_shape[0]-nh)//2+nh), int((input_shape[1]-nw)//2):int((input_shape[1]-nw)//2+nw)]

    return pr

def main(args):
    # --------------------------------------------------------------------------#
    #   创建模型
    # --------------------------------------------------------------------------#
    device = torch.device('cuda' if args.cuda else 'cpu')
    model = SegFormer_Segmentation(num_classes=args.num_classes, phi=args.phi, pretrained=False).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    print(f"Model {args.model_path} loaded.")
    model.eval()
    
    image_ids = open(os.path.join(args.dataset_path, "ImageSets/Segmentation/val.txt"), 'r').read().splitlines()
    
    if args.name_classes is None:
        name_classes = [f"Class {i}" for i in range(args.num_classes)]
    else:
        name_classes = args.name_classes.split(',')

    if len(name_classes) != args.num_classes:
        raise ValueError(f"提供的类别名称数量({len(name_classes)})与num_classes({args.num_classes})不匹配")

    evaluator = Evaluator(args.num_classes)

    for image_id in tqdm(image_ids, desc="评估进度"):
        image_path  = os.path.join(args.dataset_path, f"JPEGImages/{image_id}.jpg")
        gt_path     = os.path.join(args.dataset_path, f"SegmentationClass/{image_id}.png")

        image = Image.open(image_path)
        gt_image = Image.open(gt_path)

        pred_image = detect_image(model, image, args.input_shape, args.cuda)
        
        gt_image = gt_image.resize((pred_image.shape[1], pred_image.shape[0]), Image.NEAREST)

        evaluator.add_batch(np.array(gt_image, np.int32), pred_image)

    metrics = evaluator.get_metrics()
    
    # --- 结果展示 ---
    
    print("\n" + "="*78)
    print(f"{' ':^30}评估结果{' ':^30}")
    print("="*78)
    
    if args.num_classes == 2:
        # 对于二分类任务，我们特别展示前景指标
        foreground_acc = metrics['per_class_acc'][1]
        foreground_iou = metrics['per_class_iou'][1]
        foreground_dice = metrics['per_class_dice'][1]
        foreground_sen = metrics['per_class_sen'][1]
        foreground_spe = metrics['per_class_spe'][1]
        
        print("核心指标 (前景类别):")
        print(f"  Foreground Acc :  {foreground_acc:.4f}")
        print(f"  Foreground IoU :  {foreground_iou:.4f}")
        print(f"  Foreground Dice:  {foreground_dice:.4f}")
        print(f"  Foreground Sen :  {foreground_sen:.4f}")
        print(f"  Foreground Spe :  {foreground_spe:.4f}")
        print("-" * 78)

    # 总是展示所有类别的详细指标
    print("各类别详细指标:")
    print(f"{'类别名称':<15} | {'Acc':<10} | {'IoU':<10} | {'Dice':<10} | {'Sen':<10} | {'Spe':<10}")
    print("-" * 78)
    
    for c in range(args.num_classes):
        acc_val = metrics['per_class_acc'][c]
        iou_val = metrics['per_class_iou'][c]
        dice_val = metrics['per_class_dice'][c]
        sen_val = metrics['per_class_sen'][c]
        spe_val = metrics['per_class_spe'][c]
        
        print(f"{name_classes[c]:<15} | {acc_val:<10.4f} | {iou_val:<10.4f} | {dice_val:<10.4f} | {sen_val:<10.4f} | {spe_val:<10.4f}")

    print("-" * 78)
    
    # 最后展示所有类别的平均值
    print("总平均指标:")
    print(f"  Overall Acc: {metrics['overall_acc']:.4f} (全局像素准确率)")
    print(f"  mAcc       : {np.nanmean(metrics['per_class_acc']):.4f} (各类别Acc平均值)")
    print(f"  mIoU       : {np.nanmean(metrics['per_class_iou']):.4f}")
    print(f"  mDice      : {np.nanmean(metrics['per_class_dice']):.4f}")
    print(f"  mSen       : {np.nanmean(metrics['per_class_sen']):.4f} (各类别平均敏感度)")
    print(f"  mSpe       : {np.nanmean(metrics['per_class_spe']):.4f} (各类别平均特异度)")
    print("=" * 78)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="语义分割模型评估脚本")
    
    parser.add_argument('--model-path', type=str, required=True,
                        help='训练好的模型权重路径 (.pth)')
    parser.add_argument('--num-classes', type=int, default=2,
                        help='类别数（包含背景）')
    parser.add_argument('--phi', type=str, default='b2',
                        help='SegFormer的主干网络版本 (b0-b5)')
    parser.add_argument('--dataset-path', type=str, default='VOCdevkitCVC/VOC2007',
                        help='数据集根目录，应遵循VOC格式')
    parser.add_argument('--input-shape', type=int, nargs=2, default=[512, 512],
                        help='模型输入的尺寸 [height, width]')
    parser.add_argument('--name-classes', type=str, default="background,polyp",
                        help='用逗号分隔的类别名称列表，例如 "background,cat,dog"')
    parser.add_argument('--no-cuda', dest='cuda', action='store_false',
                        help='不使用GPU进行预测')
    parser.set_defaults(cuda=True)
    
    args = parser.parse_args()
    
    main(args)