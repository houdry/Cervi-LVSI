import os
import numpy as np
from PIL import Image
from tqdm import tqdm

from segformer import SegFormer_Segmentation
from utils.utils_metrics import compute_mIoU, fast_hist, per_class_iu

'''
进行指标评估需要注意以下几点：
1、该文件生成的图为灰度图，因为值比较小，按照PNG形式的图看是没有显示效果的，所以看到近似全黑的图是正常的。
2、该文件计算的是验证集的miou，当前该库将测试集当作验证集使用，不单独划分测试集
'''
if __name__ == "__main__":
    #----------------------------------------------------------------------------------------------------------------------------#
    #   进行mIoU计算需要注意以下几点：
    #   1、所使用的model_path、num_classes和phi都需要和训练时一样。
    #   2、所使用的VOCdevkit数据集路径下的ImageSets文件夹内的val.txt仅包含验证集图片的文件名，不包含后缀。
    #   3、衡量mIoU指标的val.txt图片的文件名所对应的png图片和jpg图片最好经过裁剪，否则进行resize后容易造成mIoU的偏差。
    #   4、mIoU计算的结果会保存在logs文件夹下的miou_out文件夹中。
    #----------------------------------------------------------------------------------------------------------------------------#
    #------------------------------------------------#
    #   miou_mode用于指定该文件运行时计算的内容
    #   miou_mode = 0代表整个miou计算流程，包括获得预测结果、计算miou。
    #   miou_mode = 1代表仅仅获得预测结果。
    #   miou_mode = 2代表仅仅计算miou。
    #------------------------------------------------#
    miou_mode       = 0
    #------------------------------#
    #   分类个数+1
    #   2+1=3
    #------------------------------#
    num_classes     = 2
    #--------------------------------------------#
    #   主干网络选择
    #   b0, b1, b2, b3, b4, b5
    #--------------------------------------------#
    phi             = "b2"
    #--------------------------------#
    #   所需要区分的类的名称
    #--------------------------------#
    name_classes    = ["background","aeroplane"]
    #-------------------------------------------------------#
    #   指向VOC数据集所在的文件夹
    #   默认指向根目录下的VOC数据集
    #-------------------------------------------------------#
    VOCdevkit_path  = 'VOCdevkit'

    image_ids       = open(os.path.join(VOCdevkit_path, "VOC2007/ImageSets/Segmentation/train.txt"),'r').read().splitlines() 
    gt_dir          = os.path.join(VOCdevkit_path, "VOC2007/SegmentationClass/")
    miou_out_path   = "miou_outisic"
    pred_dir        = os.path.join(miou_out_path, 'detection-results')

    if miou_mode == 0 or miou_mode == 1:
        if not os.path.exists(pred_dir):
            os.makedirs(pred_dir)
            
        print("Load model.")
        segformer = SegFormer_Segmentation(num_classes=num_classes, phi=phi)
        print("Load model done.")

        print("Get predict result.")
        for image_id in tqdm(image_ids):
            image_path  = os.path.join(VOCdevkit_path, "VOC2007/JPEGImages/"+image_id+".jpg")
            image       = Image.open(image_path)
            image       = segformer.get_miou_png(image)
            image.save(os.path.join(pred_dir, image_id + ".png"))
        print("Get predict result done.")

    if miou_mode == 0 or miou_mode == 2:
        print("Get miou.")
        hist, IoUs, PA_Recall, Precision = compute_mIoU(gt_dir, pred_dir, image_ids, num_classes, name_classes)
        print("Get miou done.")
        
        # ------------------------------------------------#
        #   添加的代码：计算、排序并打印每张图片的IoU
        # ------------------------------------------------#
        print("\nCalculating IoU for each image...")
        image_ious = []
        for image_id in tqdm(image_ids):
            gt_path = os.path.join(gt_dir, image_id + ".png")
            pred_path = os.path.join(pred_dir, image_id + ".png")
            
            gt_image = np.array(Image.open(gt_path))
            pred_image = np.array(Image.open(pred_path))
            
            # 计算单张图片的 hist
            single_hist = fast_hist(gt_image.flatten(), pred_image.flatten(), num_classes)
            # 计算单张图片的 IoUs
            single_ious = per_class_iu(single_hist)
            
            # 计算这张图片的平均IoU (忽略背景类)
            mean_iou = np.nanmean(single_ious[1:])
            image_ious.append((image_id, mean_iou))

        # 按IoU降序排序
        image_ious.sort(key=lambda x: x[1], reverse=True)

        print("\n--- Top 10 Best Performing Images (by mIoU) ---")
        for i, (image_id, iou) in enumerate(image_ious[:10]):
            print(f"{i+1:2d}: Image '{image_id}.jpg' - mIoU: {iou:.4f}")
        print("-------------------------------------------------")
