# EuroSAT-GeoAI-Classification

[English](#english) | [中文](#中文)

---

## English

### Project Overview
A GeoAI project for land cover classification using Sentinel-2 multispectral imagery from the EuroSAT dataset. This repository contains a **Random Forest baseline** and **Lightweight CNN model**.

### Dataset
- **Source**: EuroSATallBands (Sentinel-2)
- **Samples**: 27,000 images
- **Classes**: 10 (AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River, SeaLake)
- **Bands**: 13 (including near-infrared and shortwave infrared)
- **Image size**: 64 × 64 pixels

### Method & Results
1. **Random Forest Baseline**:Flattened 13*64*64 images into 53248-dim vectors,OA=82.69%.
2. **RF Optimization(Feature Reduction)**:Introduced Spatial Mean Pooling(downsampled 64 × 64 to 8 × 8,832-dim features).This reduced training time from 175s to 14s and slightly imporved OA to 83.28% by removing high-frequency noise.
3. **Data Augmentation for RF**:Applied horizontal and vertical flips on the pooled features. Training data was tripled, and OA reached 85.63%(Macro-F1 = 0.8498).
 -![Feature Reduvtion and Data Augmentation](results/rf/optimized/rf_confusion_matrix_optimized.png)
4. **Lightweight CNN**:Custom 3-layer CNN.OA=94.22%(no aug)->94.91%(data augmentation).
5. **Confusion Matrix Analysis**:
 - RF struggled with "Highway"(F1=0.548) due to spectral similarity.
 - CNN resolved this (F1=0.926)by extracting spectral similarity.
 - ![Confusion Matrix](results/cnn/data_aug/cnn_confusion_matrix.png)

### Ablation Study & Variance Analysis
Repeated experiments with/without random seeds,different epochs,and feature dimensions. 
- Demonstrated that random initialization causes up to a 3.5% fluctuation in OA.
- Verified that Spatial Mean Pooling drastically reduces memory usage (from 15GB+ to <8GB) while retaining classification accuracy.
- Proved that data augmentation improves generalization for both RF and CNN models.

### Environment
- Python 3.10
- numpy, rasterio, scikit-learn, matplotlib, seaborn

### How to Run
```bash
git clone https://github.com/Arcturus6603/EuroSAT-GeoAI-Classification.git
cd EuroSAT-GeoAI-Classification
pip install -r requirements.txt
# Download data and change path
#The data comes from https://opendatalab.com/OpenDataLab/EuroSAT
```

### Repository Structure
- 'src/':Source code for data loading,training and evaluation.
- 'model/':Saved model weights(.pth)
- 'results/':Confusion matrices,F1-score charts and classification report.
- 'requirements.txt':Python dependencies.


---

## 中文

### 项目简介
本项目是一个基于Sentinel-2多光谱影像(EuroSAT数据集)的GeoAI地物分类项目，包含**随机森林基线**与**轻量级CNN模型**。

### 数据集
- **来源**：EuroSATallBands (Sentinel-2)
- **样本数**：27,000 张
- **类别数**：10 类（AnnualCrop、Forest、HerbaceousVegetation、Highway、Industrial、Pasture、PermanentCrop、Residential、River、SeaLake）
- **波段数**：13 个（含近红外、短波红外）
- **影像尺寸**：64 × 64 像素

### 方法与结果
1. **随机森林基线**:将影像拉平为53248维向量，OA=82.69%。
2. **随机森林优化(特征降维)**:引入空间均值池化(将64 × 64 降采样至 8 × 8，832维特征)，训练时间从175秒降至14秒，且因过滤了高频噪声，OA提升至83.28%。
3. **随机森林数据增强**:在特征降维上引入水平与垂直翻转，样本量扩充3倍。OA达到85.63%(Macro-F1 = 0.8498)。
-![特征降维与数据增强](results/rf/optimized/rf_confusion_matrix_optimized.png)
4. **轻量级CNN模型**:自定义3层卷积卷积网络，无增强OA=94.22%,加入数据增强后OA提升至94.91%。
5. **混淆矩阵分析**:随机森林对公路(Highway)识别较差(F1=0.548)，CNN利用空间纹理特征将F1提升至0.926。
 -![混淆矩阵分析](results/cnn/data_aug/cnn_confusion_matrix.png)

### 消融实验与方差分析
通过改变随机种子、训练轮数和特征维度进行多组对照实验。
- 证实了未固定种子时模型存在最高达 3.5% 的精度波动。
- 验证了空间均值池化在极大降低硬件负载(内存减半、速度提升12倍)的同时，保留了模型精度。
- 证明了数据增强对随机森林和 CNN 模型的泛化能力均有提升。

### 环境依赖
- Python 3.10
- numpy、rasterio、scikit-learn、matplotlib、seaborn

### 如何运行
```bash
git clone https://github.com/Arcturus6603/EuroSAT-GeoAI-Classification.git
cd EuroSAT-GeoAI-Classification
pip install -r requirements.txt
# 下载数据并修改路径
# 数据来源于https://opendatalab.com/OpenDataLab/EuroSAT
```

### 目录结构
- 'src.':数据加载、训练与评估的源代码。
- 'models/':保存的模型权重文件(.pth)
- 'results/':混淆矩阵、F1分数表及分类报告。
- 'requirements.txt':环境依赖。