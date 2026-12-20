# dov-sig-eeg

多模态 **EEG + ECG 癫痫信号分析工具包**:零相位去噪、三阶段生理指标、154 维频谱-空间特征、防泄漏事件块切分,以及两个 PyTorch 发作检测模型(纯 EEG 基线 vs 跨模态门控融合网络)。

A multimodal **EEG + ECG epilepsy analysis toolkit**: zero-phase denoising, three-stage
biomarkers, 154-dim spectral-spatial features, leakage-free event-block splitting, and two
PyTorch seizure-detection models (EEG-only baseline vs cross-modal gated fusion network).

内容整理自一套完整的脑电/心电发作检测分析流程(notebook),重构为可直接 `pip install` 调用的包。

## 安装 Install

```bash
pip install dov-sig-eeg
```

运行前请按本机 CPU / CUDA 环境安装 PyTorch（>=1.12），并安装科学计算依赖：

```bash
python -m pip install "numpy>=1.21" "scipy>=1.7" "h5py>=3" "matplotlib>=3.4" "scikit-learn>=1.1"
```

也可用 `python -m pip install "dov-sig-eeg[analysis]"` 一次安装所有运行依赖。默认安装只安装工具包本身。

## 快速开始 Quick start

### 一键全流程(命令行)

```bash
# 真实数据(exam 风格 HDF5:X_eeg / X_ecg / y / patient_id)
dov-sig-eeg --data exam_data_A.h5

# 无数据也可体验:内置合成数据演示
dov-sig-eeg --synthetic --epochs 1
```

### 一键全流程(Python)

```python
import dov_sig_eeg as dse

result = dse.run_pipeline(data_path="exam_data_A.h5")
print(result["metrics"]["EEG+ECG"]["roc_auc"])
result["figures"]   # 8 张 PNG 的保存路径
```

默认输出到当前目录下的 `dov_sig_eeg_outputs/`，包含去噪前后的时域图和功率谱图各两张，以及三阶段指标、混淆矩阵、模型指标对比、ROC 曲线各一张。

### 分步调用(各模块均可独立使用)

```python
import dov_sig_eeg as dse

data = dse.load_exam_h5("exam_data_A.h5")          # 1. 读取 HDF5
eeg_c, ecg_c = dse.denoise_multimodal_signals(     # 2. 去趋势+50Hz陷波+带通零相位滤波
    data.X_eeg, data.X_ecg, dse.EEG_BAND, dse.ECG_BAND, fs=data.fs)

stats = dse.compute_three_stage_biomarkers(        # 3. 三阶段 theta/beta 功率与心率
    eeg_c, ecg_c, data.y, data.ch_names, "T3", fs=data.fs)

ecg_2ch, hrv = dse.build_ecg_features_and_2ch(ecg_c, fs=data.fs)   # 4a. ECG 双通道+HRV
spec = dse.extract_spectral_spatial_features(eeg_c, data.ch_names, fs=data.fs)  # 4b. 154 维特征

sel_idx, groups, n = dse.select_event_windows(data.y, data.patient_id)          # 5. 事件块
train_idx, test_idx = dse.grouped_train_test_split((data.y[sel_idx] == 2).astype(int), groups)

model = dse.MultimodalEpilepsyNet()                # 6. 模型(< 800k 参数)
# 训练/评估见 dse.train_model / dse.evaluate_scores,或直接用 dse.run_pipeline
```

## 流程说明 Pipeline

| 阶段 | 函数 | 说明 |
| --- | --- | --- |
| 数据 | `load_exam_h5` / `make_synthetic_dataset` | HDF5 读取;内置合成数据用于测试与演示 |
| 去噪 | `denoise_multimodal_signals` | 去趋势 → 50 Hz IIR 陷波(Q=30)→ 4 阶 Butterworth 带通,`filtfilt` 零相位 |
| 指标 | `compute_three_stage_biomarkers` | 间期/发作前/发作期:T3 theta、beta 功率与平均心率 |
| 特征 | `build_ecg_features_and_2ch`、`extract_spectral_spatial_features` | 2 通道 ECG(mV+QRS 包络)+4 维 HRV;154 维 EEG 频谱-空间特征 |
| 切分 | `select_event_windows` + `grouped_train_test_split` | 独立事件块 + 边缘缓冲,`StratifiedGroupKFold` 保证零泄漏 |
| 模型 | `EEGOnlyNet` / `MultimodalEpilepsyNet` | 双速率 Conv1d+GRU 基线;EEG↔ECG 交叉注意力 + 门控融合 |
| 训练 | `train_model` / `evaluate_scores` | 类别加权交叉熵;ROC-AUC / 平衡准确率 / 发作召回 |
| 绘图 | `plots` 模块 | 时域、PSD、混淆矩阵、三阶段指标、模型对比、ROC |

`run_pipeline(...)` 返回的字典包含 `metrics`、`scores`、`models`、`figures`、`bio_stats` 等全部中间产物。

## 数据格式 Data format

```text
X_eeg      float32 [n_windows, n_eeg_ch, n_samples]   伏特
X_ecg      float32 [n_windows, 1, n_samples]          伏特
y          int     [n_windows]  0=间期 1=发作前 2=发作期
patient_id int     [n_windows]
attr fs            采样率(Hz)
attr eeg_channels  导联名列表
```

## 开发 Development

```bash
pip install -e ".[analysis,dev]"
pytest                # 冒烟测试(合成数据,含端到端流水线)
python -m build       # 构建 sdist + wheel
twine upload dist/*   # 发布到 PyPI
```

## License

MIT
