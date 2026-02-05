# 🚀 raykit

`raykit` 是一个为分布式训练平台设计的 **Ray-based 训练工具包**，专为算法工程师简化模型训练流程而打造。它封装了常用的训练任务组件，如 MinIO/S3 数据读取、COCO 数据预处理、YOLO 模型加载、Ray 分布式训练调度、FastAPI 回调上报等。

---

## ✨ 特性
- ✅ 封装 MinIO/S3 数据加载与预处理
- ✅ 支持 COCO 格式数据自动构建映射
- ✅ 兼容 YOLO 系列模型训练（基于 Ultralytics）
- ✅ 集成 Ray 的 `TorchTrainer` 分布式能力
- ✅ 内建 FastAPI 回调支持任务进度上报
- ✅ 支持配置项参数化注入（命令行 / JSON / YAML）

## 目前正在开发中