  训练脚本核心设计

  数据流：JSONL 记录 → DeepSeek V4 模板格式化 → 分词 →  边界 loss masking → SFTTrainer

  关键参数：
  - 有效 batch size = 4 × 8 = 32（gradient_accumulation）
  - 2 epochs，lr=2e-5，cosine 调度
  - bf16，gradient checkpointing
  - seq_length=2048，质量过滤 score≥5
  - ~107k 样本参与训练（占 110k 的 97%）

  如何运行

  # 正式训练（单 GPU）
  CUDA_VISIBLE_DEVICES=0 python main.py

  # 多 GPU 训练（推荐用 DDP）
  CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 main.py

  # 快速测试
  python main.py --max-steps 10 --max-samples 500

  训练完成后，模型保存在 qwen2.5-0.5b-dsv4-sft-final/，可直接用 AutoModelForCausalLM.from_pretrained() 加载，配合 encoding_dsv4.py 进行推理。


