# Squares in Squares 便携工作区

适用于 Windows 10/11 x64。将整个 Squares 文件夹解压到可写的短路径，例如 D:\Squares。不要在压缩包预览中运行。普通 CPU 模式不需要另装 Python、Node.js、VS Code 或访问网络。

1. 双击 01_Check.cmd。确认显示 Verified 1000 x 2 及 CPU and Node OK。
2. 双击 02_Run_CPU.cmd 持续计算。也可改用 03_Run_NVIDIA.cmd，需要 NVIDIA 驱动、可用的 CUDA 驱动接口以及 nvidia-smi。驱动未包含。温度读数达到 72°C 时暂停，超温或读数异常会结束 GPU 批次。GPU 不兼容时请用 CPU。
3. 每次只运行一个入口。每个批次结束都会重新选取各组最短的合格布局。可单独用 04_Merge.cmd 合并已生成候选。打开 Squares.code-workspace 可以查看代码。
4. 双击 05_Stop.cmd 请求停止，等当前步骤结束。恢复时双击 06_Resume.cmd 清除停止标志，再运行 CPU 或 NVIDIA 入口。
5. 最新已验证起点是 optimized-22.067486159019166.csv。上次保存的里程碑是 optimized-22.068443400467453.csv。相对上个里程碑的原始和 pandas 往返降分均达到 0.001 时，自动另存到 results。两种分数均不高于 22.060000 时保存并停止。结果文件只在本地生成，不会提交到 Kaggle。

高性能电脑可以运行 07_Run_CPU_and_GPU.cmd，同时使用 CPU 和一张 NVIDIA GPU。GPU 进程失败时自动继续 CPU 搜索。CPU 并行数根据逻辑处理器数和可用内存计算。在 PowerShell 中可用 $env:SQUARES_WORKERS="12" 设置并发数，再在同一窗口运行 .\07_Run_CPU_and_GPU.cmd。请勿同时启动多个入口。

原始算法备份及数据见 archive/algorithms.zip。工作目录内含当前求解代码、历史候选与官方指标按文件内容哈希建立的校验缓存。自检用两种 CSV 的逐组哈希复算总分，另外直接测试小组。新增组由官方指标验证。不要手动删除缓存或修改起点数据。历史备份仅供查阅，不保证全部旧实验能独立运行。

迁移不包括原电脑的后台进程、Codex 对话与自动化、网站登录状态、显卡驱动或 OneDrive 同步。新电脑计算从已保存的结果重新开始。两个电脑不会自动合并进度。
