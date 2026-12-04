# P13 开发交接

2026 年 12 月 3 日 · Junchi Chen / Wei Zhang · GitHub 分支 `feasibility-checkpoint`

我们的研究问题是：当 Nano 的音频缓冲会覆盖、USB 传输有成本、事件要按时上报时，Mac 应该立即报告、等下一批特征，还是取回一小段原始音频重新判断？

## 现在跑通了什么

- **Nano + Zephyr** 用已录好的 16 kHz 单声道音频做实时节奏回放。设备保留 2 秒 PCM，用 CMSIS-NN 跑宽度 0.125 的 int8 小 CNN。每 320 ms 通过 USB 发送一组 5 帧特征，每帧 128 维。
- **Mac** 用冻结的 DCASE 2023 BiGRU 识别事件起止。REPORT 立即提交，LOOKAHEAD 等下一批，REFINE 从 Nano 取回 256 ms PCM，用大 CNN 重算一帧特征，再跑 BiGRU。
- **板子证据**来自 2.224 秒的短回放。验证了特征流、PCM 请求和三种 controller 动作。25 帧的全部 3,200 个 int8 值与 Mac 一致。持续回放和现场麦克风还待验证。[Nano 实测](nano_encoder_benchmark.md)
- **916 条录音实验**在 Mac 上读 WAV 回放，使用相同的 int8 模型和实测的 USB 出帧节奏。截止时间实验使用建模的传输成本，下面的准确率对照单独忽略 deadline 和请求耗时。[实验报告](controller_usb_replay.md)

## 当前最重要的结果

| Mac 开发集策略 | 起止边界 F1 |
| --- | ---: |
| 直接报告 | 35.68% |
| 固定等一批 | 36.85% |
| 按不确定性取 PCM | 35.88% |
| 用标注事后选请求位置，相同 887 次请求 | 38.73% |

在相同 256 ms PCM 和单帧替换下，事后选位置比当前规则高 **2.85 个百分点**。它能看标注并从全录音挑位置，只用来估计改进空间。在计入 deadline 的回放里，原 adaptive 策略在 1.0 s 和 1.2 s 都落后于直接报告。1.2 s 下，给边界误差留 200 ms 余量的纯 LOOKAHEAD 策略有小幅提升。

## 怎么复现

1. 按 [README](../README.md#setup) 建好 `.conda`。按 [模型说明](dcase2019_model_comparison.md#evidence-and-reproduction) 准备固定版本的 2023 上游库和 checkpoint，以及 2019 验证集的标注来源。小 CNN 的 TFLite 文件和固件头文件已经在 Git 里。
2. 如本地还没有验证集 WAV，安装 FFmpeg，再运行 `python scripts/fetch_validation.py`。脚本从 YouTube 重建音频，能下载到的条数会变化。实验 JSON 留有本次用到的文件名。
3. 从项目根目录先试 25 条。去掉 `--limit 25` 跑本地可用的完整验证集。

```bash
.conda/bin/python -u receiver/replay_controller_eval.py \
  --limit 25 --position-oracle 6 --output output/controller/refine_position_oracle.json
```

4. 做硬件验证时，先照 [USB 部署步骤](../receiver/README.md#features-and-pcm-over-usb) 跑通默认短回放，再用 [较长 fixture](../receiver/README.md#multi-recording-replay-with-measured-timing) 测持续出帧。生成的 fixture 和固件在本地 `output/`。

## 接手后的第一个任务

在 Mac 回放里实现一个**当前批次内的 REFINE 选点规则**。沿用原来的请求时机、每条一次的预算和 256 ms PCM，只用已经收到的 5 帧分数，比较阈值附近的变化和当前“第一个不确定位置”的做法。在线报告按时间顺序提交，已提交的边界不能回改。先在同一批录音上看边界 F1 和请求字节，再把有提升的规则放回 deadline 回放评估。

- `receiver/replay_controller_eval.py` 跑 Mac 策略对照，`receiver/score_usb_traces.py` 计分。
- `receiver/controller.py` 是当前规则，`receiver/usb_detect.py` 是实际 USB 接收和检测。
- `scripts/prepare_pcm_probe.py` 生成板子回放用的 PCM 与参考特征。
