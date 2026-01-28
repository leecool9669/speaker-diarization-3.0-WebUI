"""speaker-diarization-3.0-WebUI

一个用于说话人分离（Speaker Diarization）流程展示与可视化的轻量 WebUI。

重要说明：
- 本项目默认不下载/不加载任何大模型权重。
- 你可以把本地已存在的 pyannote pipeline 或其他 diarization 模型接入到 `run_diarization()`。
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class Segment:
    start: float
    end: float
    speaker: str


def _seed_from_audio_path(path: Optional[str]) -> int:
    if not path:
        return 2026
    return abs(hash(os.path.basename(path))) % (2**31 - 1)


def _generate_placeholder_segments(
    duration_s: float,
    n_speakers: int,
    min_seg: float,
    max_seg: float,
    seed: int,
) -> List[Segment]:
    rng = random.Random(seed)
    speakers = [f"SPEAKER_{i:02d}" for i in range(n_speakers)]

    t = 0.0
    segs: List[Segment] = []
    cur_spk = rng.choice(speakers)

    while t < duration_s:
        seg_len = rng.uniform(min_seg, max_seg)
        s = t
        e = min(duration_s, t + seg_len)
        segs.append(Segment(start=round(s, 2), end=round(e, 2), speaker=cur_spk))
        t = e
        # 有一定概率切换说话人
        if rng.random() < 0.55:
            cur_spk = rng.choice(speakers)

    # 轻微合并：去掉过短片段
    cleaned: List[Segment] = []
    for seg in segs:
        if (seg.end - seg.start) < 0.15:
            continue
        cleaned.append(seg)
    return cleaned


def _timeline_figure(segments: List[Segment], duration_s: float) -> plt.Figure:
    speakers = sorted({s.speaker for s in segments})
    spk_to_y = {spk: i for i, spk in enumerate(speakers)}

    fig, ax = plt.subplots(figsize=(10, max(2.2, 0.5 + 0.35 * len(speakers))))

    cmap = plt.get_cmap("tab20")
    for idx, seg in enumerate(segments):
        y = spk_to_y[seg.speaker]
        ax.barh(
            y=y,
            width=max(0.001, seg.end - seg.start),
            left=seg.start,
            height=0.35,
            color=cmap(idx % 20),
            edgecolor="black",
            linewidth=0.3,
        )
        ax.text(
            x=(seg.start + seg.end) / 2,
            y=y,
            s=seg.speaker,
            va="center",
            ha="center",
            fontsize=8,
            color="black",
            clip_on=True,
        )

    ax.set_yticks(list(spk_to_y.values()), list(spk_to_y.keys()))
    ax.set_xlabel("时间 / s")
    ax.set_title("说话人时间线（占位可视化）")
    ax.set_xlim(0, max(1.0, duration_s))
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    return fig


def _segments_to_table(segments: List[Segment]) -> List[List[Any]]:
    rows: List[List[Any]] = []
    for i, s in enumerate(segments, start=1):
        rows.append([i, s.speaker, float(s.start), float(s.end), float(round(s.end - s.start, 3))])
    return rows


def _segments_to_rttm_like(segments: List[Segment], uri: str = "audio") -> str:
    # 简化 RTTM 表达，仅用于演示
    lines: List[str] = []
    for s in segments:
        dur = max(0.0, s.end - s.start)
        lines.append(f"SPEAKER {uri} 1 {s.start:.3f} {dur:.3f} <NA> <NA> {s.speaker} <NA> <NA>")
    return "\n".join(lines) + "\n"


def run_diarization(
    audio_file: Optional[str],
    assumed_duration_s: float,
    n_speakers: int,
    min_seg: float,
    max_seg: float,
) -> Tuple[plt.Figure, List[List[Any]], str, str]:
    """占位版 diarization。

    真实接入时：
    - 在此函数中加载 pipeline（或注入外部对象），对 audio_file 推理。
    - 将输出转换为 Segment 列表。
    """

    duration_s = float(max(1.0, assumed_duration_s))
    n_speakers = int(max(1, min(12, n_speakers)))
    min_seg = float(max(0.2, min(min_seg, 10.0)))
    max_seg = float(max(min_seg, min(max_seg, 30.0)))

    seed = _seed_from_audio_path(audio_file)
    segments = _generate_placeholder_segments(
        duration_s=duration_s,
        n_speakers=n_speakers,
        min_seg=min_seg,
        max_seg=max_seg,
        seed=seed,
    )

    fig = _timeline_figure(segments, duration_s)
    table = _segments_to_table(segments)
    rttm = _segments_to_rttm_like(segments)

    meta = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "audio_file": os.path.basename(audio_file) if audio_file else None,
        "duration_s": duration_s,
        "n_speakers": n_speakers,
        "note": "此结果为占位演示，并非真实模型推理输出。",
    }
    return fig, table, rttm, json.dumps(meta, ensure_ascii=False, indent=2)


with gr.Blocks(title="speaker-diarization-3.0-WebUI") as demo:
    gr.Markdown(
        """
# speaker-diarization-3.0 WebUI（演示版）

本界面用于展示“说话人分离”任务的典型交互流程与结果可视化。
当前版本默认不进行模型下载与推理，仅生成可复现的占位结果，便于前端联调与演示。
        """.strip()
    )

    with gr.Row():
        with gr.Column(scale=4):
            audio = gr.Audio(label="上传音频（WAV/MP3 等）", type="filepath")
        with gr.Column(scale=6):
            assumed_duration_s = gr.Slider(
                minimum=5,
                maximum=600,
                value=90,
                step=1,
                label="假设音频时长（秒，未读取真实时长时使用）",
            )
            n_speakers = gr.Slider(minimum=1, maximum=8, value=3, step=1, label="说话人数（假设）")
            min_seg = gr.Slider(minimum=0.2, maximum=5.0, value=1.0, step=0.1, label="最短片段（秒）")
            max_seg = gr.Slider(minimum=0.5, maximum=20.0, value=4.0, step=0.1, label="最长片段（秒）")

    run_btn = gr.Button("运行（生成占位结果）", variant="primary")

    with gr.Tabs():
        with gr.Tab("时间线可视化"):
            fig_out = gr.Plot(label="Diarization 时间线")
        with gr.Tab("片段明细"):
            table_out = gr.Dataframe(
                headers=["#", "speaker", "start(s)", "end(s)", "dur(s)"],
                datatype=["number", "str", "number", "number", "number"],
                interactive=False,
                label="片段列表",
            )
        with gr.Tab("导出（RTTM-like）"):
            # gradio 6.x 不支持 language="text"，用 markdown 来呈现纯文本更稳妥
            rttm_out = gr.Code(label="RTTM-like（演示格式）", language="markdown")
        with gr.Tab("元信息"):
            meta_out = gr.Code(label="生成信息", language="json")

    run_btn.click(
        fn=run_diarization,
        inputs=[audio, assumed_duration_s, n_speakers, min_seg, max_seg],
        outputs=[fig_out, table_out, rttm_out, meta_out],
    )

    gr.Markdown(
        """
## 说明

- 若要接入真实模型，请在 `run_diarization()` 中实现“加载 pipeline → 推理 → 解析成 Segment”的逻辑。
- 由于本仓库侧重 WebUI 与可视化呈现，默认不做任何大文件下载。
        """.strip()
    )


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, theme=gr.themes.Soft())
