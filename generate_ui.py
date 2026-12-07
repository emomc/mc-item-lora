from pathlib import Path
import subprocess
import sys
import time

import gradio as gr


ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / "tools" / "kohya_ss" / ".venv" / "Scripts" / "python.exe"
SCRIPT = ROOT / "scripts" / "native_ddpm.py"
DEFAULT_CHECKPOINT = (
    ROOT
    / "output"
    / "native-ddpm-16"
    / "20261031-104427"
    / "checkpoints"
    / "step-00001000"
)


def generate(checkpoint, count, steps, seed):
    checkpoint = Path(checkpoint or DEFAULT_CHECKPOINT)
    if not checkpoint.is_absolute():
        checkpoint = ROOT / checkpoint
    if not checkpoint.exists():
        raise gr.Error(f"找不到检查点: {checkpoint}")
    out = ROOT / "output" / f"generated-ui-{time.strftime('%Y%m%d-%H%M%S')}"
    command = [
        str(PYTHON),
        "-X",
        "utf8",
        str(SCRIPT),
        "sample",
        "--checkpoint",
        str(checkpoint),
        "--output",
        str(out),
        "--count",
        str(int(count)),
        "--steps",
        str(int(steps)),
        "--seed",
        str(int(seed)),
        "--device",
        "cuda",
    ]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if result.returncode:
        raise gr.Error(result.stderr[-2000:] or result.stdout[-2000:])
    files = sorted(out.glob("item-*.png"))
    if not files:
        raise gr.Error("没有生成样本")
    return [str(path) for path in files], str(out), result.stdout[-1000:]


with gr.Blocks(title="Minecraft 16x16 AI 物品贴图") as demo:
    gr.Markdown("# Minecraft 16x16 AI 物品贴图")
    gr.Markdown("使用已训练的原生 16×16 DDPM。模型为无条件生成，不支持物品名称提示。")
    checkpoint = gr.Textbox(
        label="检查点",
        value=str(DEFAULT_CHECKPOINT),
    )
    with gr.Row():
        count = gr.Slider(1, 32, value=16, step=1, label="生成数量")
        steps = gr.Slider(20, 1000, value=100, step=10, label="采样步数")
        seed = gr.Number(value=123, precision=0, label="随机种子")
    run = gr.Button("生成 16×16 贴图", variant="primary")
    gallery = gr.Gallery(label="原尺寸样本", columns=8, height="auto")
    output_dir = gr.Textbox(label="输出目录")
    log = gr.Textbox(label="运行信息")
    run.click(generate, [checkpoint, count, steps, seed], [gallery, output_dir, log])


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=False)
