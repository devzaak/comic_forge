# HF transformers readers for 005a (Python-only path; the product would need a sidecar or an ONNX/GGUF port).
#   python hf.py paddleocr-vl [--vars ..] [--modes ..] [--ids ..]
#   python hf.py olmocr2      (Qwen2.5-VL-7B fine-tune, loaded 8-bit to fit 12 GB)
import os, sys
os.environ.setdefault("HF_HOME", r"C:\dev\tmp\comics\spikes\005a-ocr-readers\hf")
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
import bake


def paddle():
    mp = "PaddlePaddle/PaddleOCR-VL-1.6"
    model = AutoModelForImageTextToText.from_pretrained(mp, torch_dtype=torch.bfloat16).to("cuda").eval()
    proc = AutoProcessor.from_pretrained(mp)

    def fn(png, mode):
        img = Image.open(png).convert("RGB")
        # Model card: element-level "OCR:" task, ~1M px cap (whole pages are downscaled to it).
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "OCR:"}]}]
        inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                                       images_kwargs={"size": {"shortest_edge": proc.image_processor.min_pixels, "longest_edge": 1280 * 28 * 28}}).to("cuda")
        with torch.inference_mode():
            out = model.generate(**inp, max_new_tokens=2048, do_sample=False)
        return proc.decode(out[0][inp["input_ids"].shape[-1]:-1])
    return fn


def olmocr2():
    from transformers import BitsAndBytesConfig
    mp = "allenai/olmOCR-2-7B-1025"
    model = AutoModelForImageTextToText.from_pretrained(mp, quantization_config=BitsAndBytesConfig(load_in_8bit=True), device_map="cuda").eval()
    proc = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")

    def fn(png, mode):
        img = Image.open(png).convert("RGB")
        prompt = {"page": bake.PROMPT_PAGE, "crops": bake.PROMPT_CROP, "tiles": bake.PROMPT_TILE}[mode]
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
        inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                                       images_kwargs={"max_pixels": 2048 * 28 * 28}).to("cuda")
        with torch.inference_mode():
            out = model.generate(**inp, max_new_tokens=2048, do_sample=False)
        return proc.decode(out[0][inp["input_ids"].shape[-1]:], skip_special_tokens=True)
    return fn


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = sys.argv[1:]
    fn = {"paddleocr-vl": paddle, "olmocr2": olmocr2}[a[0]]()
    fn(bake.OUT / "imgs" / "HR_002_raw_c00.png", "crops")  # warm-up
    bake.run_reader(bake.opt(a, "name", a[0]), fn, bake.opt(a, "ids", ",".join(bake.IDS)).split(","),
                    bake.opt(a, "vars", "raw,l2,l4").split(","), bake.opt(a, "modes", "page,crops,tiles").split(","))
