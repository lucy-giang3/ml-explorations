import os
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_ID = os.environ.get("QWEN_MODEL_ID", "Qwen/Qwen3-4B")
ADAPTER_DIR = Path(os.environ.get("QWEN_ADAPTER_DIR", "models/final_adapter")).expanduser()
MAX_NEW_TOKENS = int(os.environ.get("QWEN_MAX_NEW_TOKENS", "256"))
SYSTEM_PROMPT = (
    "You are a careful English-to-Korean translator. "
    "Translate the user's English text faithfully into natural Korean. "
    "Preserve names, numbers, formatting, and meaning. "
    "Return only the Korean translation."
)

app = FastAPI(title="English–Korean Local Translator", docs_url=None, redoc_url=None)
state_lock = threading.Lock()
inference_lock = threading.Lock()
runtime = {"state": "starting", "message": "Starting the local model service…", "model": None, "tokenizer": None}


class TranslationRequest(BaseModel):
    text: str = Field(min_length=1, max_length=8000)


def set_state(state, message, **values):
    with state_lock:
        runtime.update(state=state, message=message, **values)


def load_model():
    if not (ADAPTER_DIR / "adapter_config.json").is_file():
        set_state("missing_adapter", f"Place the downloaded Kaggle adapter in: {ADAPTER_DIR}")
        return

    set_state("loading", f"Loading {MODEL_ID} and the LoRA adapter…")
    try:
        import torch
        from packaging.version import Version

        torch_version = Version(torch.__version__.split("+")[0])
        if torch_version < Version("2.6"):
            raise RuntimeError(
                f"PyTorch {torch.__version__} is too old for the installed Transformers. "
                "Install PyTorch 2.6 or newer in the app's .venv, then restart the app."
            )

        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer_path = ADAPTER_DIR if (ADAPTER_DIR / "tokenizer_config.json").is_file() else MODEL_ID
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model_kwargs = {}
        if torch.cuda.is_available():
            model_kwargs["dtype"] = torch.float16
            try:
                import importlib.util
                if importlib.util.find_spec("bitsandbytes") is not None:
                    from transformers import BitsAndBytesConfig
                    model_kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch.float16,
                        bnb_4bit_use_double_quant=True,
                    )
                    model_kwargs["device_map"] = {"": 0}
            except Exception:
                # Fall back to half precision if optional 4-bit support is unavailable.
                pass
            if "device_map" not in model_kwargs:
                gpu_memory_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                if gpu_memory_gib >= 12:
                    model_kwargs["device_map"] = {"": 0}
                else:
                    # Avoid automatic CPU/disk offload, which can leave meta parameters
                    # that break generation. CPU inference is slower but keeps tensors real.
                    model_kwargs["dtype"] = torch.float32
                    model_kwargs["device_map"] = {"": "cpu"}
        else:
            model_kwargs["dtype"] = torch.float32
            model_kwargs["device_map"] = {"": "cpu"}

        base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **model_kwargs)
        model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
        model.eval()
        meta_parameters = [name for name, parameter in model.named_parameters() if parameter.device.type == "meta"]
        if meta_parameters:
            preview = ", ".join(meta_parameters[:3])
            raise RuntimeError(f"Model contains uninitialized meta weights ({preview}); refusing to serve translations.")
        with state_lock:
            runtime.update(
                state="ready",
                message="Translation model is ready",
                model=model,
                tokenizer=tokenizer,
                model_id=MODEL_ID,
            )
    except Exception as exc:
        set_state("error", f"Model loading failed: {exc}")


@app.on_event("startup")
def start_model_loading():
    threading.Thread(target=load_model, name="model-loader", daemon=True).start()


@app.get("/api/status")
def status():
    with state_lock:
        return {
            "state": runtime["state"],
            "ready": runtime["state"] == "ready",
            "message": runtime["message"],
            "model_id": runtime.get("model_id", MODEL_ID),
            "adapter_dir": str(ADAPTER_DIR),
        }


@app.post("/api/translate")
def translate(request: TranslationRequest):
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Enter English text to translate.")
    with state_lock:
        model = runtime.get("model")
        tokenizer = runtime.get("tokenizer")
        current_state = runtime["state"]
        current_message = runtime["message"]
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail=current_message or f"Model state: {current_state}")

    try:
        import torch
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Translate this English text into Korean:\n\n" + text},
        ]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        input_device = model.get_input_embeddings().weight.device
        if input_device.type == "meta":
            raise RuntimeError("The input embedding is on the meta device; check model placement and memory.")
        inputs = tokenizer(prompt, return_tensors="pt").to(input_device)
        with inference_lock, torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = output_ids[0, inputs["input_ids"].shape[1]:]
        return {"translation": tokenizer.decode(new_tokens, skip_special_tokens=True).strip()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Translation failed: {exc}") from exc


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="info")
