import inspect, random
from contextlib import contextmanager
import numpy as np
import torch
import torch.nn.functional as F
import anticipation.ops as ops
import anticipation.sample as ant_sample

class GenerationCollapseError(RuntimeError):
    pass

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

if not hasattr(ant_sample, "_real_orig_add_token"):
    ant_sample._real_orig_add_token = ant_sample.add_token
_orig_add_token = ant_sample._real_orig_add_token
_RETURNS_CONCAT = "tokens + new_token" in inspect.getsource(_orig_add_token)

@contextmanager
def custom_decoding(temperature=1.0, top_p=1.0, rep_penalty=1.0, rep_window=32, max_notes=400):
    state = {"steps": 0}
    def patched_add_token(model, z, tokens, _top_p, current_time, debug=False):
        state["steps"] += 1
        if state["steps"] > max_notes:
            raise GenerationCollapseError(f"Exceeded {max_notes} notes")

        history = tokens[max(len(tokens) - 1017, 0):].copy()
        offset = ops.min_time(history, seconds=False) if history else 0
        history[::3] = [tok - offset for tok in history[::3]]

        new_token = []
        with torch.inference_mode():
            for i in range(3):
                inp = torch.tensor(z + history + new_token, device=model.device).unsqueeze(0)
                logits = model(inp, use_cache=False).logits[0, -1].float()
                logits = ant_sample.safe_logits(logits, inp.shape[1] - 1)
                if i == 0:
                    logits = ant_sample.future_logits(logits, current_time - offset)
                elif i == 2:
                    logits = ant_sample.instr_logits(logits, tokens)
                    if rep_penalty != 1.0 and len(history) >= 3:
                        for tok in set(history[2::3][-rep_window:]):
                            if 0 <= tok < logits.shape[0] and torch.isfinite(logits[tok]):
                                logits[tok] = logits[tok] / rep_penalty if logits[tok] > 0 else logits[tok] * rep_penalty

                if temperature <= 1e-6:
                    token = torch.argmax(logits, keepdim=True)
                else:
                    logits = ant_sample.nucleus(logits / temperature, top_p)
                    token = torch.multinomial(F.softmax(logits, dim=-1), 1)
                new_token.append(int(token))

        new_token[0] += offset
        return (tokens + new_token) if _RETURNS_CONCAT else new_token

    ant_sample.add_token = patched_add_token
    try:
        yield state
    finally:
        ant_sample.add_token = _orig_add_token
