# Self-contained DeepSeek Janus-Pro nodes for ComfyUI (Toolkit edition).
import os, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import glob
import folder_paths  # type: ignore[import-not-found]from PIL import Image
import PIL.Image
import torchvision.transforms.functional as TF
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"

def _dtype(name):
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]

def _expand2square(pil, bg):
    w, h = pil.size
    if w == h: return pil
    if w > h:
        out = PIL.Image.new(pil.mode, (w, w), bg); out.paste(pil, (0, (w - h) // 2)); return out
    out = PIL.Image.new(pil.mode, (h, h), bg); out.paste(pil, ((h - w) // 2, 0)); return out

def preprocess_image(pil, size=384, min_size=14, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), bg=(127, 127, 127)):
    pil = pil.convert("RGB")
    w, h = pil.size; m = max(w, h)
    nh = max(int(h / m * size), min_size); nw = max(int(w / m * size), min_size)
    pil = TF.resize(pil, [nh, nw], interpolation=TF.InterpolationMode.BICUBIC, antialias=True)
    pil = _expand2square(pil, bg)
    x = torch.from_numpy(np.array(pil)).permute(2, 0, 1).float() / 255.0
    x = (x - torch.tensor(mean).view(3, 1, 1)) / torch.tensor(std).view(3, 1, 1)
    return x

def tensor_to_pil(t):
    a = (t.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
    return PIL.Image.fromarray(a)

class _Attn(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.h = heads; self.d = dim // heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.h, self.d).permute(2, 0, 3, 1, 4).unbind(0)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))

class _Block(nn.Module):
    def __init__(self, dim, heads, ratio):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _Attn(dim, heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * ratio)), nn.GELU(), nn.Linear(int(dim * ratio), dim))
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class SigLIPViT(nn.Module):
    def __init__(self, image_size=384, patch=16, width=1024, layers=24, heads=16, ratio=4.0, select_layer=-1):
        super().__init__()
        depth = min(layers, layers + select_layer + 1) if select_layer <= 0 else min(layers, select_layer)
        n = (image_size // patch) ** 2
        self.patch_embed = nn.Module(); self.patch_embed.proj = nn.Conv2d(3, width, patch, patch)
        self.pos_embed = nn.Parameter(torch.zeros(1, n, width))
        self.blocks = nn.ModuleList([_Block(width, heads, ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(width, eps=1e-6)
    def forward(self, x):
        x = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
        x = x + self.pos_embed
        for b in self.blocks: x = b(x)
        return self.norm(x)

class MlpProjector(nn.Module):
    def __init__(self, input_dim, n_embed, depth=1):
        super().__init__()
        mods = [nn.Linear(input_dim, n_embed)]
        for _ in range(1, depth):
            mods += [nn.GELU(), nn.Linear(n_embed, n_embed)]
        self.layers = nn.Sequential(*mods)
    def forward(self, x): return self.layers(x)

class VisionHead(nn.Module):
    def __init__(self, n_embed, image_token_embed, image_token_size):
        super().__init__()
        self.output_mlp_projector = nn.Linear(n_embed, image_token_embed)
        self.vision_activation = nn.GELU()
        self.vision_head = nn.Linear(image_token_embed, image_token_size)
    def forward(self, x): return self.vision_head(self.vision_activation(self.output_mlp_projector(x)))

def _nonlin(x): return x * torch.sigmoid(x)
def _norm(c): return nn.GroupNorm(32, c, eps=1e-6, affine=True)

class _Res(nn.Module):
    def __init__(self, i, o=None, dropout=0.0):
        super().__init__()
        o = i if o is None else o
        self.norm1 = _norm(i); self.conv1 = nn.Conv2d(i, o, 3, 1, 1)
        self.norm2 = _norm(o); self.dropout = nn.Dropout(dropout); self.conv2 = nn.Conv2d(o, o, 3, 1, 1)
        self.nin_shortcut = nn.Conv2d(i, o, 1) if i != o else None
    def forward(self, x):
        h = self.conv1(_nonlin(self.norm1(x)))
        h = self.conv2(self.dropout(_nonlin(self.norm2(h))))
        return (x if self.nin_shortcut is None else self.nin_shortcut(x)) + h

class _AttnBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm = _norm(c)
        self.q = nn.Conv2d(c, c, 1); self.k = nn.Conv2d(c, c, 1); self.v = nn.Conv2d(c, c, 1)
        self.proj_out = nn.Conv2d(c, c, 1)
    def forward(self, x):
        h = self.norm(x); b, c, H, W = h.shape
        q = self.q(h).reshape(b, c, H * W).permute(0, 2, 1)
        k = self.k(h).reshape(b, c, H * W)
        v = self.v(h).reshape(b, c, H * W)
        w = torch.bmm(q, k) * (c ** -0.5); w = F.softmax(w, dim=2)
        h = torch.bmm(v, w.permute(0, 2, 1)).reshape(b, c, H, W)
        return x + self.proj_out(h)

class _Up(nn.Module):
    def __init__(self, c):
        super().__init__(); self.conv = nn.Conv2d(c, c, 3, 1, 1)
    def forward(self, x):
        dt = x.dtype
        x = F.interpolate(x.float(), scale_factor=2.0, mode="nearest").to(dt)
        return self.conv(x)

class _Down(nn.Module):
    def __init__(self, c):
        super().__init__(); self.conv = nn.Conv2d(c, c, 3, 2, 0)
    def forward(self, x): return self.conv(F.pad(x, (0, 1, 0, 1)))

class _Encoder(nn.Module):
    def __init__(self, ch=128, mult=(1, 1, 2, 2, 4), nb=2, z=256):
        super().__init__()
        self.conv_in = nn.Conv2d(3, ch, 3, 1, 1)
        self.conv_blocks = nn.ModuleList(); bin_ = ch
        for i, m in enumerate(mult):
            blk = nn.Module(); res = nn.ModuleList(); attn = nn.ModuleList()
            bout = ch * m
            for _ in range(nb):
                res.append(_Res(bin_, bout)); bin_ = bout
                if i == len(mult) - 1: attn.append(_AttnBlock(bin_))
            blk.res = res; blk.attn = attn
            if i != len(mult) - 1: blk.downsample = _Down(bin_)
            self.conv_blocks.append(blk)
        self.mid = nn.ModuleList([_Res(bin_, bin_), _AttnBlock(bin_), _Res(bin_, bin_)])
        self.norm_out = _norm(bin_); self.conv_out = nn.Conv2d(bin_, z, 3, 1, 1)
    def forward(self, x):
        h = self.conv_in(x)
        for i, b in enumerate(self.conv_blocks):
            for j in range(len(b.res)):
                h = b.res[j](h)
                if len(b.attn) > 0: h = b.attn[j](h)
            if i != len(self.conv_blocks) - 1: h = b.downsample(h)
        for m in self.mid: h = m(h)
        return self.conv_out(_nonlin(self.norm_out(h)))

class _Decoder(nn.Module):
    def __init__(self, ch=128, mult=(1, 1, 2, 2, 4), nb=2, z=256):
        super().__init__()
        bin_ = ch * mult[-1]
        self.conv_in = nn.Conv2d(z, bin_, 3, 1, 1)
        self.mid = nn.ModuleList([_Res(bin_, bin_), _AttnBlock(bin_), _Res(bin_, bin_)])
        self.conv_blocks = nn.ModuleList()
        for i in reversed(range(len(mult))):
            blk = nn.Module(); res = nn.ModuleList(); attn = nn.ModuleList()
            bout = ch * mult[i]
            for _ in range(nb + 1):
                res.append(_Res(bin_, bout)); bin_ = bout
                if i == len(mult) - 1: attn.append(_AttnBlock(bin_))
            blk.res = res; blk.attn = attn
            if i != 0: blk.upsample = _Up(bin_)
            self.conv_blocks.append(blk)
        self.norm_out = _norm(bin_); self.conv_out = nn.Conv2d(bin_, 3, 3, 1, 1)
    def forward(self, z):
        h = self.conv_in(z)
        for m in self.mid: h = m(h)
        for i, b in enumerate(self.conv_blocks):
            for j in range(len(b.res)):
                h = b.res[j](h)
                if len(b.attn) > 0: h = b.attn[j](h)
            if i != len(self.conv_blocks) - 1: h = b.upsample(h)
        return self.conv_out(_nonlin(self.norm_out(h)))

class _VQ(nn.Module):
    def __init__(self, n_e=16384, e_dim=8):
        super().__init__()
        self.embedding = nn.Embedding(n_e, e_dim)
        self.register_buffer("codebook_used", torch.zeros(65536))
    def get_codebook_entry(self, idx, shape):
        emb = F.normalize(self.embedding.weight, p=2, dim=-1)
        z = emb[idx]
        return z.reshape(shape[0], shape[2], shape[3], shape[1]).permute(0, 3, 1, 2).contiguous()

class VQModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = _Encoder(); self.decoder = _Decoder()
        self.quantize = _VQ()
        self.quant_conv = nn.Conv2d(256, 8, 1); self.post_quant_conv = nn.Conv2d(8, 256, 1)
    def decode_code(self, codes, shape):
        return self.decoder(self.post_quant_conv(self.quantize.get_codebook_entry(codes, shape)))

class JanusProModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        v = cfg["vision_config"]["params"]
        self.vision_model = SigLIPViT(image_size=v.get("image_size", 384), select_layer=v.get("select_layer", -1))
        a = cfg["aligner_config"]["params"]
        self.aligner = MlpProjector(a["input_dim"], a["n_embed"], a.get("depth", 1))
        g = cfg["gen_vision_config"]["params"]
        self.gen_vision_model = VQModel()
        ga = cfg["gen_aligner_config"]["params"]
        self.gen_aligner = MlpProjector(ga["input_dim"], ga["n_embed"], ga.get("depth", 1))
        gh = cfg["gen_head_config"]["params"]
        self.gen_head = VisionHead(gh["n_embed"], gh["image_token_embed"], gh["image_token_size"])
        self.gen_embed = nn.Embedding(g["image_token_size"], g["n_embed"])
        lc = {k: val for k, val in cfg["language_config"].items()
              if k not in ("model_type", "torch_dtype", "architectures", "_name_or_path")}
        llm_cfg = LlamaConfig(**lc)
        llm_cfg._attn_implementation = "sdpa"
        self.language_model = LlamaForCausalLM(llm_cfg)
    def prepare_inputs_embeds(self, input_ids, pixel_values, images_seq_mask, images_emb_mask):
        bs, n = pixel_values.shape[0:2]
        imgs = pixel_values.reshape(bs * n, *pixel_values.shape[2:])
        e = self.aligner(self.vision_model(imgs))
        e = e.reshape(bs, n * e.shape[1], e.shape[2])
        emb_mask = images_emb_mask.reshape(bs, -1)
        input_ids = input_ids.clone(); input_ids[input_ids < 0] = 0
        embeds = self.language_model.get_input_embeddings()(input_ids)
        embeds[images_seq_mask] = e[emb_mask]
        return embeds
    def prepare_gen_img_embeds(self, ids):
        return self.gen_aligner(self.gen_embed(ids))

_CACHE = {}

def _resolve_path(repo, local_path):
    if local_path and os.path.isdir(local_path):
        return local_path
    name = repo.split("/")[-1]
    candidates = []
    try:
        import folder_paths
        md = folder_paths.models_dir
        candidates += [os.path.join(md, "Janus-Pro", name),
                       os.path.join(md, name),
                       os.path.join(md, "LLM", name)]
    except Exception:
        pass
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, "..", ".."))
    candidates += [os.path.join(root, "models", "Janus-Pro", name),
                   os.path.join(root, "models", name)]
    for c in candidates:
        if os.path.isdir(c) and os.path.exists(os.path.join(c, "config.json")):
            return c
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.bin", "*.model", "*.txt"])

def _weight_files(path):
    st_idx = os.path.join(path, "model.safetensors.index.json")
    if os.path.exists(st_idx):
        with open(st_idx, "r", encoding="utf-8") as f:
            return [(os.path.join(path, fn), "st") for fn in sorted(set(json.load(f)["weight_map"].values()))]
    if os.path.exists(os.path.join(path, "model.safetensors")):
        return [(os.path.join(path, "model.safetensors"), "st")]
    bin_idx = os.path.join(path, "pytorch_model.bin.index.json")
    if os.path.exists(bin_idx):
        with open(bin_idx, "r", encoding="utf-8") as f:
            return [(os.path.join(path, fn), "bin") for fn in sorted(set(json.load(f)["weight_map"].values()))]
    if os.path.exists(os.path.join(path, "pytorch_model.bin")):
        return [(os.path.join(path, "pytorch_model.bin"), "bin")]
    sts = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    if sts:
        return [(p, "st") for p in sts]
    bins = sorted(glob.glob(os.path.join(path, "*.bin")))
    if bins:
        return [(p, "bin") for p in bins]
    raise FileNotFoundError(f"No .safetensors/.bin weights in {path}. Contents: {os.listdir(path)}")

def _remap(sd):
    out = {}
    P = "vision_model.vision_tower."
    for k, v in sd.items():
        if k.startswith(P):
            k = k[len(P):]
            k = k.replace(".mlp.fc1.", ".mlp.0.").replace(".mlp.fc2.", ".mlp.2.")
            k = "vision_model." + k
        out[k] = v
    return out


def _load_model(repo, local_path, precision):
    device = _device(); dtype = _dtype(precision)
    key = (repo, local_path, precision, device)
    if key in _CACHE:
        return _CACHE[key]

    path = _resolve_path(repo, local_path)
    with open(os.path.join(path, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True, trust_remote_code=True)
    print("[JanusPro] tokenizer:", type(tokenizer).__name__, "fast:", tokenizer.is_fast)

    model = JanusProModel(cfg)
    from safetensors.torch import load_file

    model_keys = set(model.state_dict().keys())
    loaded, unexpected = set(), set()

    for fp, kind in _weight_files(path):
        if kind == "st":
            sd = load_file(fp)
        else:
            sd = torch.load(fp, map_location="cpu", weights_only=True)
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
        sd = _remap(sd)
        res = model.load_state_dict(sd, strict=False)
        loaded |= (set(sd.keys()) & model_keys)
        unexpected |= set(res.unexpected_keys)
        del sd

    missing = model_keys - loaded
    print(f"[JanusPro] tensors loaded {len(loaded)}/{len(model_keys)} | "
          f"missing {len(missing)} | unexpected {len(unexpected)}")
    if missing:
        vis = [k for k in sorted(missing) if k.startswith("vision_model.")]
        print(f"[JanusPro] !! RANDOM vision tensors: {len(vis)}", vis[:10])
        print("[JanusPro] other missing (sample):", sorted(missing)[:10])

    model = model.to(dtype=dtype, device=device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    bundle = {"model": model, "tokenizer": tokenizer, "cfg": cfg,
              "device": device, "dtype": dtype}
    _CACHE.clear(); _CACHE[key] = bundle
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[JanusPro] loaded {repo} from {path}")
    return bundle

def _byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + \
         list(range(ord("¡"), ord("¬") + 1)) + \
         list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}

_BYTES = _byte_decoder()

def _decode(tok, ids):
    text = tok.decode(ids, skip_special_tokens=True)
    if "Ġ" in text or "Ċ" in text:          # decoder didn't run -> do it manually
        toks = tok.convert_ids_to_tokens(ids, skip_special_tokens=True)
        raw = "".join(t for t in toks if t)
        text = bytearray(_BYTES.get(c, 0) for c in raw).decode("utf-8", errors="replace")
    return text


SYS = ("You are a helpful language and vision assistant. "
       "You are able to understand the visual content that the user provides, "
       "and assist the user with a variety of tasks using natural language.")

def _sft(user, system=""):
    head = (system + "\n\n") if system else ""
    return (head + "<|User|>: " + user + "\n\n<|Assistant|>:").strip()

def _ids(tokenizer):
    return {
        "img": tokenizer.convert_tokens_to_ids("<image_placeholder>"),
        "boi": tokenizer.convert_tokens_to_ids("<begin_of_image>"),
        "eoi": tokenizer.convert_tokens_to_ids("<end_of_image>"),
        "pad": tokenizer.convert_tokens_to_ids("<｜▁pad▁｜>"),
    }

def _sample(logits, temperature, top_p, recent=(), penalty=1.1):
    for t in set(recent):
        logits[0, t] /= penalty
    if temperature <= 0:
        return logits.argmax(-1)
    logits = logits / temperature
    if 0 < top_p < 1.0:
        sl, si = torch.sort(logits, descending=True)
        probs = torch.softmax(sl, -1); cum = torch.cumsum(probs, -1)
        sl = sl.masked_fill(cum - probs > top_p, float("-inf"))
        logits = torch.empty_like(logits).scatter_(-1, si, sl)
    return torch.multinomial(torch.softmax(logits, -1), 1).squeeze(-1)

class JanusProLoaderRevived:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model_name": (["deepseek-ai/Janus-Pro-1B", "deepseek-ai/Janus-Pro-7B"],),
            "precision": (["bfloat16", "float16", "float32"],),
        }, "optional": {"local_path": ("STRING", {"default": "", "multiline": False})}}
    RETURN_TYPES = ("JANUS_PRO",)
    RETURN_NAMES = ("janus",)
    FUNCTION = "load"
    CATEGORY = "Toolkit"
    def load(self, model_name, precision, local_path=""):
        return (_load_model(model_name, local_path.strip(), precision),)

class JanusProUnderstandRevived:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "janus": ("JANUS_PRO",),
            "image": ("IMAGE",),
            "question": ("STRING", {"default": "Describe this image in detail.", "multiline": True}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
            "temperature": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 2.0, "step": 0.05}),
            "top_p": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.0, "step": 0.01}),
            "max_new_tokens": ("INT", {"default": 512, "min": 1, "max": 4096}),
        }, "optional": {"system_prompt": ("STRING", {"default": SYS, "multiline": True})}}
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "run"
    CATEGORY = "Toolkit"
    @torch.inference_mode()
    def run(self, janus, image, question, seed, temperature, top_p, max_new_tokens, system_prompt=SYS):
        m, tok = janus["model"], janus["tokenizer"]
        dev, dt = janus["device"], janus["dtype"]
        t = _ids(tok)
        torch.manual_seed(seed)
        outs = []
        for i in range(image.shape[0]):
            pil = tensor_to_pil(image[i])
            prompt = _sft("<image_placeholder>\n" + question, system_prompt)
            ids = tok.encode(prompt)
            exp = []
            for x in ids:
                if x == t["img"]:
                    exp += [t["boi"]] + [t["img"]] * 576 + [t["eoi"]]
                else:
                    exp.append(x)
            input_ids = torch.tensor([exp], dtype=torch.long, device=dev)
            seq_mask = input_ids == t["img"]
            px = preprocess_image(pil).to(device=dev, dtype=dt).reshape(1, 1, 3, 384, 384)
            emb_mask = torch.ones(1, 1, 576, dtype=torch.bool, device=dev)
            embeds = m.prepare_inputs_embeds(input_ids, px, seq_mask, emb_mask)
            past = None; cur = embeds; gen = []
            eos = tok.eos_token_id
            for _ in range(max_new_tokens):
                out = m.language_model.model(inputs_embeds=cur, use_cache=True, past_key_values=past)
                past = out.past_key_values
                logits = m.language_model.lm_head(out.last_hidden_state[:, -1, :])
                nxt = _sample(logits, temperature, top_p, recent=gen[-64:])
                if int(nxt) == eos: 
                    break
                gen.append(int(nxt))
                cur = m.language_model.get_input_embeddings()(nxt.view(1, 1))

            outs.append(_decode(tok, gen))
        return ("\n\n".join(outs),)

class JanusProGenerateRevived:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "janus": ("JANUS_PRO",),
            "prompt": ("STRING", {"default": "a cute cat", "multiline": True}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
            "batch_size": ("INT", {"default": 4, "min": 1, "max": 16}),
            "cfg_weight": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 10.0, "step": 0.1}),
            "temperature": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 2.0, "step": 0.05}),
        }}
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "Toolkit"
    @torch.inference_mode()
    def run(self, janus, prompt, seed, batch_size, cfg_weight, temperature):
        m, tok = janus["model"], janus["tokenizer"]
        dev, dt = janus["device"], janus["dtype"]
        t = _ids(tok)
        pad = t["pad"] if t["pad"] is not None else (tok.pad_token_id or tok.eos_token_id)
        torch.manual_seed(seed)
        text = _sft(prompt, "") + "<begin_of_image>"
        ids = torch.tensor(tok.encode(text), dtype=torch.long, device=dev)
        P = batch_size
        tokens = ids.repeat(P * 2, 1)
        tokens[1::2, 1:-1] = pad
        embeds = m.language_model.get_input_embeddings()(tokens)
        gen = torch.zeros(P, 576, dtype=torch.long, device=dev)
        past = None
        for i in range(576):
            out = m.language_model.model(inputs_embeds=embeds, use_cache=True, past_key_values=past)
            past = out.past_key_values
            logits = m.gen_head(out.last_hidden_state[:, -1, :])
            lc, lu = logits[0::2], logits[1::2]
            logits = lu + cfg_weight * (lc - lu)
            nxt = torch.multinomial(torch.softmax(logits / temperature, -1), 1)
            gen[:, i] = nxt.squeeze(-1)
            nxt2 = nxt.repeat(1, 2).view(-1)
            embeds = m.prepare_gen_img_embeds(nxt2).unsqueeze(1)
        dec = m.gen_vision_model.decode_code(gen, [P, 8, 24, 24])
        dec = dec.float().cpu().numpy().transpose(0, 2, 3, 1)
        dec = np.clip((dec + 1) / 2, 0, 1)
        return (torch.from_numpy(dec).float(),)