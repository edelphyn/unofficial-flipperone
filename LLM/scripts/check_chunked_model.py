import sys, time, torch
sys.path.insert(0, "scripts")
import train_sft as T
from peft import LoraConfig, get_peft_model
c = T.CFG[sys.argv[2] if len(sys.argv) > 2 else "dory"]
def build(dtype):
    model = c["loader"].from_pretrained(c["base"], dtype=dtype, device_map={"": 0}); model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=c["r"], lora_alpha=c["alpha"], lora_dropout=0.0, target_modules=c["targets"], task_type="CAUSAL_LM"))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads(); model.train()
    return model
mode = sys.argv[1]
if mode == "exact":
    model = build(torch.float32)
    for n, p in model.named_parameters():
        if "lora_B" in n: torch.nn.init.normal_(p, std=1e-3)
    ids = torch.randint(100, 30000, (1, 1200), generator=torch.Generator().manual_seed(1)).cuda()
    lab = ids.clone(); lab[:, :300] = -100
    lora = [p for p in model.parameters() if p.requires_grad]
    def run(f):
        for p in lora: p.grad = None
        l = f(); l.backward(); return l.item(), torch.cat([p.grad.flatten().float() for p in lora])
    a, ga = run(lambda: model(input_ids=ids, labels=lab).loss)
    print("ff layers chunked:", T.chunk_feed_forward(model, chunk=256))
    b, gb = run(lambda: T.chunked_lm_loss(model, {"input_ids": ids}, lab, chunk=200))
    print(f"{sys.argv[2]} fp32: loss {a:.6f} vs chunked {b:.6f} | grad rel diff {((ga - gb).norm() / ga.norm()).item():.1e}", flush=True)
else:
    model = build(torch.bfloat16); T.chunk_feed_forward(model)
    for cfg in (model.base_model.model.config,):
        cfg.n_recurrent_loops = 4
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    for L in (8192, 16384):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); t = time.time()
        ids = torch.randint(100, 30000, (1, L)).cuda()
        T.chunked_lm_loss(model, {"input_ids": ids}, ids, offload_after=8192).backward(); opt.step(); opt.zero_grad()
        torch.cuda.synchronize()
        print(f"dory bf16 loops 4 len {L}: peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, {time.time() - t:.0f} s", flush=True)
