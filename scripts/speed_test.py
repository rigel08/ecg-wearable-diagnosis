"""Time one training step per architecture on this machine (used to decide what is feasible)."""
import sys, time, torch
sys.path.insert(0, ".")
from src import models
dev = "mps"
for n in sys.argv[1:] or models.MODELS:
    m = models.build(n).to(dev); opt = torch.optim.AdamW(m.parameters())
    x = torch.randn(128, 12, 250, device=dev); y = torch.rand(128, 5, device=dev).round()
    for i in range(8):
        if i == 3: torch.mps.synchronize(); t = time.time()
        l = torch.nn.functional.binary_cross_entropy_with_logits(m(x), y); opt.zero_grad(); l.backward(); opt.step()
    torch.mps.synchronize(); dt = (time.time() - t) / 5
    print(n, models.n_params(m), f"{dt*1000:.0f} ms/batch -> {dt*17100/128:.0f} s/epoch", flush=True)
