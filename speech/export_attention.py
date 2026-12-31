import torch,json
from pathlib import Path
t=torch.load("transformer.pt",map_location="cpu",weights_only=True)
Path("web/model/attention.json").write_text(json.dumps({k:v.flatten().tolist() for k,v in t.items()},separators=(',',':')))
print(list(t))
