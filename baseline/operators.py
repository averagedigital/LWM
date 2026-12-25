"""CPU operator baseline and a named bank of reusable programs."""
import torch

from loops.workspace import Workspace, acquire, select


def check(values):
    if (values.ndim != 2 or values.shape[1] != 4 or not len(values)
            or values.dtype != torch.float32 or values.device.type != "cpu"
            or not torch.isfinite(values).all()):
        raise ValueError("expected finite CPU float32 rows of width four")


class Memory:
    def __init__(self, model):
        self.model = model.cpu().eval().requires_grad_(False)
        self.programs = {}

    @torch.inference_mode()
    def remember(self, key, x, y, *, threshold=.9, request=None):
        """Create a named program, optionally asking once for additional demonstrations."""
        if not isinstance(key,str) or not key or key in self.programs:
            raise ValueError("expected a new nonempty program name")
        if not 0 < threshold <= 1:
            raise ValueError("invalid confidence threshold")
        check(x)
        check(y)
        initial = self.model.induce(x[None],y[None])
        examples = len(x)
        if request is None:
            w,logits,count = initial
            requested = False
        else:
            def observe(rows):
                nonlocal examples
                a,b = request()
                check(a)
                check(b)
                examples += len(a)
                return a[None],b[None]
            w,logits,count,need = acquire(self.model,x[None],y[None],initial,observe,threshold)
            requested = bool(need[0])
        if not torch.isfinite(w).all() or not torch.isfinite(logits).all():
            raise ValueError("nonfinite program")
        depth = int(select(logits,threshold)[0])
        self.programs[key] = (w[0].clone(),depth)
        return dict(rounds=depth,slots=int(count[0]),examples=examples,requested=requested,
                    confidence=float(logits[0,depth-1].sigmoid()))

    @torch.inference_mode()
    def recall(self,key,queries):
        check(queries)
        w,depth = self.programs[key]
        return self.model.answer(w[None],queries[None],torch.tensor([depth]))[0]

    @torch.inference_mode()
    def identify(self,x,y):
        """Match observations against a closed set of previously stored programs."""
        check(x)
        check(y)
        if not self.programs or x.shape != y.shape:
            raise ValueError("expected a nonempty bank and matching examples")
        weights,depths = zip(*self.programs.values())
        pred = self.model.answer(torch.stack(weights),x.expand(len(weights),-1,-1),torch.tensor(depths))
        error = (pred-y).square().mean((1,2))
        return list(self.programs)[int(error.argmin())]

    def save(self,path):
        torch.save(dict(kind=self.model.kind,single=len(self.model.selector)==8,weights=self.model.state_dict(),programs=self.programs),path)


def from_checkpoint(path, *, kind="dynamic"):
    model = Workspace(kind)
    model.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return Memory(model)


def load(path):
    saved = torch.load(path,weights_only=True,map_location="cpu")
    model = Workspace(saved["kind"],single=saved["single"])
    model.load_state_dict(saved["weights"])
    memory = Memory(model)
    for name,(w,depth) in saved["programs"].items():
        if w.shape != (16,4) or depth not in (1,2,3) or not torch.isfinite(w).all():
            raise ValueError("invalid stored program")
        memory.programs[name] = (w,depth)
    return memory
