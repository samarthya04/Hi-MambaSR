import torch
from torch.utils.data import DataLoader, Dataset

class DummyDataset(Dataset):
    def __len__(self):
        return 100
    def __getitem__(self, idx):
        return idx

class ResumableDataLoader(DataLoader):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._sampler_state = {"batches_yielded": 0}

    def __iter__(self):
        original_iter = self.batch_sampler.__iter__
        
        def wrapped_iter():
            print("WRAPPED ITER CALLED!")
            iterator = original_iter()
            for _ in range(self._sampler_state["batches_yielded"]):
                try:
                    next(iterator)
                except StopIteration:
                    break
            yield from iterator
            
        self.batch_sampler.__iter__ = wrapped_iter
        
        try:
            iterator = super().__iter__()
            for batch in iterator:
                self._sampler_state["batches_yielded"] += 1
                yield batch
        finally:
            self.batch_sampler.__iter__ = original_iter
            self._sampler_state["batches_yielded"] = 0

    def state_dict(self):
        return {"batches_yielded": self._sampler_state["batches_yielded"]}

    def load_state_dict(self, state_dict):
        if state_dict is not None and "batches_yielded" in state_dict:
            self._sampler_state["batches_yielded"] = state_dict["batches_yielded"]

ds = DummyDataset()
dl1 = DataLoader(ds, batch_size=10, shuffle=False)
dl2 = ResumableDataLoader(ds, batch_size=10, shuffle=False)
dl2.load_state_dict({"batches_yielded": 5})

print("Vanilla DataLoader:")
print(next(iter(dl1)))

print("ResumableDataLoader:")
print(next(iter(dl2)))
