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
        
        original_sampler = self.batch_sampler
        
        class WrappedBatchSampler:
            def __init__(self, sampler, state):
                self.sampler = sampler
                self.state = state
                
            def __iter__(self):
                iterator = iter(self.sampler)
                for _ in range(self.state["batches_yielded"]):
                    try:
                        next(iterator)
                    except StopIteration:
                        break
                yield from iterator
                
            def __len__(self):
                return len(self.sampler)
                
        # Bypass DataLoader's __setattr__ check
        object.__setattr__(self, 'batch_sampler', WrappedBatchSampler(original_sampler, self._sampler_state))

    def __iter__(self):
        self._sampler_state["batches_yielded"] = self._sampler_state.get("resume_yielded", 0)
        iterator = super().__iter__()
        for batch in iterator:
            self._sampler_state["batches_yielded"] += 1
            yield batch
        self._sampler_state["resume_yielded"] = 0

    def state_dict(self):
        return {"batches_yielded": self._sampler_state.get("batches_yielded", 0)}

    def load_state_dict(self, state_dict):
        if state_dict is not None and "batches_yielded" in state_dict:
            self._sampler_state["resume_yielded"] = state_dict["batches_yielded"]

ds = DummyDataset()
dl2 = ResumableDataLoader(ds, batch_size=10, shuffle=False)
dl2.load_state_dict({"batches_yielded": 5})

print("ResumableDataLoader:")
print(next(iter(dl2)))
