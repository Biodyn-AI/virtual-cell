"""Preserve native CPU Kumo operations while storing completed ensemble contexts on disk."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


@contextmanager
def spilled_cpu_contexts(directory):
    import torch
    from sdm.cache import Cache
    from sdm.models.kumo.tabular.model import KumoTabular

    class Stored:
        def __init__(self,path,cache):
            self.path=path
            self.metadata={key:cache[key] for key in ('classes','related_tables_schema')}
            torch.save(cache.freeze(),path)
        def __getitem__(self,key):return self.metadata[key]

    @contextmanager
    def load(_model,items,device):
        if device.type!='cpu':raise ValueError('CPU-only reference cache')
        def batches():
            for item in items:
                if not isinstance(item,Stored):raise ValueError('Unexpected original ensemble cache')
                # Files are fresh outputs of this very process, in a private directory.
                cache=torch.load(item.path,map_location='cpu',weights_only=False,mmap=True)
                yield cache
                del cache
        yield batches()

    directory.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=directory) as folder:
        original=Cache.__setitem__;manifest=[]
        def store(owner,key,value):
            if isinstance(key,int) and 'recipe_execution' in owner and isinstance(value,Cache):
                spill=Path(folder)/(str(key)+'.pt');value=Stored(spill,value);manifest.append(spill.stat().st_size)
            return original(owner,key,value)
        with patch.object(KumoTabular,'_prefetch',load),patch.object(Cache,'__setitem__',store):
            yield manifest
        if len(manifest)!=8 or min(manifest)<=0:raise ValueError('Every registered native ensemble must have one physical cache')
