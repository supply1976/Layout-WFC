"""Both modes share PNG persistence, streaming output, and failure handling."""

import weakref
import numpy as np
import pytest
from PIL import Image

from wfc import (
    OutputError, PixelOutputAdapter, SquishOutputAdapter,
    build_compatibility, generate, load_squish, render_grids,
)
from conftest import squish_library


@pytest.mark.parametrize('kind',['pixels','squish'])
def test_shared_render_and_export(kind,tmp_path,independent_library):
    library=independent_library if kind=='pixels' else squish_library()
    output=PixelOutputAdapter() if kind=='pixels' else SquishOutputAdapter()
    render_grids(library,np.zeros((2,1,1),dtype=int),[5,7],tmp_path,output=output)
    assert sorted(p.name for p in tmp_path.rglob('*') if p.is_file())==['image_seed5.png','image_seed7.png']
    with Image.open(tmp_path/'images/image_seed5.png') as im:
        assert ('wfc_geometry' in im.text)==(kind=='squish')
    if kind=='squish':
        sample=load_squish(tmp_path/'images/image_seed5.png')
        assert sample.motif.shape==(3,3) and sample.widths[[0,-1]].tolist()==[0,0]


@pytest.mark.parametrize('stage',['reconstruct','decode','export','render'])
def test_output_failure_preserves_previous_png_and_is_not_retried(stage,tmp_path,independent_library):
    calls=[]
    class Failing(PixelOutputAdapter): pass
    original=getattr(PixelOutputAdapter,stage)
    def fail_second(self,*args,**kwargs):
        calls.append(1)
        if len(calls)==2: raise OSError('output failure')
        return original(self,*args,**kwargs)
    setattr(Failing,stage,fail_second)
    with pytest.raises(OutputError,match=stage) as exc:
        generate(independent_library,build_compatibility(independent_library),tmp_path/'run',
                 output=Failing(),seed=0,num_outputs=3,max_attempts=5)
    assert exc.value.index==1 and len(calls)==2
    assert (tmp_path/'run/images/image_seed0.png').exists()
    assert not (tmp_path/'run/images/image_seed2.png').exists()


@pytest.mark.parametrize('kind',['pixels','squish'])
def test_output_arrays_released_before_next_reconstruction(kind,tmp_path,independent_library):
    library=independent_library if kind=='pixels' else squish_library()
    parent=PixelOutputAdapter if kind=='pixels' else SquishOutputAdapter
    references=[]
    exported=[]
    class Tracking(parent):
        def reconstruct(self,library,grid):
            assert all(ref() is None for ref in references)
            assert len(exported)==len(references)//2
            value=super().reconstruct(library,grid)
            references.append(weakref.ref(value))
            return value
        def decode(self,reconstructed,metadata):
            value=super().decode(reconstructed,metadata)
            references.append(weakref.ref(value))
            return value
        def export(self,decoded,seed,directory):
            super().export(decoded,seed,directory)
            exported.append(seed)
    render_grids(library,np.zeros((3,1,1),dtype=int),[0,1,2],tmp_path,output=Tracking())
    assert exported==[0,1,2] and all(ref() is None for ref in references)


def test_duplicate_seeds_rejected_before_output(tmp_path,independent_library):
    with pytest.raises(ValueError,match='unique'):
        render_grids(independent_library,np.zeros((2,1,1),dtype=int),[1,1],tmp_path/'out',output=PixelOutputAdapter())
    assert not (tmp_path/'out').exists()


def test_figures_closed_on_later_export_failure(tmp_path,independent_library):
    import matplotlib.pyplot as plt
    before=plt.get_fignums()
    class Failing(PixelOutputAdapter):
        def export(self,decoded,seed,directory):
            if seed==1: raise OSError('disk full')
            return super().export(decoded,seed,directory)
    with pytest.raises(OutputError):
        render_grids(independent_library,np.zeros((2,1,1),dtype=int),[0,1],tmp_path,
                     output=Failing(),show_plots=True)
    assert plt.get_fignums()==before
