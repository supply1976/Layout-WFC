"""PNG schema dispatch, dynamic boundaries, and generated-image roundtrips."""

import json

import numpy as np
from PIL import Image, PngImagePlugin
import pytest

from wfc import (
    RULES, SquishOutputAdapter, SquishWildcardRule, build_compatibility,
    encode_squish, extract_sample, load_png, load_squish, reconstruct_input,
)
from wfc.cli import main
from conftest import write_squish


def test_default_and_explicit_overlap_ignore_metadata(tmp_path):
    motif = np.eye(5, dtype=bool)
    rich = write_squish(tmp_path / 'rich.png', motif, widths=[0, 2, 3, 4, 0], heights=[0, 5, 6, 7, 0])
    bare = tmp_path / 'bare.png'
    Image.fromarray(motif).save(bare)
    libraries = [extract_sample(rich), extract_sample(rich, rule='overlap'), extract_sample(bare)]
    for lib in libraries:
        assert lib.metadata['encoding'] == 'pixels'
        assert 'wfc_geometry' not in lib.metadata
        np.testing.assert_array_equal(lib.patterns, libraries[0].patterns)
        np.testing.assert_array_equal(lib.frequencies, libraries[0].frequencies)
    for flag in ([], ['--rule', 'overlap']):
        out = tmp_path / ('explicit' if flag else 'default')
        assert main(['generate', '--sample', str(rich), '--seed', '0', '--output-size', '1', '1',
                     '--output-dir', str(out), *flag]) == 0
        with Image.open(next(out.rglob('*.png'))) as im:
            assert im.mode == '1'
            assert 'wfc_geometry' not in im.text
    np.testing.assert_array_equal(load_png(next((tmp_path/'default').rglob('*.png'))),
                                  load_png(next((tmp_path/'explicit').rglob('*.png'))))


@pytest.mark.parametrize('rule', ['overlap', 'squish-wildcard'])
def test_bilevel_transparency_is_ignored_in_both_modes(tmp_path, rule):
    motif = np.eye(3, dtype=bool)
    source = write_squish(tmp_path / 'source.png', motif, widths=[0, 2, 0], heights=[0, 3, 0])
    with Image.open(source) as image:
        info = PngImagePlugin.PngInfo()
        info.add_itxt('wfc_geometry', image.text['wfc_geometry'])
    Image.fromarray(motif).save(source, pnginfo=info, transparency=0)
    with Image.open(source) as image:
        assert image.mode == '1' and image.info['transparency'] == 0
    np.testing.assert_array_equal(load_png(source), (motif.astype(np.uint8) * 255)[..., None])
    output = tmp_path / 'out'
    assert main([
        'generate', '--sample', str(source), '--rule', rule, '--seed', '0',
        '--output-size', '1', '1', '--output-dir', str(output),
    ]) == 0
    with Image.open(next(output.rglob('image_seed0.png'))) as image:
        assert image.mode == '1'
        assert 'transparency' not in image.info
        np.testing.assert_array_equal(np.asarray(image), motif)
        assert ('wfc_geometry' in image.text) == (rule == 'squish-wildcard')


def test_invalid_geometry_json_is_ignored_by_overlap(tmp_path):
    info = PngImagePlugin.PngInfo()
    info.add_itxt('wfc_geometry', '{broken')
    path = tmp_path/'image.png'
    Image.new('1', (3, 3)).save(path, pnginfo=info)
    assert extract_sample(path).patterns.shape == (1, 3, 3, 1)
    with pytest.raises(ValueError, match='JSON'):
        extract_sample(path, rule='squish-wildcard')


@pytest.mark.parametrize('changes,error', [
    ({'schema': 'other'}, 'schema'), ({'version': 2}, 'version'),
    ({'version': True}, 'version'), ({'unit': 'um'}, 'unit'),
    ({'origin': 'bottom-left'}, 'origin'), ({'widths': [1]}, 'columns'),
    ({'widths': [0, 1, 0, 1, 0]}, 'only outer'),
    ({'heights': [0, 0, 1, 0]}, 'only outer'),
    ({'widths': [0, 1, -1, 1, 0]}, 'nonnegative'),
    ({'widths': [0, 1, float('nan'), 1, 0]}, 'finite'),
    ({'widths': [0, 1, float('inf'), 1, 0]}, 'finite'),
    ({'widths': [0, 1, True, 1, 0]}, 'numeric'),
    ({'widths': [0, 1, '2', 1, 0]}, 'numeric'),
    ({'widths': None}, 'widths'), ({'heights': None}, 'heights'),
])
def test_invalid_squish_metadata(changes, error, tmp_path):
    path = write_squish(tmp_path/'image.png')
    with Image.open(path) as im:
        pixels = np.asarray(im).copy()
        metadata = json.loads(im.text['wfc_geometry'])
    metadata.update(changes)
    info = PngImagePlugin.PngInfo()
    info.add_itxt('wfc_geometry', json.dumps(metadata))
    Image.fromarray(pixels).save(path, pnginfo=info)
    with pytest.raises(ValueError, match=error):
        extract_sample(path, rule='squish-wildcard')
    assert extract_sample(path).metadata['encoding'] == 'pixels'


@pytest.mark.parametrize('mode,value,error', [('1', 1, 'metadata'), ('L', 127, 'binary'), ('RGB', (255,255,255), 'grayscale')])
def test_squish_requires_binary_and_metadata(mode,value,error,tmp_path):
    path=tmp_path/'image.png'
    Image.new(mode,(3,3),value).save(path)
    with pytest.raises(ValueError,match=error):
        load_squish(path)


@pytest.mark.parametrize('values', [[0,255], [0,1]])
def test_squish_accepts_8bit_binary(values,tmp_path):
    path=write_squish(tmp_path/'image.png',np.eye(4,dtype=bool))
    with Image.open(path) as im:
        info=PngImagePlugin.PngInfo()
        info.add_itxt('wfc_geometry',im.text['wfc_geometry'])
        data=np.where(np.asarray(im),values[1],values[0]).astype(np.uint8)
    Image.fromarray(data).save(path,pnginfo=info)
    np.testing.assert_array_equal(load_squish(path).motif,np.eye(4,dtype=np.uint8))


def test_zero_dimensions_have_reserved_id_and_roundtrip(tmp_path):
    path=write_squish(tmp_path/'image.png',np.eye(5,dtype=bool),[0,2,3,2,0],[0,5,6,5,0])
    sample=load_squish(path)
    encoded,metadata=encode_squish(sample)
    np.testing.assert_array_equal(encoded[0,:,2],[0,1,2,1,0])
    np.testing.assert_array_equal(encoded[:,0,1],[0,1,2,1,0])
    assert 0 not in metadata['index_to_width'].values()
    lib=extract_sample(path,rule='squish-wildcard')
    restored=reconstruct_input(lib)
    np.testing.assert_array_equal(restored.motif,sample.motif)
    np.testing.assert_array_equal(restored.widths,sample.widths)
    np.testing.assert_array_equal(restored.heights,sample.heights)
    output=SquishOutputAdapter()
    decoded=output.decode(output.reconstruct(lib,lib.source_grid),lib.metadata)
    saved=output.export(decoded,0,tmp_path/'out')
    actual=load_squish(saved)
    np.testing.assert_array_equal(actual.motif,sample.motif)
    np.testing.assert_array_equal(actual.widths,sample.widths)
    np.testing.assert_array_equal(actual.heights,sample.heights)
    repeated=extract_sample(saved,rule='squish-wildcard')
    np.testing.assert_array_equal(repeated.patterns,lib.patterns)
    first=build_compatibility(lib,SquishWildcardRule())
    second=build_compatibility(repeated,SquishWildcardRule())
    assert all((a!=b).nnz==0 for a,b in zip(first.matrices,second.matrices))


def test_zero_boundary_periodic_is_rejected(tmp_path):
    path=write_squish(tmp_path/'image.png',widths=[0,1,1,1,0])
    with pytest.raises(ValueError,match='periodic.*dynamic'):
        extract_sample(path,rule='squish-wildcard',periodic_input=True)
    assert extract_sample(path,periodic_input=True).K==1


def test_sample_must_be_png(tmp_path):
    for suffix in ('npz','jpg'):
        path=tmp_path/f'image.{suffix}'
        with pytest.raises(ValueError,match='PNG'):
            extract_sample(path)
    disguised=tmp_path/'fake.png'
    Image.new('L',(3,3)).save(disguised,format='JPEG')
    with pytest.raises(ValueError,match='PNG'):
        extract_sample(disguised)


def test_registry_extension_uses_shared_solver_and_png_writer(tmp_path,monkeypatch):
    from wfc import RuleSpec, OverlapRule, PixelOutputAdapter, extract_png
    monkeypatch.setitem(RULES,'custom',RuleSpec(extract_png,OverlapRule,PixelOutputAdapter,'pixels'))
    source=tmp_path/'image.png'
    Image.new('RGB',(3,3),(1,2,3)).save(source)
    assert main(['generate','--sample',str(source),'--rule','custom','--output-dir',str(tmp_path/'out')])==0
    files=[p for p in (tmp_path/'out').rglob('*') if p.is_file()]
    assert len(files)==1 and files[0].suffix=='.png'
