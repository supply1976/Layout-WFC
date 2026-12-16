import numpy as np
from PIL import Image
import pytest
from scipy import sparse

from wfc import (
    build_compatibility, CompatibilityTable, ContradictionError, InitialContradictionError,
    PatternLibrary, PixelOutputAdapter, WFCSolverEnhanced, generate, load_squish,
)
from wfc.cli import main
from wfc.solvers import DEFAULT_SOLVER, SOLVERS
from conftest import write_squish


def test_png_cli_saves_only_png(tmp_path,capsys):
    source=tmp_path/'sample.png'
    Image.fromarray(np.array([[0,255],[255,0]],dtype=np.uint8)).save(source)
    assert main(['generate','--sample',str(source),'--patch-size','2','--periodic-input',
                 '--output-size','3','4','--seed','0','--output-dir',str(tmp_path/'output')])==0
    files=[p for p in (tmp_path/'output').rglob('*') if p.is_file()]
    assert len(files)==1 and files[0].name=='image_seed0.png'
    with Image.open(files[0]) as im:
        assert im.size==(5,4) and im.mode=='1' and not im.text
    text=capsys.readouterr().out
    assert 'Solver: wfc_enhanced' in text and 'Rule: overlap' in text


def test_squish_cli_saves_full_motif_and_can_generate_again(tmp_path):
    source=write_squish(tmp_path/'sample.png',np.ones((4,5)),[0,10,10,10,0],[0,15,15,0])
    for source,out in [(source,tmp_path/'first')]:
        assert main(['generate','--sample',str(source),'--rule','squish-wildcard','--seed','0',
                     '--output-dir',str(out)])==0
    image=next((tmp_path/'first').rglob('*.png'))
    geometry=load_squish(image)
    assert geometry.motif.shape==(4,4)
    assert geometry.widths.tolist()==[0,10,10,0]
    assert geometry.heights.tolist()==[0,15,15,0]
    assert main(['generate','--sample',str(image),'--rule','squish-wildcard','--seed','1',
                 '--output-dir',str(tmp_path/'second')])==0
    assert all(p.suffix=='.png' for p in (tmp_path/'first').rglob('*') if p.is_file())


def test_default_solver_is_shared(tmp_path,independent_library,monkeypatch):
    calls=[]
    class Tracked(WFCSolverEnhanced):
        def solve(self,H,W,seed=None,start_token=None):
            calls.append((H,W,seed,start_token))
            return super().solve(H,W,seed=seed,start_token=start_token)
    monkeypatch.setitem(SOLVERS,DEFAULT_SOLVER,Tracked)
    result=generate(independent_library,build_compatibility(independent_library),tmp_path/'run',seed=0)
    assert result.complete and calls==[(2,2,0,None)]


def test_partial_results_and_seed_reporting(tmp_path,independent_library,monkeypatch):
    calls=[]
    messages=[]
    class Partial(SOLVERS['wfc']):
        def solve(self,H,W,seed=None,start_token=None):
            calls.append(seed)
            if seed!=10:
                assert (tmp_path/'run/images/image_seed10.png').exists()
                raise ContradictionError('forced dead end')
            return np.zeros((H,W),dtype=int)
    monkeypatch.setitem(SOLVERS,'wfc',Partial)
    result=generate(independent_library,build_compatibility(independent_library),tmp_path/'run',
                    solver_name='wfc',num_outputs=2,max_attempts=3,seed=10,report=messages.append)
    assert not result.complete and result.successes==1 and result.attempts==3
    assert calls==[10,11,12]
    assert len(list((tmp_path/'run').rglob('*.png')))==1
    assert any('seed=12' in m and 'Contradiction' in m for m in messages)


def test_unexpected_error_is_not_retried(tmp_path,independent_library,monkeypatch):
    calls=[]
    class Broken(SOLVERS['wfc']):
        def solve(self,*args,**kwargs):
            calls.append(1)
            raise RuntimeError('implementation error')
    monkeypatch.setitem(SOLVERS,'wfc',Broken)
    with pytest.raises(RuntimeError,match='implementation error'):
        generate(independent_library,build_compatibility(independent_library),tmp_path/'run',solver_name='wfc',max_attempts=4)
    assert calls==[1]


def test_cli_process_stops_on_initial_contradiction(tmp_path,cli_process):
    source=tmp_path/'sample.png'
    Image.fromarray(np.array([[0,255],[255,0]],dtype=np.uint8)).save(source)
    result=cli_process('generate','--sample',source,'--patch-size','2','--output-size','1','2',
                       '--max-attempts','2','--output-dir',tmp_path/'out')
    assert result.returncode==1,result.stderr
    assert '0/1 PNGs after 1 attempts' in result.stdout
    assert 'changing the seed cannot help' in result.stdout
    assert not [p for p in (tmp_path/'out').rglob('*') if p.is_file()]


@pytest.mark.parametrize('flags',[['--patches','old.npz'],['--compatibility','old.npz'],['--grid-only'],
                                  ['--decoder','pixels'],['--rule','range']])
def test_removed_cli_options_are_rejected(flags,tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(['generate','--sample','sample.png','--output-dir',str(tmp_path),*flags])
    assert exc.value.code==2


def test_old_render_command_is_rejected():
    with pytest.raises(SystemExit):
        main(['render'])


def test_numpy_seed_budget_does_not_wrap(tmp_path,independent_library):
    with pytest.raises(ValueError,match='attempt budget'):
        generate(independent_library,build_compatibility(independent_library),tmp_path/'run',
                 seed=np.int64(2**63-1),max_attempts=2)
    assert not (tmp_path/'run').exists()


def test_random_seed_collisions_are_resampled(tmp_path,independent_library,monkeypatch):
    values=iter([7,7,8])
    class RepeatingRNG:
        def integers(self,*args): return next(values)
    class SimpleSolver(WFCSolverEnhanced):
        def solve(self,H,W,seed=None,start_token=None): return np.zeros((H,W),dtype=int)
    monkeypatch.setattr(np.random,'default_rng',lambda *args: RepeatingRNG())
    monkeypatch.setitem(SOLVERS,DEFAULT_SOLVER,SimpleSolver)
    result=generate(independent_library,build_compatibility(independent_library),tmp_path/'run',num_outputs=2,max_attempts=2)
    assert result.complete
    assert sorted(p.name for p in (tmp_path/'run').rglob('*.png'))==['image_seed7.png','image_seed8.png']


def noncommuting_table():
    library=PatternLibrary(np.arange(3).reshape(3,1,1,1))
    up=sparse.csr_matrix(np.eye(3,dtype=bool)[[0,2,1]])
    right=sparse.csr_matrix(np.eye(3,dtype=bool)[[1,0,2]])
    return library,CompatibilityTable((up,right,up.T,right.T),library.fingerprint)


@pytest.mark.parametrize('solver_name',['wfc','wfc_enhanced','wfc_enhanced2'])
@pytest.mark.parametrize('cause',['initial_domains','fixed_start'])
def test_initial_contradictions_stop_after_one_attempt(solver_name,cause,tmp_path):
    library,table=noncommuting_table()
    start=0 if cause=='fixed_start' else None
    if cause=='initial_domains':
        table=CompatibilityTable((sparse.csr_matrix((library.K,library.K),dtype=bool),)*4,library.fingerprint)
    messages=[]
    result=generate(library,table,tmp_path/'run',output=PixelOutputAdapter(),solver_name=solver_name,
                    seed=0,start_token=start,max_attempts=20,report=messages.append)
    assert not result.complete and result.attempts==1 and result.successes==0
    assert any('Stopped:' in m for m in messages)


@pytest.mark.parametrize('solver_name',['wfc','wfc_enhanced','wfc_enhanced2'])
def test_contradictions_after_random_choices_still_retry(solver_name,tmp_path):
    library,table=noncommuting_table()
    messages=[]
    result=generate(library,table,tmp_path/'run',output=PixelOutputAdapter(),solver_name=solver_name,
                    seed=0,max_attempts=3,report=messages.append)
    assert not result.complete and result.attempts==3
    assert not any('Stopped:' in m for m in messages)


@pytest.mark.parametrize('scenario,attempts,successful_seed',[
    ('success',1,0),('initial_contradiction',1,None),('random_contradiction',2,1),
])
def test_benchmark_uses_uniform_weights_and_correct_retry_policy(scenario,attempts,successful_seed,tmp_path,monkeypatch):
    import runpy
    from types import SimpleNamespace
    from conftest import ROOT
    path=write_squish(tmp_path/'sample.png',np.zeros((3,4)))
    calls=[]
    class BenchmarkSolver(WFCSolverEnhanced):
        def solve(self,H,W,seed=None,start_token=None):
            np.testing.assert_array_equal(self.frequencies,[1.])
            calls.append(seed)
            if scenario=='initial_contradiction': raise InitialContradictionError('fixed contradiction')
            if scenario=='random_contradiction' and seed==0: raise ContradictionError('random dead end')
            return super().solve(H,W,seed=seed,start_token=start_token)
    monkeypatch.setitem(SOLVERS,'wfc_enhanced',BenchmarkSolver)
    worker=runpy.run_path(str(ROOT/'scripts/benchmark_wfc.py'))['worker']
    result=worker(SimpleNamespace(sample=path,patch_size=3,worker='wfc_enhanced',sizes=[2],max_attempts=20,rule='squish-wildcard'))
    assert result['weights']=='uniform' and calls==list(range(attempts))
    assert result['attempts']==attempts and result['successful_seed']==successful_seed
