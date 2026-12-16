"""Portable inference replay of the frozen six-path model. No fitting or raw-audio extraction."""
from pathlib import Path
import os,sys,json,csv
from argparse import ArgumentParser
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import scipy
from scipy.special import softmax
from predict_hole import Committee,SCHEMA

def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',required=True,type=Path,
                        help='Path to the local archived model-reproduction folder (not included).')
    parser.add_argument('--output-dir',type=Path,
                        default=Path(__file__).resolve().parents[1]/'results/full_replay')
    args=parser.parse_args()
    root=args.bundle.resolve()

    with np.load(root/'data/features672.npz',allow_pickle=False)as z:
        ix=z['indices'];mel=z['manual384'];features={k:z[k]for k in SCHEMA}
    with np.load(root/'models/additional_head.npz',allow_pickle=False)as z:p={k:z[k]for k in z.files}
    assert len(ix)==672 and np.array_equal(p['classes'],[0,1,2])
    old=Committee(package=root/'models/five/committee_parameters.npz').predict(features)['probabilities']
    raw=np.c_[mel,features['canonical_manual'][:,272:]]
    c=(features['canonical_dymn']-p['cnn_mean'])/p['cnn_scale']
    c=c@p['pca_components'].T-p['pca_mean']@p['pca_components'].T
    c=(c-p['pc_mean'])/p['pc_scale']*p['cnn_multiplier']
    design=np.c_[(raw-p['manual_mean'])/p['manual_scale'],c]
    assert design.shape==(672,752)
    fresh=softmax(design@p['coef'].T+p['intercept'],axis=1)
    with np.load(root/'reference/original_added_head672.npz',allow_pickle=False)as z:
        assert np.array_equal(z['indices'],ix)
        added_error=float(np.max(abs(fresh-z['probabilities'])))
    alpha=float(p['alpha']);current=(1-alpha)*old+alpha*fresh
    meta=json.loads((root/'data/split_and_runs.json').read_text())
    lookup={int(i):j for j,i in enumerate(ix)};rows={r['index']:r for r in meta['rows']}
    test=meta['TEST'];testset=set(test);assert len(test)==len(testset)==224
    assert not(testset&set(meta['FIT'])or testset&set(meta['CAL']))
    sequential={};run_counts={};retention=float(p['retention'])
    for run in sorted({rows[i]['run']for i in test}):
        ids=sorted(i for i in test if rows[i]['run']==run);state=None;run_counts[run]=len(ids)
        for i in ids:
            log=np.log(np.maximum(current[lookup[i]],1e-12))
            state=log if state is None else retention*state+(1-retention)*log
            sequential[i]=softmax(state)
    refs=list(csv.DictReader((root/'reference/original159.csv').open()));assert len(refs)==159
    current_cm=np.zeros((3,3),int);sequential_cm=np.zeros((3,3),int)
    err_current=0.;err_sequential=0.;rowout=[]
    for r in refs:
        i=int(r['index']);y=int(r['reference']);assert i in testset
        a=current[lookup[i]];b=sequential[i];pa=int(a.argmax());pb=int(b.argmax())
        expected_a=np.array([float(r[f'current_p{k}'])for k in range(3)])
        expected_b=np.array([float(r[f'sequential_p{k}'])for k in range(3)])
        err_current=max(err_current,float(np.max(abs(a-expected_a))))
        err_sequential=max(err_sequential,float(np.max(abs(b-expected_b))))
        assert pa==int(r['current_prediction']) and pb==int(r['sequential_prediction'])
        current_cm[y,pa]+=1;sequential_cm[y,pb]+=1
        rowout.append({'index':i,'tool':rows[i]['tool'],'hole':rows[i]['hole'],'reference':y,
            'current_prediction':pa,'sequential_prediction':pb,**{f'current_p{k}':float(a[k])for k in range(3)},
            **{f'sequential_p{k}':float(b[k])for k in range(3)}})
    assert added_error<1e-11 and err_current<1e-11 and err_sequential<1e-11
    assert current_cm.trace()==150 and sequential_cm.trace()==154
    assert sequential_cm.tolist()==[[18,1,0],[0,101,0],[0,4,35]]
    result={'status':'PASS','new_fit_calls':0,'raw_audio_reads':0,'feature_parents':672,'TEST_inputs':224,
      'scored_reference_holes':159,'current_correct':int(current_cm.trace()),'sequential_correct':int(sequential_cm.trace()),
      'current_accuracy':float(current_cm.trace()/159),'sequential_accuracy':float(sequential_cm.trace()/159),
      'current_CM':current_cm.tolist(),'sequential_CM':sequential_cm.tolist(),
      'max_probability_error_original_added672':added_error,'max_probability_error_original_current159':err_current,
      'max_probability_error_original_sequential159':err_sequential,'all_original159_classes_match':True,
      'estimated_run_input_counts':run_counts,'retention':retention,'new_head_alpha':alpha,
      'numpy_version':np.__version__,'scipy_version':scipy.__version__,
      'scope':'Reproduces archived same-run development results only; not new-tool validation, not raw-WAV deployment.'}
    out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    (out/'replay_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    with(out/'replayed159.csv').open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rowout[0]));w.writeheader();w.writerows(rowout)
    np.savez_compressed(out/'predictions672_and_TEST224.npz',indices=ix,current=current,
                        TEST_indices=np.array(test),sequential_TEST=np.array([sequential[i]for i in test]))
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
