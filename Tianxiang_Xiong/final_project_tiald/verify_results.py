"""Independently check saved prediction files against aggregate benchmark results."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent

def verify(predictions_dir,metrics_dir):
    predictions_dir=Path(predictions_dir);metrics_dir=Path(metrics_dir)
    paths=[predictions_dir/"classical_test_predictions.csv",predictions_dir/"tiroberta_predictions.csv"]
    if not all(p.is_file() for p in paths):
        raise FileNotFoundError("Run run_models.py --stage all first to generate local numeric predictions.")
    classical=pd.read_csv(paths[0],dtype={"sample_id":str})
    transformer=pd.read_csv(paths[1],dtype={"sample_id":str}).query("split == 'test'")
    predictions=pd.concat([classical,transformer],ignore_index=True)
    metrics=pd.read_csv(metrics_dir/"all_test_metrics.csv")
    assert predictions.model.nunique()==20
    rows=[]
    reference_ids=None
    for model,frame in predictions.groupby("model",sort=False):
        assert len(frame)==900 and frame.sample_id.is_unique
        ids=frame.sample_id.tolist()
        if reference_ids is None:reference_ids=ids
        assert ids==reference_ids
        assert np.array_equal(frame.prediction.to_numpy(),(frame.p_abusive>=.5).astype(int).to_numpy())
        for group in ["overall","geez","latin","mixed"]:
            sub=frame if group=="overall" else frame[frame.comment_script.eq(group)]
            y,p=sub.y.to_numpy(),sub.prediction.to_numpy()
            tn=int(((y==0)&(p==0)).sum());fp=int(((y==0)&(p==1)).sum())
            fn=int(((y==1)&(p==0)).sum());tp=int(((y==1)&(p==1)).sum())
            r=metrics[metrics.model.eq(model)&metrics.group.eq(group)].iloc[0]
            assert (tn,fp,fn,tp)==tuple(int(r[x]) for x in ["tn","fp","fn","tp"])
            assert np.isclose((tn+tp)/len(sub),r.accuracy)
            positive=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0
            negative=2*tn/(2*tn+fp+fn) if 2*tn+fp+fn else 0
            assert np.isclose((positive+negative)/2,r.macro_f1)
            rows.append(dict(model=model,group=group,n=len(sub),confusion_counts_verified=True,macro_f1_verified=True))
    assert len(rows)==80
    pd.DataFrame(rows).to_csv(metrics_dir/"independent_prediction_verification.csv",index=False)
    print("Verified 20 test configurations and 80 model-by-group metric cells from saved predictions.")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--predictions-dir",default=ROOT/"outputs",type=Path)
    parser.add_argument("--metrics-dir",default=ROOT/"outputs",type=Path)
    args=parser.parse_args()
    verify(args.predictions_dir,args.metrics_dir)
