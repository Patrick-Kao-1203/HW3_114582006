import pandas as pd
df=pd.read_csv("formal_results.csv",dtype={"song_id":str})
import numpy as np
from scipy.stats import wasserstein_distance
from pathlib import Path
import json
out=Path('output');out.mkdir(exist_ok=True)
metrics=['note_density','pc_entropy','scale_consistency','pitch_range','groove_consistency','rep_4gram_ratio']
songs=df.song_id.drop_duplicates().tolist(); configs=[x for x in df.config.drop_duplicates() if x!='human_gt']
h=df[df.config=='human_gt'].set_index('song_id').loc[songs,metrics]
sd=h.std(ddof=1).to_numpy();rng=np.random.default_rng(2026); B=1000
idx=rng.integers(0,len(songs),(B,len(songs)))
summary=[]; components=[]; bootD={}; failboot={}
for c in configs:
 s=df[df.config==c];v=s[s.valid]; vals=[v[m].to_numpy() for m in metrics]
 d=np.array([wasserstein_distance(h[m],vals[j])/sd[j] for j,m in enumerate(metrics)])
 for m,x in zip(metrics,d): components.append({'config':c,'metric':m,'standardized_w1':x})
 bysong=[s[s.song_id==sid] for sid in songs]
 arrays=[g.loc[g.valid,metrics].to_numpy() for g in bysong]
 f=np.array([g.collapsed.mean() for g in bysong]); fboot=f[idx].mean(axis=1); failboot[c]=fboot
 ds=[]
 for ids in idx:
  a=np.concatenate([arrays[i] for i in ids]);hh=h.to_numpy()[ids]
  ds.append(np.mean([wasserstein_distance(hh[:,j],a[:,j])/sd[j] for j in range(6)]) if len(a) else np.nan)
 bootD[c]=np.array(ds)
 row={'config':c,'n_attempts':len(s),'n_valid':len(v),'n_budget_exceeded':int(s.collapsed.sum()),'n_insufficient_notes':int((~s.valid & ~s.collapsed).sum()),'D':d.mean(),'D_ci_low':np.nanpercentile(ds,2.5),'D_ci_high':np.nanpercentile(ds,97.5),'budget_rate':f.mean(),'budget_cluster_ci_low':np.percentile(fboot,2.5),'budget_cluster_ci_high':np.percentile(fboot,97.5)}
 for m in metrics: row[m+'_mean']=v[m].mean();row[m+'_std']=v[m].std(ddof=1)
 summary.append(row)
summ=pd.DataFrame(summary);comp=pd.DataFrame(components)
summ.to_csv(out/'recomputed_summary_cluster_CI.csv',index=False); comp.to_csv(out/'wasserstein_components.csv',index=False)
loo=[]
for m in metrics:
 x=comp[comp.metric!=m].groupby('config').standardized_w1.mean().sort_values()
 for rank,(c,d) in enumerate(x.items(),1):loo.append({'excluded_metric':m,'rank':rank,'config':c,'D_remaining5':d})
pd.DataFrame(loo).to_csv(out/'leave_one_metric_out.csv',index=False)
pairs=[('T1.2_p0.95','T1.0_p1.00'),('T1.5_p1.00','T1.5_p0.95'),('T0.6_p0.95_rp105','T0.6_p0.95')]
contrasts=[]
for a,b in pairs:
 delta=bootD[a]-bootD[b]
 contrasts.append({'A':a,'B':b,'outcome':'D','A_minus_B':float(summ.set_index('config').loc[a,'D']-summ.set_index('config').loc[b,'D']),'ci_low':np.nanpercentile(delta,2.5),'ci_high':np.nanpercentile(delta,97.5)})
 aa=df[(df.config==a)&df.valid].set_index(['song_id','seed']);bb=df[(df.config==b)&df.valid].set_index(['song_id','seed'])
 for m in metrics:
  z=(aa[m]-bb[m]).dropna();g=z.groupby(level=0).mean();ar=g.to_numpy();rr=np.random.default_rng(2026).integers(0,len(ar),(5000,len(ar)));bd=ar[rr].mean(axis=1)
  contrasts.append({'A':a,'B':b,'outcome':m,'A_minus_B':ar.mean(),'ci_low':np.percentile(bd,2.5),'ci_high':np.percentile(bd,97.5),'n_matched_valid_pairs':len(z),'n_songs':len(g)})
contr=pd.DataFrame(contrasts);contr.to_csv(out/'paired_contrasts.csv',index=False)
a=df[df.config=='T0.6_p0.95_rp110'].set_index(['song_id','seed']);b=df[df.config=='T0.6_p0.95_rp120'].set_index(['song_id','seed'])
validboth=a.valid&b.valid
same=(a.loc[validboth,metrics]==b.loc[validboth,metrics]).all(axis=1)
checks={'rows':len(df),'songs':df.song_id.nunique(),'duplicate_keys':int(df.duplicated(['song_id','config','seed']).sum()),'rp110_rp120_validboth':int(validboth.sum()),'rp110_rp120_identical_6metrics':int(same.sum()),'rp110_rp120_same_failure_flags':int((a.collapsed==b.collapsed).sum()),'bootstrap_replicates_D':B,'bootstrap_seed':2026,'reference_scaling':'fixed original 20-song sample SD','cluster_unit':'song; all seeds retained; references resampled using same song indices'}
(out/'audit_metadata.json').write_text(json.dumps(checks,indent=2))
print(summ[['config','D','D_ci_low','D_ci_high']].to_string(index=False));print(checks)
print(contr[contr.outcome.isin(['D','scale_consistency','pitch_range'])].to_string(index=False))
print(pd.DataFrame(loo).query('rank==1').to_string(index=False))