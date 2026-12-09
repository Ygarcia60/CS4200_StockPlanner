"""Chronological training, train-only statistics, validation early stopping,
actual Assignment 2 classifier and matched sentiment-zero ablation.
"""
import copy
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from .features import FEATURES
from . import adapters

INPUTS=FEATURES+['sentiment']


def train_models(train,val,test,hidden=(32,16),learning_rate=.001,epochs=60,
                 emit=lambda *x:None,weight=1.,patience=10):
    yt,yv,ys=[f.forward_return.to_numpy() for f in (train,val,test)]
    labels=[(y>0).astype(int) for y in (yt,yv,ys)]
    # Baseline class is fixed BEFORE fitting; ties choose UP as in Assignment 2.
    labeled_train=train.assign(label=labels[0]);labeled_test=test.assign(label=labels[2])
    baseline=adapters.assignment2.compute_baseline(labeled_train,labeled_test)
    ym=float(yt.mean());yd=float(yt.std()) or 1.
    emit('status',f'Training-only majority baseline fixed: class {baseline["class"]}, test accuracy {baseline["test"]:.2%}')
    scalers={};networks={};best_epochs={};losses=[];all_stats=[];predictions={}
    for name,zero in [('ANN sentiment zeroed',True),('ANN + LLM sentiment',False)]:
        frames=[f[INPUTS].copy() for f in (train,val,test)]
        if zero:
            for f in frames:f['sentiment']=0.
        scaler=StandardScaler().fit(frames[0])
        stats=pd.DataFrame({'model':name,'feature':INPUTS,'training_mean':scaler.mean_,
          'training_std':np.sqrt(scaler.var_),'divisor_used':scaler.scale_})
        all_stats.append(stats);emit('normalization',pd.concat(all_stats,ignore_index=True))
        arrays=[scaler.transform(f) for f in frames]
        # Weight is applied AFTER normalization so scaling does not cancel it.
        for x in arrays:x[:,-1]*=weight
        xt,xv,xs=arrays
        model=MLPRegressor(hidden_layer_sizes=hidden,learning_rate_init=learning_rate,
          solver='adam',activation='relu',batch_size=min(128,len(train)),random_state=42,
          shuffle=False,early_stopping=False,max_iter=1,alpha=.001)
        best=None;best_loss=float('inf');stale=0;best_epoch=0
        emit('status','Training '+name)
        for epoch in range(1,epochs+1):
            model.partial_fit(xt,(yt-ym)/yd)
            tp=model.predict(xt)*yd+ym;vp=model.predict(xv)*yd+ym
            if not np.isfinite(tp).all() or not np.isfinite(vp).all():raise ValueError('Network diverged; reduce learning rate.')
            tr=float(mean_squared_error(yt,tp));vl=float(mean_squared_error(yv,vp))
            row={'model':name,'epoch':epoch,'train_mse':tr,'validation_mse':vl}
            losses.append(row);emit('loss',row)
            if vl<best_loss:
                best_loss=vl;best=copy.deepcopy(model);best_epoch=epoch;stale=0
            else:stale+=1
            if stale>=patience:
                emit('status',f'{name}: early stopping at epoch {epoch}; restoring epoch {best_epoch}')
                break
        networks[name]=best;scalers[name]=scaler;best_epochs[name]=best_epoch
        predictions[name]=[best.predict(x)*yd+ym for x in arrays]
    emit('status','Training your Assignment 2 RandomForestClassifier')
    forest=adapters.train_forest(train)
    fp=[forest.predict(f[FEATURES]) for f in (train,val,test)]
    rows=[]
    def row(name,directions,returns=None):
        tr=float(np.mean(directions[0]==labels[0]));te=float(np.mean(directions[2]==labels[2]))
        rows.append({'model':name,'train_direction_accuracy':tr,'direction_accuracy':te,
          'majority_baseline_accuracy':baseline['test'],'train_test_gap':tr-te,
          'test_rmse':float(np.sqrt(mean_squared_error(ys,returns[2]))) if returns is not None else np.nan,
          'test_mae':float(mean_absolute_error(ys,returns[2])) if returns is not None else np.nan,
          'test_r2':float(r2_score(ys,returns[2])) if returns is not None else np.nan})
    row('Training-majority baseline',[np.full(len(y),baseline['class']) for y in labels])
    row('Assignment 2 random forest',fp)
    for name,p in predictions.items():row(name,[(x>0).astype(int) for x in p],p)
    row('Training-mean return baseline',[(np.full(len(y),ym)>0).astype(int) for y in labels],[np.full(len(y),ym) for y in labels])
    comparison=pd.DataFrame(rows)
    delta=float(comparison.loc[comparison.model=='ANN + LLM sentiment','direction_accuracy'].iloc[0]-
                comparison.loc[comparison.model=='ANN sentiment zeroed','direction_accuracy'].iloc[0])
    best_accuracy=float(comparison.direction_accuracy.max());winner=comparison.loc[comparison.direction_accuracy.idxmax(),'model']
    edge=best_accuracy-baseline['test']
    verdict='No model beats the majority baseline.' if edge<=0 else ('Barely above baseline (at most two percentage points).' if edge<=.02 else 'Holdout improvement; overlapping labels do not establish significance.')
    identical=np.array_equal(predictions['ANN + LLM sentiment'][2],predictions['ANN sentiment zeroed'][2])
    interpretation=f'Best test direction accuracy: {winner}. {verdict} Sentiment minus zeroed: {delta:+.2%}.'
    if identical:interpretation+=' Predictions are identical: sentiment changed nothing.'
    elif abs(delta)<=.02:interpretation+=' Sentiment difference is small and may be noise.'
    return {'scaler':scalers['ANN + LLM sentiment'],'stats':pd.concat(all_stats,ignore_index=True),
      'target_stats':{'training_target_mean':ym,'training_target_std_divisor':yd},
      'network':networks['ANN + LLM sentiment'],'networks':networks,'scalers':scalers,
      'forest':forest,'losses':pd.DataFrame(losses),'best_epoch':best_epochs,
      'comparison':comparison,'interpretation':interpretation,'target_mean':ym,'target_scale':yd,'weight':weight,
      'ablation':{'sentiment_minus_zero_direction_accuracy':delta,'identical_test_predictions':identical,
                  'training_majority_class':baseline['class'],'test_hindsight_majority':baseline['test_majority'],
                  'patience':patience,'baseline_fixed_before_training':True}}


def predict_network(models,frame):
    x=models['scaler'].transform(frame[INPUTS]);x[:,-1]*=models['weight']
    return models['network'].predict(x)*models['target_scale']+models['target_mean']
