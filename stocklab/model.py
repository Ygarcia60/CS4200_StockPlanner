import copy
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from .features import FEATURES
from . import adapters


def train_models(train,val,test,hidden=(32,16),learning_rate=.001,epochs=60,emit=lambda *x:None):
    # Neither validation nor test contributes to normalization parameters.
    scaler=StandardScaler().fit(train[FEATURES])
    stats=pd.DataFrame({'feature':FEATURES,'training_mean':scaler.mean_,
                        'training_std':np.sqrt(scaler.var_),'divisor_used':scaler.scale_})
    emit('normalization',stats)
    xt,xv,xs=[scaler.transform(f[FEATURES]) for f in (train,val,test)]
    yt,yv,ys=[f.forward_return.to_numpy() for f in (train,val,test)]
    # Standardize the target too, using training statistics exclusively.
    ym=float(yt.mean()); yd=float(yt.std()) or 1.0
    target_stats={'training_target_mean':ym,'training_target_std_divisor':yd}
    nn=MLPRegressor(hidden_layer_sizes=hidden,learning_rate_init=learning_rate,
        solver='adam',activation='relu',batch_size=min(128,len(train)),random_state=42,
        shuffle=False,early_stopping=False,max_iter=1,alpha=.001)
    losses=[]; best=None; best_loss=float('inf'); best_epoch=0
    for epoch in range(1,epochs+1):
        # partial_fit retains optimizer state and performs exactly one epoch.
        nn.partial_fit(xt,(yt-ym)/yd)
        tp=nn.predict(xt)*yd+ym; vp=nn.predict(xv)*yd+ym
        if not np.isfinite(tp).all() or not np.isfinite(vp).all():
            raise ValueError('Network diverged. Reduce the learning rate.')
        tr=float(mean_squared_error(yt,tp)); vl=float(mean_squared_error(yv,vp))
        row={'epoch':epoch,'train_mse':tr,'validation_mse':vl}
        losses.append(row); emit('loss',row)
        # Checkpoint uses VALIDATION ONLY. No random internal validation split.
        if vl<best_loss:
            best_loss=vl; best=copy.deepcopy(nn); best_epoch=epoch
    emit('status','Training the reference random forest on training data only')
    forest=adapters.train_forest(train[FEATURES],yt,seed=42)
    predictions={'Training-mean baseline':np.full(len(test),ym),
                 'Assignment 2 forest (regression adapter)':forest.predict(test[FEATURES]),
                 'Neural network':best.predict(xs)*yd+ym}
    rows=[]
    for name,pred in predictions.items():
        rows.append({'model':name,'test_rmse':float(np.sqrt(mean_squared_error(ys,pred))),
          'test_mae':float(mean_absolute_error(ys,pred)),'test_r2':float(r2_score(ys,pred)),
          'direction_accuracy':float(np.mean((pred>0)==(ys>0)))})
    comparison=pd.DataFrame(rows)
    winner=comparison.loc[comparison.test_rmse.idxmin(),'model']
    interpretation=f'Lowest test RMSE: {winner}. This is an observed holdout comparison, not proof of profitability.'
    return {'scaler':scaler,'stats':stats,'target_stats':target_stats,'network':best,
      'forest':forest,'losses':pd.DataFrame(losses),'best_epoch':best_epoch,
      'comparison':comparison,'interpretation':interpretation,'target_mean':ym,'target_scale':yd}


def predict_network(models,frame):
    return models['network'].predict(models['scaler'].transform(frame[FEATURES]))*models['target_scale']+models['target_mean']
