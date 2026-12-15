"""Check severity estimates with a common analytical control variate and independent path halves."""
import numpy as np
import pandas as pd

from transfer_bounds import daily
from transfer_dispatch import availability, envelopes, network, plan
from transfer_inputs import OUT
from transfer_reference import PATHS


def main():
    groups = pd.read_csv(OUT/'scores.csv.gz').groupby(['year','case','scale'])
    rows = []
    for (year,case,scale), data in groups:
        net = network(year,case)
        rating = envelopes(net, plan(year,case,scale))[0]
        live = availability(year,PATHS,net)
        simulated = np.array([daily((net['demand']-(rating*available).sum(axis=1)).clip(min=0)) for available in live])
        with np.load(OUT/'reference'/f'{year}_{case}_{scale}.npz') as saved:
            truth = saved['loss']
        assert (simulated <= truth + 1e-5).all()
        corrected = truth - simulated + data.rated.to_numpy()
        for method, sample in [('raw',truth),('control',corrected),('first',corrected[:32]),('last',corrected[32:])]:
            errors = {key:abs(sample.mean(axis=0) - data[key].to_numpy()).mean()
                      for key in ('rated','start','stop','transition','line','network')}
            rows.append(dict(year=year,case=case,scale=scale,method=method,**errors,
                             mcse=sample.mean(axis=1).std(ddof=1)/np.sqrt(len(sample)),
                             gain=errors['rated']-errors['transition'],
                             network_gain=errors['transition']-errors['network']))
    pd.DataFrame(rows).to_csv(OUT/'precision.csv',index=False)


if __name__=='__main__':
    main()
