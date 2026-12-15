"""Check saved binary plans in the original formulation and replay the hours."""
import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix, csr_matrix
import highspy

import refine_common as solve
from common_accuracy import read_case


def validate():
    starts = np.load(solve.DEST / "starts.npy")
    np.testing.assert_array_equal(starts, solve.build_states())
    requests = pd.read_csv(solve.DEST / "targets.csv", index_col="day", float_precision="round_trip")
    network = solve.system()
    pd.testing.assert_frame_equal(requests, solve.design(network), check_exact=True)
    solve.initialize(network, starts, requests)
    original = solve.original
    lp = original.model.engine.getLp()
    M = lp.a_matrix_
    form = csc_matrix if M.format_ == highspy.MatrixFormat.kColwise else csr_matrix
    coefficients = form((M.value_, M.index_, M.start_), shape=(lp.num_row_,lp.num_col_))
    count = rerun = replacements = 0
    errors = np.zeros(4)
    for policy in solve.POLICIES:
        for day in requests.index:
            path = solve.DEST / f"{policy}_{day:03d}.csv"
            target = requests.at[day, policy]
            stored, audit, first = read_case(path, target)
            assert stored.day.eq(day).all() and stored.policy.eq(policy).all()
            np.testing.assert_array_equal(stored.hour, np.arange(day*24, day*24+24))
            count += 1
            rerun += int(audit["rerun"])
            if not audit["replaced"]:
                continue
            state = starts[day - solve.TEST_START].copy()
            with np.load(solve.CERT / path.with_suffix(".npz").name) as archive:
                on = archive["on"].astype(float)
            assert np.isin(on, [0,1]).all()
            # Central replay checks the initial and subsequent minimum times
            # and ramp limits against the realized starting state each hour.
            tested = solve.replay(day, policy, target, state, on)
            original_lp = original.model.engine.getLp()
            solution = original.model.solution
            activity = coefficients @ solution
            violation = max(0., (original_lp.row_lower_-activity).max(), (activity-original_lp.row_upper_).max(),
                            (original_lp.col_lower_-solution).max(), (solution-original_lp.col_upper_).max())
            objective = np.dot(original_lp.col_cost_,solution)+original_lp.offset_
            residual = np.asarray([violation, abs(objective-audit["after_objective"]),
                                   abs(tested.cost_dollars.sum()-audit["after_cost"]),
                                   abs(tested.unserved_mwh.sum()-audit["after_ens"])])
            errors = np.maximum(errors,residual)
            if not np.all(residual <= [2e-5,.002,.002,2e-5]):
                raise ValueError(f"{path.name}: {residual}")
            for field in ("online_units","committed_capacity_mw","starts","unserved_mwh","cost_dollars"):
                np.testing.assert_allclose(tested[field],stored[field], atol=.002 if field=="cost_dollars" else 2e-5,
                                           rtol=0, err_msg=path.name)
            replacements += 1
    print(f"{count} cases, {rerun} gap checks, {replacements} replays ({24*replacements} hours)")
    print("Maximum residuals for constraint, objective, daily cost and ENS:", errors)


if __name__ == "__main__":
    validate()
