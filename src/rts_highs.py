import os
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import highspy as highs
import numpy as np
from scipy.sparse import coo_matrix, csc_matrix, csr_matrix, issparse

from run_rts_adequacy import RESULTS as BASE_RESULTS


OPTIMAL = highs.HighsModelStatus.kOptimal
TIME_LIMIT = highs.HighsModelStatus.kTimeLimit
INF = highs.kHighsInf
RESULTS = BASE_RESULTS / "highs"
THREADS = int(os.environ.get("HIGHS_THREADS", max(1, min(4, (os.cpu_count() or 2) // 2))))


def run_context():
    RESULTS.mkdir(parents=True, exist_ok=True)
    return nullcontext()


class Variables:
    def __init__(self, model, indices):
        self.model = model
        self.indices = np.asarray(indices, dtype=np.int32)

    def __getitem__(self, key):
        return Variables(self.model, self.indices[key])

    def bounds(self, lower, upper):
        lower = np.broadcast_to(lower, self.indices.shape).ravel()
        upper = np.broadcast_to(upper, self.indices.shape).ravel()
        self.model.check(self.model.engine.changeColsBounds(self.indices.size, self.indices.ravel(), lower, upper))

    @property
    def values(self):
        return self.model.solution[self.indices]


class Rows:
    def __init__(self, model, indices):
        self.model = model
        self.indices = indices

    def bounds(self, lower, upper):
        lower = np.broadcast_to(lower, self.indices.shape)
        upper = np.broadcast_to(upper, self.indices.shape)
        self.model.check(self.model.engine.changeRowsBounds(self.indices.size, self.indices, lower, upper))


class LinearModel:
    def __init__(self, gap):
        self.engine = highs.Highs()
        self.option("output_flag", False)
        self.option("threads", THREADS)
        self.option("random_seed", 28)
        self.option("mip_rel_gap", gap)
        self.option("primal_feasibility_tolerance", 1e-8)
        self.option("mip_feasibility_tolerance", 1e-8)

    @staticmethod
    def check(status):
        if status != highs.HighsStatus.kOk:
            raise RuntimeError(f"HiGHS API returned {status}")

    def option(self, name, value):
        self.check(self.engine.setOptionValue(name, value))

    def variables(self, shape, lower=0., upper=INF, integer=False, cost=0.):
        shape = (shape,) if isinstance(shape, (int, np.integer)) else shape
        count = int(np.prod(shape))
        start = self.engine.getNumCol()
        indices = np.arange(start, start + count, dtype=np.int32)
        self.check(self.engine.addCols(count, np.broadcast_to(cost, shape).ravel(),
            np.broadcast_to(lower, shape).ravel(), np.broadcast_to(upper, shape).ravel(),
            0, np.zeros(count + 1, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0)))
        if integer:
            self.check(self.engine.changeColsIntegrality(count, indices, np.ones(count, dtype=np.uint8)))
        return Variables(self, indices.reshape(shape))

    def rows(self, count, *terms, lower=-INF, upper=INF):
        row_parts, col_parts, value_parts = [], [], []
        for variables, coefficients in terms:
            columns = variables.indices.ravel()
            if issparse(coefficients) or np.ndim(coefficients) == 2:
                matrix = coo_matrix(coefficients)
                assert matrix.shape == (count, columns.size)
                row_parts.append(matrix.row)
                col_parts.append(columns[matrix.col])
                value_parts.append(matrix.data)
            else:
                row_parts.append(np.zeros(columns.size, dtype=np.int32) if count == 1 else np.arange(count))
                col_parts.append(columns)
                value_parts.append(np.broadcast_to(coefficients, columns.shape))
        matrix = coo_matrix((np.concatenate(value_parts), (np.concatenate(row_parts), np.concatenate(col_parts))),
                            shape=(count, self.engine.getNumCol())).tocsr()
        matrix.eliminate_zeros()
        start = self.engine.getNumRow()
        self.check(self.engine.addRows(count, np.broadcast_to(lower, (count,)), np.broadcast_to(upper, (count,)),
            matrix.nnz, matrix.indptr, matrix.indices, matrix.data))
        return Rows(self, np.arange(start, start + count, dtype=np.int32))

    def costs(self, variables, coefficients):
        indices = variables.indices.ravel()
        self.check(self.engine.changeColsCost(indices.size, indices,
            np.broadcast_to(coefficients, variables.indices.shape).ravel()))

    def solve(self, allow_limit=False):
        self.engine.run()
        status = self.engine.getModelStatus()
        numerical_statuses = (highs.HighsModelStatus.kSolveError, highs.HighsModelStatus.kUnknown)
        if status in numerical_statuses and not allow_limit:
            self.check(self.engine.clearSolver())
            self.engine.run()
            status = self.engine.getModelStatus()
            if status in numerical_statuses and not self.engine.getLp().integrality_:
                self.check(self.engine.clearSolver())
                self.option("solver", "ipm")
                try:
                    self.engine.run()
                    status = self.engine.getModelStatus()
                finally:
                    self.option("solver", "choose")
        solution = self.engine.getSolution()
        if (status != OPTIMAL and not (allow_limit and status == TIME_LIMIT)) or not solution.value_valid:
            raise RuntimeError(f"HiGHS did not return a usable solution: {status}")
        self.solution = np.asarray(solution.col_value)
        return self.engine.getInfo().mip_gap

    def solve_scip(self, gap, *, warm_start_limit=5., time_limit=INF, optimality=False):
        from pyscipopt import Model, SCIP_PARAMEMPHASIS

        lp = self.engine.getLp()
        names = [f"column_{index}" for index in range(lp.num_col_)]
        if not lp.col_names_:
            for index, name in enumerate(names):
                self.check(self.engine.passColName(index, name))
        warm_values = None
        warm_start_seconds = 0.
        if warm_start_limit > 0:
            warm_start_started = perf_counter()
            self.option("time_limit", warm_start_limit)
            try:
                self.engine.run()
            finally:
                self.option("time_limit", highs.kHighsInf)
            warm_start_seconds = perf_counter() - warm_start_started
            warm_start = self.engine.getSolution()
            if warm_start.value_valid:
                warm_values = np.asarray(warm_start.col_value)
        with TemporaryDirectory() as directory:
            path = str(Path(directory) / "schedule.mps")
            if self.engine.writeModel(path) == highs.HighsStatus.kError:
                raise RuntimeError("Could not export the schedule model")
            solver = Model()
            solver.hideOutput()
            solver.readProblem(path)
            if optimality:
                solver.setEmphasis(SCIP_PARAMEMPHASIS.OPTIMALITY)
            solver.setRealParam("limits/gap", gap)
            if np.isfinite(time_limit):
                solver.setRealParam("limits/time", time_limit)
            solver.setIntParam("heuristics/alns/freq", -1)
            if warm_values is not None:
                solution = solver.createSol()
                for variable in solver.getVars(transformed=False):
                    solution[variable] = warm_values[int(variable.name.removeprefix("column_"))]
                solver.addSol(solution, free=True)
            scip_started = perf_counter()
            solver.optimize()
            scip_seconds = perf_counter() - scip_started
            primal, dual = solver.getPrimalbound(), solver.getDualbound()
            self.scip_diagnostics = dict(warm_start_seconds=warm_start_seconds, scip_seconds=scip_seconds,
                primal_bound=primal, dual_bound=dual, root_bound=solver.getDualboundRoot(),
                nodes=solver.getNNodes(), lp_iterations=solver.getNLPIterations(), status=solver.getStatus(),
                relative_gap=(abs(primal - dual) / max(1e-12, abs(primal))
                              if solver.getBestSol() is not None else None))
            print(f"SCIP solve: HiGHS warm start {warm_start_seconds:.1f}s; SCIP {scip_seconds:.1f}s; "
                  f"{solver.getStatus()}, nodes {solver.getNNodes()}, LP iterations {solver.getNLPIterations()}, "
                  f"primal {primal:.6g}, dual {dual:.6g}", flush=True)
            if solver.getStatus() not in ("optimal", "gaplimit") or solver.getBestSol() is None:
                raise RuntimeError(f"SCIP did not return a certified schedule: {solver.getStatus()}")
            solution = solver.getBestSol()
            self.solution = np.full(lp.num_col_, np.nan)
            for variable in solver.getVars(transformed=False):
                self.solution[int(variable.name.removeprefix("column_"))] = solution[variable]
            np.testing.assert_array_less(np.asarray(lp.col_lower_) - 2e-5, self.solution)
            np.testing.assert_array_less(self.solution, np.asarray(lp.col_upper_) + 2e-5)
            integer = np.array([kind == highs.HighsVarType.kInteger for kind in lp.integrality_])
            np.testing.assert_allclose(self.solution[integer], np.rint(self.solution[integer]), rtol=0, atol=1e-7)
            matrix = lp.a_matrix_
            matrix_type = csc_matrix if matrix.format_ == highs.MatrixFormat.kColwise else csr_matrix
            activity = matrix_type((matrix.value_, matrix.index_, matrix.start_),
                                   shape=(lp.num_row_, lp.num_col_)) @ self.solution
            np.testing.assert_array_less(np.asarray(lp.row_lower_) - 2e-5, activity)
            np.testing.assert_array_less(activity, np.asarray(lp.row_upper_) + 2e-5)
            objective = np.dot(lp.col_cost_, self.solution) + lp.offset_
            np.testing.assert_allclose(objective, primal, rtol=1e-8, atol=1e-4)
            actual_gap = abs(objective - dual) / max(1e-12, abs(objective))
            if actual_gap > gap + 1e-8:
                raise RuntimeError(f"SCIP relative gap {actual_gap:g} exceeds {gap:g}")
            return actual_gap

    def close(self):
        self.engine.clear()
