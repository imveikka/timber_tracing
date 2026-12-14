from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment

import log_utility as lutil
import rgccn

import torch
import torch.nn.functional as F

from pyscipopt import Model, quicksum, Conshdlr, SCIP_RESULT
import networkx as nx


def test_log_pair(boards, log, workers=None):
    """
    Computes the normalized cross-correlation between a log's knotmap and a boards' knotmap.
    """
    diff = np.diff(log["bounds"]) - np.diff(boards["bounds"])

    resolution = boards["resolution"]
    n_length, n_angle = resolution

    aa, ll = np.meshgrid(
        np.linspace(-np.pi, np.pi, n_angle),
        np.linspace(boards["bounds"][0] - diff/2, boards["bounds"][1] + diff/2, n_length)
    )

    data = np.c_[aa.ravel(), ll.ravel()]
    reference = log["knotmap"].reshape(resolution)
    target = lutil.fit_points(boards, data, "knotmap").reshape(resolution)
    targets = np.stack((
        target, target[:, ::-1],
    ))

    s = (2 * resolution[0] - 1, resolution[1])
    axes = (1, 2)
    f = np.expand_dims(reference, (0, -1))
    g = np.expand_dims(targets, -1)

    cc = rgccn.rgccn_cc(f, g, s=s, axes=axes, workers=workers)
    peak = cc.max()
    denom = np.linalg.norm(reference) * np.linalg.norm(target)

    return peak / denom


def get_log_mask(table, config, year=None):
    if config == "All":
        mask = np.full(len(table), True)
    else:
        mask = table["Config"] == config
    if year is not None:
        mask *= table["Year"] == year
    return mask


def format_log_config(config, year=None):
    out = config
    if year is not None:
        out += f" ({year})"
    return out


def trace_log_greedy(M):
    n_stacks, _ = M.shape
    taken = set()
    ids = (-M).argsort(1)
    out = []
    for row in ids:
        for id in row:
            if id not in taken:
                out.append(id)
                taken.add(id)
                break
    return np.arange(n_stacks), np.asarray(out)


def trace_log_deterministic(M):
    return linear_sum_assignment(M, maximize=True)


def soft_score(cc, gamma=0):

    h, w = cc.shape[-2:]

    ix = cc.flatten(-2).argmax(dim=-1)
    ixh, ixw = torch.unravel_index(ix, (h, w))
    shifts = torch.stack([ixh - h//2, ixw - w//2]).double()
    r = torch.linalg.vector_norm(shifts, dim=(0,), keepdim=True)
    r *= -gamma
    r = torch.exp(r, out=r)

    return F.relu(cc.amax(dim=(-2, -1))) * r


def test_board_maps(Z, metric="cc", gamma=0):
    """
    Computes the pairwise similarity scores between a set of boards
    using the specified generalized cross-correlation method.
    """
    scores = torch.zeros((len(Z), len(Z)))
    h, w = Z.shape[1:-1]
    method = {
        "cc": rgccn.rgccn_cc,
        "phat": rgccn.rgccn_phat,
        "scot": rgccn.rgccn_scot,
    }[metric]
    for i in range(len(Z)-1):
        f = Z[i:i+1]
        g = Z[i+1:]
        cc = method(f.flip(1), g, s=(h, w), axes=(1, 2))
        if metric == "cc":
            f_norm = torch.linalg.vector_norm(f, dim=(1, 2, 3))
            g_norm = torch.linalg.vector_norm(g, dim=(1, 2, 3))
            denom = (f_norm * g_norm).reshape(-1, 1, 1)
            cc /= denom
        score = soft_score(cc, gamma=gamma)
        scores[i+1:, i] = scores[i, i+1:] = score.cpu()
        if i % 2 == 0:
            scores[i, i+1] = scores[i+1, i] = 1   
    return scores


def trace_board_greedy(M, n_logs, n_max_per_stack=3):
    L = 2 * n_max_per_stack
    E_max = len(M) - n_logs
    E = sorted(
        (-M[i, j].item(), i, j)
        for i, j in combinations(range(len(M)), 2)
    )
    A = np.zeros((len(M), len(M)))
    partitions = [{i,} for i in range(len(M))]
    degrees = [0 for _ in range(len(M))]
    
    added = 0
    for (_, u, v) in E:
        p1, p2 = partitions[u], partitions[v]
        conditions = (
            p1 != p2,
            (len(p1) + len(p2)) <= L,
            degrees[u] < 2,
            degrees[v] < 2,
        )
        if all(conditions):
            A[u, v] = A[v, u] = 1
            p = p1 | p2
            for node in p: partitions[node] = p
            degrees[u] += 1
            degrees[v] += 1
            added += 1
            if added == E_max: break 
    return A


class PCEC(Conshdlr):


    def createCons(self, name, x, L):
        cons = self.model.createCons(self, name)
        cons.data = {"x": x, "L": L}
        return cons


    def conscheck(self, constraints, solution, check_integrality,
                  check_lp_rows, print_reason, completely, **results):
        for cons in constraints:
            x = cons.data["x"]
            L = cons.data["L"]
            graph = self.build_graph(x, solution)
            if self.find_infeasible_comps(graph, L):
                return {"result": SCIP_RESULT.INFEASIBLE}
        return {"result": SCIP_RESULT.FEASIBLE}


    def consenfolp(self, constraints, n_useful_conss, sol_infeasible):
        added = False
        for cons in constraints:
            x = cons.data["x"]
            L = cons.data["L"]
            graph = self.build_graph(x)
            subgraphs = self.find_infeasible_comps(graph, L)
            for S in subgraphs:
                added = True
                vertices = set(S.nodes())
                oper = quicksum(var for (i, j), var in x.items() 
                                if {i, j} <= vertices)
                if S.number_of_edges() == S.number_of_nodes():
                    rhs = S.number_of_nodes() - 1
                else:
                    rhs = S.number_of_nodes() - np.ceil(S.number_of_nodes() / (L + 1))
                self.model.addCons(oper <= rhs)
        if added:
            return {"result": SCIP_RESULT.CONSADDED}
        else:
            return {"result": SCIP_RESULT.FEASIBLE}


    def conslock(self, constraint, locktype, nlockspos, nlocksneg):
        pass


    def build_graph(self, x, solution=None):
        G = nx.Graph()
        for (i, j), var in x.items():
            if self.model.getSolVal(solution, var) > 0.5:
                G.add_edge(i, j)
        return G


    def find_infeasible_comps(self, graph, L):
        out = []
        components = list(nx.connected_components(graph))
        for component in components:
            S = graph.subgraph(component)
            n_edges = S.number_of_edges()
            if n_edges == S.number_of_nodes():
                out.append(S)
            elif (n_edges > L):
                out.append(S)
        return out


def trace_board_deterministic(M, n_logs, n_max_per_stack=3):
    model = Model()

    x = {}
    n = M.shape[0]
    L = 2 * n_max_per_stack - 1

    A = np.zeros((n, n))

    for i, j in combinations(range(n), 2):
        x[i, j] = model.addVar(name=f"x({i},{j})", vtype="B")

    model.setObjective(quicksum(M[i, j] * x[i, j] for i, j in combinations(range(n), 2)),
                       sense="maximize")

    model.addCons(quicksum(x.values()) == n - n_logs)

    for i in range(n):
        deg = quicksum(x[i, j] for j in range(i+1, n)) \
            + quicksum(x[j, i] for j in range(i-1, -1, -1))
        model.addCons(deg >= 1)
        model.addCons(deg <= 2)

    handler = PCEC()
    model.includeConshdlr(handler, "PCEC", "Eliminate too long paths and cycles",
                          chckpriority = -10, enfopriority = -10)
    cons = handler.createCons("paths_and_cycles", x, L)
    model.addPyCons(cons)

    model.optimize()
    
    for (i, j), var in x.items():
        A[i, j] = A[j, i] = model.getVal(var) > 0.5
    
    return A