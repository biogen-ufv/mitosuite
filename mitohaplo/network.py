"""Haplotype networks: MST, MSN (Bandelt et al. 1999), TCS-like statistical parsimony network
(Templeton et al. 1992; connection limit approximated) and Median-Joining network (Bandelt,
Forster & Röhl 1999), with the mutations of every edge and GraphML export."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import combinations, product
from typing import Dict, List, Optional, Sequence, Set, Tuple

import networkx as nx
import pandas as pd

from mitohaplo.analysis import VALID_DNA, AnalysisResult, HaplotypeInfo


@dataclass
class HaplotypeNetworkResult:
    """Estrutura de retorno da rede de haplótipos construída."""

    graph: nx.Graph
    method: str
    n_haplotypes: int
    n_median_vectors: int
    n_edges: int
    n_components: int
    total_mutations: int
    parsimony_limit: Optional[int] = None
    edge_table: pd.DataFrame = field(default_factory=pd.DataFrame)
    warnings: List[str] = field(default_factory=list)


def _hamming_distance(
    seq_a: str, seq_b: str, gap_as_fifth_state: bool = False
) -> int:
    """Distância mutacional (Hamming) ignorando caracteres ausentes/ambíguos."""
    valid = VALID_DNA | {"-"} if gap_as_fifth_state else VALID_DNA
    return sum(
        1 for ca, cb in zip(seq_a, seq_b) if ca in valid and cb in valid and ca != cb
    )


def _describe_mutations(
    seq_a: str,
    seq_b: str,
    positions: Sequence[int],
    gap_as_fifth_state: bool = False,
) -> List[str]:
    """Retorna lista legível de mutações entre duas sequências (ex: '120:A->G')."""
    valid = VALID_DNA | {"-"} if gap_as_fifth_state else VALID_DNA
    muts: List[str] = []
    for pos, ca, cb in zip(positions, seq_a, seq_b):
        if ca in valid and cb in valid and ca != cb:
            muts.append(f"{pos}:{ca}->{cb}")
    return muts


def compute_tcs_parsimony_limit(
    seq_length: int, probability: float = 0.95, b: int = 3
) -> int:
    """
    Connection limit of statistical parsimony: the largest number of differences j for which the
    probability that no site was hit more than once stays above `probability`, approximated as
    prod_{i<=j} (1 - 2i / (b (L - i + 1))) with b = 3 possible changes per site. This follows the
    idea of Templeton, Crandall & Sing (1992) but is an approximation of their equations: the limit
    can differ by a step or two from TCS / PopART; a fixed limit can be set instead.
    """
    if seq_length <= 2:
        return 1
    p_cum = 1.0
    limit = 1
    max_steps = max(1, seq_length // 2)
    for j in range(1, max_steps + 1):
        denom = b * (seq_length - j + 1)
        if denom <= 0:
            break
        q_j = (2.0 * j) / denom
        if q_j >= 1.0:
            break
        p_cum *= 1.0 - q_j
        if p_cum >= probability:
            limit = j
        else:
            break
    return max(1, limit)


def _init_base_graph(haplotypes: Sequence[HaplotypeInfo]) -> nx.Graph:
    """Inicializa grafo com os nós observados (haplótipos)."""
    g = nx.Graph()
    for h in haplotypes:
        g.add_node(
            h.haplotype_id,
            node_type="haplotype",
            count=h.count,
            sample_ids=list(h.sample_ids),
            population_counts=dict(h.population_counts),
            variable_sequence=h.variable_sequence,
        )
    return g


def _build_mst_edges(
    node_ids: Sequence[str], dist_lookup: Dict[Tuple[str, str], int]
) -> List[Tuple[str, str, int]]:
    """Constrói Árvore Geradora Mínima (Kruskal) sobre um conjunto de nós."""
    full = nx.Graph()
    for n in node_ids:
        full.add_node(n)
    for i, u in enumerate(node_ids):
        for v in node_ids[i + 1 :]:
            d = dist_lookup[(u, v)]
            full.add_edge(u, v, weight=d)
    mst = nx.minimum_spanning_tree(full, weight="weight")
    return [(u, v, int(data["weight"])) for u, v, data in mst.edges(data=True)]


def _build_msn_edges(
    node_ids: Sequence[str],
    dist_lookup: Dict[Tuple[str, str], int],
    epsilon: int = 0,
    max_distance: Optional[int] = None,
) -> List[Tuple[str, str, int]]:
    """
    Constrói Minimum Spanning Network (Bandelt et al., 1999).
    Se epsilon > 0, inclui também conexões alternativas dentro da tolerância epsilon
    acima da distância mínima que conecta dois componentes (usado no MJN).
    Se max_distance for informado (usado no TCS), não adiciona arestas acima desse limite.
    """
    n = len(node_ids)
    if n <= 1:
        return []

    # Agrupa pares por distância crescente
    by_dist: Dict[int, List[Tuple[str, str]]] = defaultdict(list)
    for i, u in enumerate(node_ids):
        for v in node_ids[i + 1 :]:
            d = dist_lookup[(u, v)]
            if max_distance is not None and d > max_distance:
                continue
            by_dist[d].append((u, v))

    if not by_dist:
        return []

    g = nx.Graph()
    g.add_nodes_from(node_ids)
    edges: Set[Tuple[str, str]] = set()

    # Mapeamento do limiar mínimo de conexão entre cada par de nós (para epsilon > 0)
    sorted_dists = sorted(by_dist.keys())
    if epsilon == 0:
        for d in sorted_dists:
            # Componentes conexos antes de adicionar arestas de peso d
            comp_map: Dict[str, int] = {}
            for cid, comp in enumerate(nx.connected_components(g)):
                for node in comp:
                    comp_map[node] = cid

            added_any = False
            for u, v in by_dist[d]:
                if comp_map[u] != comp_map[v]:
                    g.add_edge(u, v, weight=d)
                    pair = (u, v) if u < v else (v, u)
                    edges.add(pair)
                    added_any = True

            if added_any and nx.is_connected(g):
                break
    else:
        # Calcula distância minimax (bottleneck) na MST para cada par (u, v)
        mst_edges = _build_mst_edges(node_ids, dist_lookup)
        mst_g = nx.Graph()
        mst_g.add_nodes_from(node_ids)
        for u, v, w in mst_edges:
            if max_distance is None or w <= max_distance:
                mst_g.add_edge(u, v, weight=w)

        for i, u in enumerate(node_ids):
            for v in node_ids[i + 1 :]:
                d = dist_lookup[(u, v)]
                if max_distance is not None and d > max_distance:
                    continue
                if nx.has_path(mst_g, u, v):
                    path = nx.shortest_path(mst_g, u, v)
                    bottleneck = max(
                        int(mst_g[path[k]][path[k + 1]]["weight"])
                        for k in range(len(path) - 1)
                    )
                    if d <= bottleneck + epsilon:
                        pair = (u, v) if u < v else (v, u)
                        edges.add(pair)

    result: List[Tuple[str, str, int]] = []
    for u, v in sorted(edges):
        result.append((u, v, dist_lookup[(u, v)]))
    return result


def _compute_medians(
    seq_u: str, seq_v: str, seq_w: str, max_candidates: int = 8
) -> List[str]:
    """
    Gera sequências medianas (consenso majoritário sítio a sítio) para uma tríade (u, v, w).
    Quando todos os 3 caracteres diferem em um sítio, ramifica até max_candidates combinações.
    """
    site_choices: List[List[str]] = []
    ambiguous_sites = 0
    for cu, cv, cw in zip(seq_u, seq_v, seq_w):
        if cu == cv or cu == cw:
            site_choices.append([cu])
        elif cv == cw:
            site_choices.append([cv])
        else:
            ambiguous_sites += 1
            if 3**ambiguous_sites <= max_candidates:
                site_choices.append([cu, cv, cw])
            else:
                # Limita explosão combinatória em dados hipervariáveis
                site_choices.append([cu])

    medians = ["".join(comb) for comb in product(*site_choices)]
    return medians


def _build_mjn(
    haplotypes: Sequence[HaplotypeInfo],
    epsilon: int = 0,
    gap_as_fifth_state: bool = False,
    max_median_vectors: int = 40,
) -> Tuple[nx.Graph, List[str]]:
    """
    Implementação do algoritmo Median-Joining Network (Bandelt, Forster & Röhl, 1999):
    1. Constrói rede de limiar (MSN com tolerância epsilon).
    2. Identifica tríades viáveis e gera vetores medianos (consenso majoritário) de custo mínimo.
    3. Adiciona novos vetores medianos iterativamente até convergência.
    4. Remove vetores medianos obsoletos (grau <= 2 sem ganho de parcimônia).
    """
    warnings: List[str] = []
    g = _init_base_graph(haplotypes)
    if len(haplotypes) <= 1:
        return g, warnings

    # Sequências nos sítios variáveis (se não houver sítios variáveis, retorna grafo trivial)
    if not haplotypes[0].variable_sequence:
        return g, warnings

    node_seqs: Dict[str, str] = {h.haplotype_id: h.variable_sequence for h in haplotypes}
    seq_to_node: Dict[str, str] = {h.variable_sequence: h.haplotype_id for h in haplotypes}
    observed_nodes: Set[str] = set(node_seqs.keys())

    def calc_dist_lookup(nodes: Sequence[str]) -> Dict[Tuple[str, str], int]:
        dl: Dict[Tuple[str, str], int] = {}
        for i, u in enumerate(nodes):
            su = node_seqs[u]
            for v in nodes[i + 1 :]:
                d = _hamming_distance(su, node_seqs[v], gap_as_fifth_state)
                dl[(u, v)] = d
                dl[(v, u)] = d
        return dl

    mv_counter = 0
    max_iterations = 25

    for _ in range(max_iterations):
        nodes = list(node_seqs.keys())
        dist_lookup = calc_dist_lookup(nodes)
        thresh_edges = _build_msn_edges(nodes, dist_lookup, epsilon=epsilon)

        # Adjacência na rede de limiar
        adj: Dict[str, Set[str]] = defaultdict(set)
        for u, v, _ in thresh_edges:
            adj[u].add(v)
            adj[v].add(u)

        # Tríades viáveis: pares de vizinhos (v, w) de um nó central u
        triplets: Set[Tuple[str, str, str]] = set()
        for u in nodes:
            nbrs = sorted(adj[u])
            if len(nbrs) < 2:
                continue
            for v, w in combinations(nbrs, 2):
                trip = tuple(sorted((u, v, w)))
                triplets.add(trip)

        # Avalia candidatos medianos novos
        best_cost: Optional[int] = None
        candidates: Dict[str, int] = {}  # median_seq -> min_cost

        for u, v, w in triplets:
            su, sv, sw = node_seqs[u], node_seqs[v], node_seqs[w]
            # Soma direta sem mediano (para verificar se o mediano realmente ajuda)
            medians = _compute_medians(su, sv, sw)
            for mseq in medians:
                if mseq in seq_to_node:
                    continue
                cost = (
                    _hamming_distance(su, mseq, gap_as_fifth_state)
                    + _hamming_distance(sv, mseq, gap_as_fifth_state)
                    + _hamming_distance(sw, mseq, gap_as_fifth_state)
                )
                if mseq not in candidates or cost < candidates[mseq]:
                    candidates[mseq] = cost
                if best_cost is None or cost < best_cost:
                    best_cost = cost

        if not candidates or best_cost is None:
            break

        # Seleciona medianos dentro de best_cost + epsilon
        selected = [
            mseq for mseq, cost in candidates.items() if cost <= best_cost + epsilon
        ]
        # Ordena deterministicamente
        selected.sort()

        added = 0
        for mseq in selected:
            if mv_counter >= max_median_vectors:
                warnings.append(
                    f"Maximum number of median vectors ({max_median_vectors}) reached in the MJN; "
                    "consider a smaller ε or filtering hypervariable sites."
                )
                break
            mv_counter += 1
            mv_id = f"MV{mv_counter}"
            node_seqs[mv_id] = mseq
            seq_to_node[mseq] = mv_id
            added += 1

        if added == 0 or mv_counter >= max_median_vectors:
            break

    # Constrói MSN final sobre haplótipos + vetores medianos
    all_nodes = list(node_seqs.keys())
    final_dist = calc_dist_lookup(all_nodes)
    final_edges = _build_msn_edges(all_nodes, final_dist, epsilon=epsilon)

    net = _init_base_graph(haplotypes)
    for nid, seq in node_seqs.items():
        if nid not in observed_nodes:
            net.add_node(
                nid,
                node_type="median_vector",
                count=0,
                sample_ids=[],
                population_counts={},
                variable_sequence=seq,
            )
    for u, v, w in final_edges:
        net.add_edge(u, v, weight=w)

    # Poda iterativa de vetores medianos obsoletos (Bandelt et al., 1999, Passo 4)
    changed = True
    while changed:
        changed = False
        mv_nodes = [
            n
            for n, d in net.nodes(data=True)
            if d.get("node_type") == "median_vector"
        ]
        for mv in mv_nodes:
            if mv not in net:
                continue
            deg = net.degree(mv)
            if deg <= 1:
                net.remove_node(mv)
                changed = True
            elif deg == 2:
                nbrs = list(net.neighbors(mv))
                a, b = nbrs[0], nbrs[1]
                w_am = int(net[a][mv]["weight"])
                w_mb = int(net[mv][b]["weight"])
                d_ab = _hamming_distance(
                    node_seqs[a], node_seqs[b], gap_as_fifth_state
                )
                # Se a remoção não aumenta o comprimento mutacional, remove MV redundante
                if d_ab <= w_am + w_mb:
                    net.remove_node(mv)
                    if not net.has_edge(a, b):
                        net.add_edge(a, b, weight=d_ab)
                    changed = True

    # Renumera vetores medianos restantes sequencialmente (mv1, mv2, ...)
    remaining_mvs = sorted(
        [n for n, d in net.nodes(data=True) if d.get("node_type") == "median_vector"]
    )
    if remaining_mvs:
        relabel = {old: f"mv{i}" for i, old in enumerate(remaining_mvs, start=1)}
        net = nx.relabel_nodes(net, relabel)

    return net, warnings


def build_haplotype_network(
    analysis: AnalysisResult,
    method: str = "MJN",
    epsilon: int = 0,
    tcs_probability: float = 0.95,
    tcs_fixed_limit: Optional[int] = None,
    gap_as_fifth_state: bool = False,
    tcs_no_limit: bool = False,
) -> HaplotypeNetworkResult:
    """
    Haplotype network by:
      - 'MST': minimum spanning tree;
      - 'MSN': minimum spanning network (Bandelt et al. 1999);
      - 'TCS': statistical-parsimony-like network: the MSN restricted to connections within the
        parsimony limit (fixed, approximated from the probability, or none); unsampled
        intermediates are shown as mutational steps on the edges, not inferred as nodes;
      - 'MJN': median-joining network (Bandelt, Forster & Röhl 1999).
    """
    method_upper = method.upper()
    haplotypes = analysis.haplotypes
    warnings: List[str] = []
    parsimony_limit: Optional[int] = None

    if len(haplotypes) == 1:
        g = _init_base_graph(haplotypes)
        return HaplotypeNetworkResult(
            graph=g,
            method=method_upper,
            n_haplotypes=1,
            n_median_vectors=0,
            n_edges=0,
            n_components=1,
            total_mutations=0,
            parsimony_limit=None,
            edge_table=pd.DataFrame(
                columns=["From", "To", "Mutations", "Changed sites"]
            ),
            warnings=["Only 1 haplotype found (all sequences are identical at the analysed sites)."],
        )

    # Distâncias entre haplótipos observados
    h_ids = [h.haplotype_id for h in haplotypes]
    dist_mat = analysis.haplotype_distance_matrix
    dist_lookup: Dict[Tuple[str, str], int] = {}
    for i, u in enumerate(h_ids):
        for v in h_ids[i + 1 :]:
            d = int(dist_mat.loc[u, v])
            dist_lookup[(u, v)] = d
            dist_lookup[(v, u)] = d

    if method_upper == "MST":
        g = _init_base_graph(haplotypes)
        for u, v, w in _build_mst_edges(h_ids, dist_lookup):
            g.add_edge(u, v, weight=w)
    elif method_upper == "MSN":
        g = _init_base_graph(haplotypes)
        for u, v, w in _build_msn_edges(h_ids, dist_lookup, epsilon=0):
            g.add_edge(u, v, weight=w)
    elif method_upper == "TCS":
        if tcs_no_limit:
            parsimony_limit = None
        elif tcs_fixed_limit is not None and tcs_fixed_limit > 0:
            parsimony_limit = int(tcs_fixed_limit)
        else:
            parsimony_limit = compute_tcs_parsimony_limit(
                analysis.overall_stats.analyzed_length, probability=tcs_probability
            )
        g = _init_base_graph(haplotypes)
        edges = _build_msn_edges(
            h_ids, dist_lookup, epsilon=0, max_distance=parsimony_limit
        )
        for u, v, w in edges:
            g.add_edge(u, v, weight=w)
        n_comp = nx.number_connected_components(g)
        if n_comp > 1:
            warnings.append(
                f"TCS (limit = {parsimony_limit} mutations): the network is split into "
                f"{n_comp} disconnected sub-networks (divergence exceeds the statistical parsimony limit)."
            )
    elif method_upper == "MJN":
        g, mjn_warnings = _build_mjn(
            haplotypes,
            epsilon=epsilon,
            gap_as_fifth_state=gap_as_fifth_state,
        )
        warnings.extend(mjn_warnings)
    else:
        raise ValueError(f"Unknown network method: {method}")

    # Anota cada aresta com as posições exatas das mutações
    var_positions = analysis.variable_positions
    edge_rows = []
    total_muts = 0
    for u, v, data in g.edges(data=True):
        w = int(data.get("weight", 0))
        total_muts += w
        su = g.nodes[u].get("variable_sequence", "")
        sv = g.nodes[v].get("variable_sequence", "")
        mut_list = (
            _describe_mutations(su, sv, var_positions, gap_as_fifth_state)
            if su and sv and len(su) == len(var_positions)
            else []
        )
        data["mutations"] = mut_list
        mut_preview = ", ".join(mut_list[:12])
        if len(mut_list) > 12:
            mut_preview += f" (+{len(mut_list) - 12} more)"
        edge_rows.append(
            {
                "From": u,
                "To": v,
                "Mutations": w,
                "Changed sites": mut_preview,
            }
        )

    edge_df = pd.DataFrame(edge_rows)
    if not edge_df.empty:
        edge_df = edge_df.sort_values(
            by=["Mutations", "From", "To"]
        ).reset_index(drop=True)

    n_mv = sum(
        1 for _, d in g.nodes(data=True) if d.get("node_type") == "median_vector"
    )
    return HaplotypeNetworkResult(
        graph=g,
        method=method_upper,
        n_haplotypes=len(haplotypes),
        n_median_vectors=n_mv,
        n_edges=g.number_of_edges(),
        n_components=nx.number_connected_components(g),
        total_mutations=total_muts,
        parsimony_limit=parsimony_limit,
        edge_table=edge_df,
        warnings=warnings,
    )


def export_network_graphml(net: HaplotypeNetworkResult) -> str:
    """Exporta a rede de haplótipos em formato GraphML (compatível com Cytoscape/Gephi)."""
    g_clean = nx.Graph()
    for n, d in net.graph.nodes(data=True):
        pop_str = ";".join(
            f"{k}:{v}" for k, v in sorted(d.get("population_counts", {}).items())
        )
        g_clean.add_node(
            str(n),
            node_type=str(d.get("node_type", "haplotype")),
            count=int(d.get("count", 0)),
            populations=pop_str,
            samples=";".join(d.get("sample_ids", [])),
        )
    for u, v, d in net.graph.edges(data=True):
        g_clean.add_edge(
            str(u),
            str(v),
            weight=int(d.get("weight", 1)),
            mutations=";".join(d.get("mutations", [])),
        )
    return "\n".join(nx.generate_graphml(g_clean))
