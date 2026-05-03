"""
student.py  --  Bayesian Network Implementation
================================================
CS 165A -- Coding Assignment 2: Bayesian Network

Instructions
------------
* Complete every function / method body marked with
      raise NotImplementedError("TODO")
* Do NOT import any external Bayesian-network library
  (e.g. pgmpy, pomegranate, bnlearn).  You MAY use:
      numpy, pandas, csv, math, random, collections, itertools
* Do NOT modify any provided (already-implemented) method signatures.
* You may add private helper functions anywhere below the imports.

Submission
----------
Upload only this file to Gradescope.
"""

import math
import random
from collections import defaultdict, deque

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Utility helper
# ---------------------------------------------------------------------------

def load_csv(filepath: str) -> pd.DataFrame:
    """Load the dataset CSV into a pandas DataFrame."""
    return pd.read_csv(filepath)


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------

class Graph:
    """
    A directed acyclic graph (DAG) representing the structure of a
    Bayesian Network.

    Nodes are variable names (strings).
    Edges are directed parent -> child relationships.

    The following methods are already implemented for you:
        add_node, add_edge, get_parents, get_children

    You must implement:
        topological_sort
    """

    def __init__(self):
        self.nodes: list[str] = []
        self._parents:  dict[str, list[str]] = defaultdict(list)
        self._children: dict[str, list[str]] = defaultdict(list)

    # ------------------------------------------------------------------
    # Provided -- DO NOT MODIFY
    # ------------------------------------------------------------------

    def add_node(self, name: str) -> None:
        """Add a variable node. Does nothing if the node already exists."""
        if name not in self.nodes:
            self.nodes.append(name)

    def add_edge(self, parent: str, child: str) -> None:
        """
        Add a directed edge parent -> child.

        Raises ValueError if either node has not been added yet.
        Does nothing if the edge already exists.
        """
        if parent not in self.nodes:
            raise ValueError(f"Node '{parent}' does not exist.")
        if child not in self.nodes:
            raise ValueError(f"Node '{child}' does not exist.")
        if parent not in self._parents[child]:
            self._parents[child].append(parent)
            self._children[parent].append(child)

    def get_parents(self, node: str) -> list[str]:
        """Return the list of parent nodes for *node* (empty if root)."""
        return list(self._parents[node])

    def get_children(self, node: str) -> list[str]:
        """Return the list of child nodes for *node* (empty if leaf)."""
        return list(self._children[node])

    # ------------------------------------------------------------------
    # TODO -- implement this method
    # ------------------------------------------------------------------

    def topological_sort(self) -> list[str]:
        """
        Return all node names in a valid topological order, i.e. every
        parent appears before its children.

        Raises ValueError if the graph contains a directed cycle.
        """
        in_degree = {node: 0 for node in self.nodes}

        for child in self.nodes:
            for parent in self._parents[child]:
                in_degree[child] += 1

        queue = deque([n for n in self.nodes if in_degree[n] == 0])
        order = []

        while queue:
            node = queue.popleft()
            order.append(node)

            for child in self._children[node]:
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    queue.append(child)

        if len(order) != len(self.nodes):
            raise ValueError("Graph contains a cycle")

        return order

    # ------------------------------------------------------------------
    # Provided helper
    # ------------------------------------------------------------------

    @property
    def edges(self) -> list[tuple[str, str]]:
        """All directed edges as (parent, child) pairs."""
        result = []
        for child, parents in self._parents.items():
            for parent in parents:
                result.append((parent, child))
        return result

    def __repr__(self) -> str:
        return f"Graph(nodes={self.nodes}, edges={self.edges})"


# ---------------------------------------------------------------------------
# CPT
# ---------------------------------------------------------------------------

class CPT:
    """
    Conditional Probability Table for a single variable given its parents.

    Stores P(variable | parents) as a nested dictionary:

        self.table[parent_value_tuple][variable_value] = probability

    For root nodes (no parents), the key is the empty tuple ():

        self.table[()]["<30"] = 0.33

    Attributes
    ----------
    variable : str
        Name of the variable this CPT belongs to.
    parents : list[str]
        Ordered list of parent variable names.
    values : list
        Domain (all possible values) of this variable.
    table : dict
        The probability table, populated by fit().
    """

    def __init__(self, variable: str, parents: list[str], values: list):
        self.variable = variable
        self.parents  = parents
        self.values   = values
        self.table: dict = {}

    # ------------------------------------------------------------------
    # TODO -- implement these methods
    # ------------------------------------------------------------------

    def fit(self, data: pd.DataFrame) -> None:
        """
        Estimate CPT probabilities from *data* using maximum-likelihood
        estimation with Laplace smoothing.

        After this call, self.table must be fully populated and every
        conditional distribution must sum to 1.

        Parameters
        ----------
        data : pd.DataFrame
            Full training dataset containing columns for self.variable
            and all variables in self.parents.
        """
        self.table = {}

        if not self.parents:
            counts = data[self.variable].value_counts().to_dict()
            total = sum(counts.values())
            V = len(self.values)

            probs = {}
            for v in self.values:
                probs[v] = (counts.get(v, 0) + 1) / (total + V)

            self.table[()] = probs
            return

        grouped = data.groupby(self.parents)

        for parent_vals, subset in grouped:
            if not isinstance(parent_vals, tuple):
                parent_vals = (parent_vals,)

            counts = subset[self.variable].value_counts().to_dict()
            total = sum(counts.values())
            V = len(self.values)

            probs = {}
            for v in self.values:
                probs[v] = (counts.get(v, 0) + 1) / (total + V)

            self.table[parent_vals] = probs

    def probability(self, value, parent_values: tuple) -> float:
        """
        Return P(variable = value | parents = parent_values).

        Parameters
        ----------
        value
            A value in self.values.
        parent_values : tuple
            Ordered tuple of concrete parent values matching self.parents.
            Pass () for root nodes.
        """
        return self.table[parent_values][value]

    # ------------------------------------------------------------------
    # Provided helper
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (f"CPT(variable={self.variable!r}, "
                f"parents={self.parents}, "
                f"#entries={len(self.table)})")


# ---------------------------------------------------------------------------
# BayesianNetwork
# ---------------------------------------------------------------------------

class BayesianNetwork:
    """
    A Bayesian Network: a DAG (Graph) together with one CPT per node.

    Attributes
    ----------
    graph : Graph
        The structure of the network.
    cpts : dict[str, CPT]
        Maps each node name to its fitted CPT.
    """

    def __init__(self, graph: Graph):
        self.graph: Graph = graph
        self.cpts:  dict[str, CPT] = {}

    # ------------------------------------------------------------------
    # TODO -- implement these methods
    # ------------------------------------------------------------------

    def add_cpt(self, cpt: CPT) -> None:
        """Register a fitted CPT with the network."""
        self.cpts[cpt.variable] = cpt

    def joint_probability(self, assignment: dict) -> float:
        """
        Compute the full joint probability of a complete variable
        assignment using the chain rule:

            P(x1, ..., xn) = prod_i  P(xi | Pa(xi))

        Parameters
        ----------
        assignment : dict
            {variable_name: value} for every node in the network.

        Returns
        -------
        float
            The joint probability in [0, 1].
        """
        prob = 1.0

        for node in self.graph.topological_sort():
            cpt = self.cpts[node]
            parents = self.graph.get_parents(node)

            parent_vals = tuple(assignment[p] for p in parents)
            prob *= cpt.probability(assignment[node], parent_vals)

        return prob

    def sample(self) -> dict:
        """
        Draw one complete sample from the joint distribution using
        prior sampling.

        Process nodes in topological order. For each node, sample a
        value from its conditional distribution given the already-sampled
        parent values.

        Returns
        -------
        dict
            {variable_name: sampled_value} for every node.
        """
        sample = {}

        for node in self.graph.topological_sort():
            cpt = self.cpts[node]
            parents = self.graph.get_parents(node)

            parent_vals = tuple(sample[p] for p in parents)

            probs = cpt.table[parent_vals]
            values = list(probs.keys())
            weights = list(probs.values())

            chosen = random.choices(values, weights=weights)[0]
            sample[node] = chosen

        return sample

    def rejection_sampling(
        self,
        query_var: str,
        evidence: dict,
        n_samples: int = 10_000,
    ) -> dict:
        """
        Estimate P(query_var | evidence) via rejection sampling.

        Draw n_samples full samples; discard those inconsistent with
        evidence; normalise the tally of query_var values among the
        accepted samples.

        Parameters
        ----------
        query_var : str
            Variable whose posterior we want to estimate.
        evidence : dict
            Observed variables and their values,
            e.g. {"returning_user": 1, "discount_seen": 1}.
        n_samples : int
            Total number of samples to draw (default 10 000).

        Returns
        -------
        dict
            Estimated posterior distribution over the values of query_var,
            e.g. {0: 0.31, 1: 0.69}.  Values must sum to 1.

        Raises
        ------
        ValueError
            If no sample was accepted.
        """
        counts = defaultdict(int)
        accepted = 0

        for _ in range(n_samples):
            s = self.sample()

            if all(s[k] == v for k, v in evidence.items()):
                counts[s[query_var]] += 1
                accepted += 1

        if accepted == 0:
            raise ValueError("No samples accepted")

        return {k: v / accepted for k, v in counts.items()}

    # ------------------------------------------------------------------
    # Provided helper
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (f"BayesianNetwork("
                f"nodes={self.graph.nodes}, "
                f"cpts={list(self.cpts.keys())})")


# ---------------------------------------------------------------------------
# Main -- smoke-test (modify freely for your own testing)
# Run this script locally for testing after implementing a section.
# Command:
# python3 student.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    # ------------------------------------------------------------------ #
    # 0. Load data                                                         #
    # ------------------------------------------------------------------ #
    DATA_PATH = "data.csv"
    df = load_csv(DATA_PATH)
    print(f"[data] loaded {len(df)} rows, columns: {list(df.columns)}\n")

    # ------------------------------------------------------------------ #
    # 1. Build graph  (Section 2)                                          #
    #    TODO: construct `graph` to match the DAG in the homework PDF.     #
    # ------------------------------------------------------------------ #
    graph = Graph()
    # --- add your nodes and edges here ---
    nodes = [
    "age", "gender", "device_type",
    "returning_user", "discount_seen",
    "pages_viewed", "ad_clicked",
    "cart_items", "purchase"
    ]

    for n in nodes:
        graph.add_node(n)

    graph.add_edge("age", "pages_viewed")
    graph.add_edge("gender", "pages_viewed")
    graph.add_edge("device_type", "pages_viewed")

    graph.add_edge("pages_viewed", "cart_items")
    graph.add_edge("pages_viewed", "ad_clicked")

    graph.add_edge("returning_user", "ad_clicked")

    graph.add_edge("discount_seen", "purchase")
    graph.add_edge("ad_clicked", "purchase")
    graph.add_edge("pages_viewed", "purchase")
    graph.add_edge("cart_items", "purchase")

    print("[graph]", graph)
    print("[topo ]", graph.topological_sort(), "\n")

    # ------------------------------------------------------------------ #
    # 2. Fit CPTs  (Section 3)                                             #
    # ------------------------------------------------------------------ #
    DOMAINS = {
        "age":            ["<30", "30-50", ">50"],
        "gender":         ["Male", "Female"],
        "device_type":    ["Mobile", "Desktop", "Tablet"],
        "returning_user": [0, 1],
        "discount_seen":  [0, 1],
        "ad_clicked":     [0, 1],
        "pages_viewed":   ["<=3", "4-8", ">=9"],
        "cart_items":     ["0", "1-2", "3-5", ">=6"],
        "purchase":       [0, 1],
    }

    bn = BayesianNetwork(graph)
    for node in graph.topological_sort():
        parents = graph.get_parents(node)
        cpt = CPT(variable=node, parents=parents, values=DOMAINS[node])
        cpt.fit(df)
        bn.add_cpt(cpt)
        print(f"[cpt ] fitted {cpt}")
    print()

    # ------------------------------------------------------------------ #
    # 3. Prior sampling  (Section 4)                                   #
    # ------------------------------------------------------------------ #
    print("[sample] 5 prior samples:")
    for _ in range(5):
        print("  ", bn.sample())
    print()

    # ------------------------------------------------------------------ #
    # 4. Rejection sampling  (Section 5)                                   #
    # ------------------------------------------------------------------ #
    evidence = {"returning_user": 1, "discount_seen": 1}
    posterior = bn.rejection_sampling(
        query_var="purchase",
        evidence=evidence,
        n_samples=20_000,
    )
    print(f"[rejection] P(purchase | {evidence})")
    for val, prob in sorted(posterior.items()):
        print(f"  purchase={val}: {prob:.4f}")

