#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Compute deterministic 64-bit FNV-1a hex digest.
pub fn fnv1a_64_hex(data: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

/// Canonical deterministic FNV-1a hash of a DAG (sorted nodes and edges).
pub fn dag_hash(nodes: &[String], edges: &[(String, String)]) -> String {
    let mut sorted_nodes: Vec<&str> = nodes.iter().map(String::as_str).collect();
    sorted_nodes.sort_unstable();
    sorted_nodes.dedup();

    let mut sorted_edges: Vec<(&str, &str)> = edges
        .iter()
        .map(|(u, v)| (u.as_str(), v.as_str()))
        .collect();
    sorted_edges.sort_unstable();
    sorted_edges.dedup();

    let mut repr = String::new();
    for n in sorted_nodes {
        repr.push_str("N:");
        repr.push_str(n);
        repr.push('\n');
    }
    for (u, v) in sorted_edges {
        repr.push_str("E:");
        repr.push_str(u);
        repr.push_str("->");
        repr.push_str(v);
        repr.push('\n');
    }
    fnv1a_64_hex(repr.as_bytes())
}

/// Deterministic Kahn topological sort with lexicographical tie-breaking.
pub fn topo_sort(nodes: &[String], edges: &[(String, String)]) -> Result<Vec<String>, String> {
    let mut node_set: BTreeSet<String> = nodes.iter().cloned().collect();
    for (u, v) in edges {
        node_set.insert(u.clone());
        node_set.insert(v.clone());
    }

    let mut in_deg: BTreeMap<String, usize> = node_set.iter().map(|n| (n.clone(), 0)).collect();
    let mut adj: BTreeMap<String, BTreeSet<String>> =
        node_set.iter().map(|n| (n.clone(), BTreeSet::new())).collect();

    for (u, v) in edges {
        if u == v {
            return Err(format!("self-loop detected on node '{u}'"));
        }
        if let Some(children) = adj.get_mut(u) {
            if children.insert(v.clone()) {
                if let Some(deg) = in_deg.get_mut(v) {
                    *deg += 1;
                }
            }
        }
    }

    let mut ready: BTreeSet<String> = in_deg
        .iter()
        .filter_map(|(k, &d)| if d == 0 { Some(k.clone()) } else { None })
        .collect();

    let mut order = Vec::with_capacity(node_set.len());
    while let Some(u) = ready.pop_first() {
        order.push(u.clone());
        if let Some(children) = adj.get(&u) {
            for v in children {
                if let Some(deg) = in_deg.get_mut(v) {
                    *deg -= 1;
                    if *deg == 0 {
                        ready.insert(v.clone());
                    }
                }
            }
        }
    }

    if order.len() != node_set.len() {
        return Err("cycle detected in causal graph".to_string());
    }
    Ok(order)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SurgeryResult {
    pub nodes: Vec<String>,
    pub edges: Vec<(String, String)>,
    pub topo_order: Vec<String>,
    pub dag_hash: String,
}

/// Perform do(X=x) graph surgery: remove all incoming edges to intervened nodes.
pub fn graph_surgery(
    nodes: &[String],
    edges: &[(String, String)],
    intervened: &[String],
) -> Result<SurgeryResult, String> {
    let mut all_nodes: BTreeSet<String> = nodes.iter().cloned().collect();
    for (u, v) in edges {
        all_nodes.insert(u.clone());
        all_nodes.insert(v.clone());
    }
    // Validate original graph is a DAG first.
    let node_vec: Vec<String> = all_nodes.into_iter().collect();
    let _ = topo_sort(&node_vec, edges)?;

    let intervened_set: BTreeSet<&str> = intervened.iter().map(String::as_str).collect();
    let mut surviving: Vec<(String, String)> = edges
        .iter()
        .filter(|(_, v)| !intervened_set.contains(v.as_str()))
        .cloned()
        .collect();
    surviving.sort();
    surviving.dedup();

    let order = topo_sort(&node_vec, &surviving)?;
    let hash = dag_hash(&node_vec, &surviving);

    Ok(SurgeryResult {
        nodes: node_vec,
        edges: surviving,
        topo_order: order,
        dag_hash: hash,
    })
}

/// Exact Bayes-Ball d-separation test on a DAG.
/// Returns true iff `x` and `y` are d-separated given conditioning set `z`.
pub fn is_d_separated(
    nodes: &[String],
    edges: &[(String, String)],
    x: &str,
    y: &str,
    z: &[String],
) -> Result<bool, String> {
    let mut all_nodes: BTreeSet<String> = nodes.iter().cloned().collect();
    for (u, v) in edges {
        all_nodes.insert(u.clone());
        all_nodes.insert(v.clone());
    }
    let node_vec: Vec<String> = all_nodes.iter().cloned().collect();
    let _ = topo_sort(&node_vec, edges)?;

    if !all_nodes.contains(x) {
        return Err(format!("unknown node '{x}'"));
    }
    if !all_nodes.contains(y) {
        return Err(format!("unknown node '{y}'"));
    }
    if x == y {
        return Ok(false);
    }

    let mut parents: BTreeMap<String, BTreeSet<String>> =
        all_nodes.iter().map(|n| (n.clone(), BTreeSet::new())).collect();
    let mut children: BTreeMap<String, BTreeSet<String>> =
        all_nodes.iter().map(|n| (n.clone(), BTreeSet::new())).collect();

    for (u, v) in edges {
        if let Some(c) = children.get_mut(u) {
            c.insert(v.clone());
        }
        if let Some(p) = parents.get_mut(v) {
            p.insert(u.clone());
        }
    }

    let z_set: BTreeSet<String> = z.iter().cloned().collect();

    // Compute ancestors of Z (inclusive of Z).
    let mut ancestors_of_z: BTreeSet<String> = BTreeSet::new();
    let mut q: VecDeque<String> = z_set.iter().cloned().collect();
    while let Some(cur) = q.pop_front() {
        if ancestors_of_z.insert(cur.clone()) {
            if let Some(ps) = parents.get(&cur) {
                for p in ps {
                    if !ancestors_of_z.contains(p) {
                        q.push_back(p.clone());
                    }
                }
            }
        }
    }

    // Bayes-Ball BFS: state = (node, from_child: bool)
    // from_child = true means ball arrived from a child (going up).
    // from_child = false means ball arrived from a parent (going down).
    let mut visited: BTreeSet<(String, bool)> = BTreeSet::new();
    let mut reachable: BTreeSet<String> = BTreeSet::new();
    let mut bfs: VecDeque<(String, bool)> = VecDeque::new();

    bfs.push_back((x.to_string(), true));
    bfs.push_back((x.to_string(), false));

    while let Some((node, from_child)) = bfs.pop_front() {
        if !visited.insert((node.clone(), from_child)) {
            continue;
        }
        reachable.insert(node.clone());
        let in_z = z_set.contains(&node);

        if from_child && !in_z {
            // Arrived from child, node not conditioned: can pass up to parents and down to children.
            if let Some(ps) = parents.get(&node) {
                for p in ps {
                    bfs.push_back((p.clone(), true));
                }
            }
            if let Some(cs) = children.get(&node) {
                for c in cs {
                    bfs.push_back((c.clone(), false));
                }
            }
        } else if !from_child {
            // Arrived from parent (collider or chain/fork):
            if !in_z {
                // Not conditioned: passes down to children.
                if let Some(cs) = children.get(&node) {
                    for c in cs {
                        bfs.push_back((c.clone(), false));
                    }
                }
            }
            if ancestors_of_z.contains(&node) {
                // Node or a descendant is conditioned: collider opens, passes up to parents.
                if let Some(ps) = parents.get(&node) {
                    for p in ps {
                        bfs.push_back((p.clone(), true));
                    }
                }
            }
        }
    }

    Ok(!reachable.contains(y))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &str) -> String {
        v.to_string()
    }

    #[test]
    fn test_topo_sort_deterministic() {
        let nodes = vec![s("B"), s("A"), s("C")];
        let edges = vec![(s("B"), s("C")), (s("A"), s("C"))];
        let order = topo_sort(&nodes, &edges).expect("valid DAG");
        assert_eq!(order, vec!["A", "B", "C"]);
    }

    #[test]
    fn test_topo_sort_rejects_cycle() {
        let nodes = vec![s("A"), s("B")];
        let edges = vec![(s("A"), s("B")), (s("B"), s("A"))];
        assert!(topo_sort(&nodes, &edges).is_err());
    }

    #[test]
    fn test_graph_surgery_removes_incoming_only() {
        let nodes = vec![s("Z"), s("X"), s("Y")];
        let edges = vec![(s("Z"), s("X")), (s("Z"), s("Y")), (s("X"), s("Y"))];
        let res = graph_surgery(&nodes, &edges, &[s("X")]).expect("valid surgery");
        assert_eq!(res.edges, vec![(s("X"), s("Y")), (s("Z"), s("Y"))]);
        assert_eq!(res.dag_hash.len(), 16);
    }

    #[test]
    fn test_d_separation_chain_fork_collider() {
        // Chain: A -> B -> C
        let nodes = vec![s("A"), s("B"), s("C")];
        let chain = vec![(s("A"), s("B")), (s("B"), s("C"))];
        assert!(!is_d_separated(&nodes, &chain, "A", "C", &[]).unwrap());
        assert!(is_d_separated(&nodes, &chain, "A", "C", &[s("B")]).unwrap());

        // Collider: A -> B <- C
        let collider = vec![(s("A"), s("B")), (s("C"), s("B"))];
        assert!(is_d_separated(&nodes, &collider, "A", "C", &[]).unwrap());
        assert!(!is_d_separated(&nodes, &collider, "A", "C", &[s("B")]).unwrap());
    }
}
