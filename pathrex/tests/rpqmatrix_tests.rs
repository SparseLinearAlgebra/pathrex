use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::LazyLock;

use pathrex::eval::ResultCount;
use pathrex::formats::mm::MatrixMarket;
use pathrex::graph::{Graph, GraphDecomposition, GraphError, InMemory, InMemoryGraph};
use pathrex::lagraph_sys::{GrB_Index, GrB_Info, GrB_Matrix_extractElement_BOOL};
use pathrex::rpq::rpqmatrix::OptimizationStrategy::{NoOpt, PangHybrid};
use pathrex::rpq::rpqmatrix::eval::RpqMatrixEvaluator;
use pathrex::rpq::rpqmatrix::result::RpqMatrixResult;
use pathrex::rpq::{Endpoint, PathExpr, PreparedRpq, RpqError, RpqEvaluator, RpqQuery};
use pathrex::sparql::parse_rpq;
use pathrex::utils::build_graph;

const GRAPH_DIR: &str = "tests/testdata/mm_graph";
const CASES_DIR: &str = "tests/testdata/cases";
const BASE_IRI: &str = "http://example.org/";

static LA_N_EGG_GRAPH: LazyLock<InMemoryGraph> = LazyLock::new(|| {
    let mm = MatrixMarket::from_dir(GRAPH_DIR).with_base_iri(BASE_IRI);
    Graph::<InMemory>::try_from(mm).expect("Failed to load la-n-egg-rpq graph")
});

fn convert_query_line(line: &str) -> RpqQuery {
    let query_str = line
        .split_once(',')
        .map(|x| x.1)
        .unwrap_or_else(|| panic!("query line has no comma: {line:?}"))
        .trim();

    let sparql = format!("BASE <{BASE_IRI}> SELECT * WHERE {{ {query_str} . }}");

    parse_rpq(&sparql).unwrap_or_else(|e| panic!("failed to parse query {line:?}: {e}"))
}

fn load_queries(case_dir: &Path) -> Vec<RpqQuery> {
    let path = case_dir.join("queries.txt");
    let reader = BufReader::new(
        File::open(&path).unwrap_or_else(|e| panic!("cannot open {}: {e}", path.display())),
    );
    reader
        .lines()
        .map(|l| l.expect("I/O error reading queries.txt"))
        .filter(|l| !l.trim().is_empty())
        .map(|l| convert_query_line(&l))
        .collect()
}

fn load_expected_nnz(case_dir: &Path) -> Vec<u64> {
    let path = case_dir.join("expected.txt");
    let reader = BufReader::new(
        File::open(&path).unwrap_or_else(|e| panic!("cannot open {}: {e}", path.display())),
    );
    reader
        .lines()
        .map(|l| l.expect("I/O error reading expected.txt"))
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            // Format: "<id>;<nnz>;<cost>"
            let mut parts = l.splitn(3, ';');
            let _id = parts.next().expect("missing id field");
            parts
                .next()
                .expect("missing nnz field")
                .parse::<u64>()
                .unwrap_or_else(|e| panic!("bad nnz in {l:?}: {e}"))
        })
        .collect()
}

fn run_la_n_egg_case(case_name: &str) {
    let case_dir = Path::new(CASES_DIR).join(case_name);
    let queries = load_queries(&case_dir);
    let expected = load_expected_nnz(&case_dir);

    assert_eq!(
        queries.len(),
        expected.len(),
        "case '{case_name}': queries.txt and expected.txt have different line counts"
    );

    assert!(!queries.is_empty(), "empty case: {case_name}");
    for strategy in [NoOpt, PangHybrid] {
        let evaluator = RpqMatrixEvaluator::optimized(strategy);
        for (i, (query, expected_nnz)) in queries.iter().zip(&expected).enumerate() {
            let result = evaluator
                .evaluate(query, &*LA_N_EGG_GRAPH)
                .unwrap_or_else(|e| panic!("{case_name} {strategy:?} query #{i}: {query:?}: {e}"));
            assert_eq!(
                result.nnz, *expected_nnz,
                "{case_name} {strategy:?} query #{i}: {query:?}"
            );
        }
    }
}

fn label(s: &str) -> PathExpr {
    PathExpr::Label(s.to_string())
}

fn var(name: &str) -> Endpoint {
    Endpoint::Variable(name.to_string())
}

fn named_ep(s: &str) -> Endpoint {
    Endpoint::Named(s.to_string())
}

fn rq(subject: Endpoint, path: PathExpr, object: Endpoint) -> RpqQuery {
    RpqQuery {
        subject,
        path,
        object,
    }
}

fn matrix_entry_set(result: &RpqMatrixResult, row: GrB_Index, col: GrB_Index) -> bool {
    unsafe {
        let mut x = false;
        let info = GrB_Matrix_extractElement_BOOL(&mut x, result.matrix.inner, row, col);
        match info {
            GrB_Info::GrB_SUCCESS => x,
            GrB_Info::GrB_NO_VALUE => false,
            other => panic!("cannot read ({row}, {col}): {other:?}"),
        }
    }
}

fn assert_query_pairs(graph: &InMemoryGraph, query: &RpqQuery, pairs: &[(&str, &str)]) {
    let targets: std::collections::HashSet<_> = pairs.iter().map(|&(_, to)| to).collect();
    for strategy in [NoOpt, PangHybrid] {
        let result = RpqMatrixEvaluator::optimized(strategy)
            .evaluate(query, graph)
            .unwrap();
        assert_eq!(result.nnz, pairs.len() as u64, "{strategy:?}: {query:?}");
        assert_eq!(
            result.result_count().unwrap(),
            targets.len(),
            "{strategy:?}: {query:?}"
        );
        for &(from, to) in pairs {
            let row = graph.get_node_id(from).unwrap() as GrB_Index;
            let col = graph.get_node_id(to).unwrap() as GrB_Index;
            assert!(
                matrix_entry_set(&result, row, col),
                "{strategy:?}: {query:?}: {from} -> {to}"
            );
        }
    }
}

#[test]
fn directed_plus_requires_a_first_step_at_either_endpoint() {
    let graph = build_graph(&[("a", "b", "p"), ("b", "c", "p"), ("d", "d", "p")]);
    for (subject, object, pairs) in [
        (named_ep("a"), var("y"), &[("a", "b"), ("a", "c")][..]),
        (var("x"), named_ep("c"), &[("a", "c"), ("b", "c")][..]),
        (named_ep("c"), var("y"), &[][..]),
        (var("x"), named_ep("a"), &[][..]),
        (named_ep("d"), var("y"), &[("d", "d")][..]),
        (var("x"), named_ep("d"), &[("d", "d")][..]),
    ] {
        let query = rq(subject, PathExpr::OneOrMore(Box::new(label("p"))), object);
        assert_query_pairs(&graph, &query, pairs);
    }
}

#[test]
fn nested_star_sequence_rewrites_preserve_pairs_and_fixed_endpoints() {
    for edges in [
        vec![("0", "1", "b"), ("1", "2", "a"), ("3", "3", "unused")],
        vec![
            ("0", "1", "b"),
            ("1", "2", "a"),
            ("2", "0", "a"),
            ("1", "1", "b"),
            ("3", "3", "unused"),
        ],
    ] {
        let graph = build_graph(&edges);
        let sequence = PathExpr::Sequence(
            Box::new(PathExpr::ZeroOrMore(Box::new(label("a")))),
            Box::new(PathExpr::ZeroOrMore(Box::new(label("b")))),
        );
        let normalized = PathExpr::ZeroOrMore(Box::new(PathExpr::Alternative(
            Box::new(label("a")),
            Box::new(label("b")),
        )));
        for path in [
            PathExpr::ZeroOrMore(Box::new(sequence.clone())),
            PathExpr::OneOrMore(Box::new(sequence)),
        ] {
            for (subject, object) in [
                (var("x"), var("y")),
                (named_ep("0"), var("y")),
                (var("x"), named_ep("2")),
                (named_ep("0"), named_ep("2")),
                (named_ep("3"), named_ep("3")),
                (named_ep("3"), named_ep("2")),
            ] {
                let query = rq(subject.clone(), path.clone(), object.clone());
                let expected = RpqMatrixEvaluator::unoptimized()
                    .evaluate(&query, &graph)
                    .unwrap();
                let normalized_result = RpqMatrixEvaluator::unoptimized()
                    .evaluate(&rq(subject, normalized.clone(), object), &graph)
                    .unwrap();
                let optimized = RpqMatrixEvaluator::optimized(PangHybrid)
                    .evaluate(&query, &graph)
                    .unwrap();
                for actual in [&normalized_result, &optimized] {
                    assert_eq!(actual.nnz, expected.nnz, "{query:?}");
                    for row in 0..graph.num_nodes() as GrB_Index {
                        for col in 0..graph.num_nodes() as GrB_Index {
                            assert_eq!(
                                matrix_entry_set(actual, row, col),
                                matrix_entry_set(&expected, row, col),
                                "{query:?}, pair ({row}, {col})"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Graph: A --knows--> B --knows--> C
/// Query: ?x <knows> ?y
#[test]
fn test_single_label_variable_variable() {
    let graph = build_graph(&[("A", "B", "knows"), ("B", "C", "knows")]);
    let evaluator = RpqMatrixEvaluator::default();

    let result = evaluator
        .evaluate(&rq(var("x"), label("knows"), var("y")), &graph)
        .expect("evaluate should succeed");

    assert_eq!(result.nnz, 2);
}

/// Graph: A --knows--> B --knows--> C
/// Query: <A> <knows> ?y  → only A→B, nnz=1
#[test]
fn test_single_label_named_source() {
    let graph = build_graph(&[("A", "B", "knows"), ("B", "C", "knows")]);
    let evaluator = RpqMatrixEvaluator::default();

    let result = evaluator
        .evaluate(&rq(named_ep("A"), label("knows"), var("y")), &graph)
        .expect("evaluate should succeed");

    assert_eq!(result.nnz, 1, "only A→B should be in result");
    let a_id = graph.get_node_id("A").expect("A should exist") as GrB_Index;
    let b_id = graph.get_node_id("B").expect("B should exist") as GrB_Index;
    assert!(
        matrix_entry_set(&result, a_id, b_id),
        "B should be reachable from A via 'knows'"
    );
}

#[test]
fn prepared_sequence_matches_direct_evaluation_on_reuse() {
    let graph = build_graph(&[("A", "B", "p"), ("B", "C", "q")]);
    let query = rq(
        var("x"),
        PathExpr::Sequence(Box::new(label("p")), Box::new(label("q"))),
        var("y"),
    );
    let evaluator = RpqMatrixEvaluator::default();
    let direct = evaluator.evaluate(&query, &graph).unwrap();
    assert_eq!(direct.nnz, 1);
    let mut prepared = evaluator.prepare(&query, &graph).unwrap();
    for _ in 0..2 {
        let result = prepared.execute().unwrap();
        assert_eq!(result.nnz, direct.nnz);
        assert!(matrix_entry_set(
            &result,
            graph.get_node_id("A").unwrap() as GrB_Index,
            graph.get_node_id("C").unwrap() as GrB_Index
        ));
    }
}

/// Graph: A --knows--> B --likes--> C
/// Query: <A> <knows>/<likes> ?y  → only A→C, nnz=1
#[test]
fn test_sequence_path_named_source() {
    let graph = build_graph(&[("A", "B", "knows"), ("B", "C", "likes")]);
    let evaluator = RpqMatrixEvaluator::default();

    let path = PathExpr::Sequence(Box::new(label("knows")), Box::new(label("likes")));

    let result = evaluator
        .evaluate(&rq(named_ep("A"), path, var("y")), &graph)
        .expect("evaluate should succeed");

    assert_eq!(result.nnz, 1, "only A→C should be in result");
    let a_id = graph.get_node_id("A").expect("A should exist") as GrB_Index;
    let c_id = graph.get_node_id("C").expect("C should exist") as GrB_Index;
    assert!(
        matrix_entry_set(&result, a_id, c_id),
        "C should be reachable from A via knows/likes"
    );
}

/// Graph: A --knows--> B, A --likes--> C
/// Query: <A> <knows>|<likes> ?y  → A→B and A→C, nnz=2
#[test]
fn test_alternative_path() {
    let graph = build_graph(&[("A", "B", "knows"), ("A", "C", "likes")]);
    let evaluator = RpqMatrixEvaluator::default();

    let path = PathExpr::Alternative(Box::new(label("knows")), Box::new(label("likes")));

    let result = evaluator
        .evaluate(&rq(named_ep("A"), path, var("y")), &graph)
        .expect("evaluate should succeed");

    assert_eq!(result.nnz, 2, "A→B and A→C should be in result");
    let a_id = graph.get_node_id("A").expect("A should exist") as GrB_Index;
    let b_id = graph.get_node_id("B").expect("B should exist") as GrB_Index;
    let c_id = graph.get_node_id("C").expect("C should exist") as GrB_Index;
    assert!(
        matrix_entry_set(&result, a_id, b_id),
        "B should be reachable via knows|likes"
    );
    assert!(
        matrix_entry_set(&result, a_id, c_id),
        "C should be reachable via knows|likes"
    );
}

/// Graph: A --knows--> B --knows--> C
/// Query: <A> <knows>* ?y  → A→A, A→B, A→C, nnz=3
#[test]
fn test_zero_or_more_path() {
    let graph = build_graph(&[("A", "B", "knows"), ("B", "C", "knows")]);
    let evaluator = RpqMatrixEvaluator::default();

    let path = PathExpr::ZeroOrMore(Box::new(label("knows")));

    let result = evaluator
        .evaluate(&rq(named_ep("A"), path, var("y")), &graph)
        .expect("evaluate should succeed");

    assert_eq!(result.nnz, 3, "A, B, C all reachable from A via knows*");
    let a_id = graph.get_node_id("A").expect("A should exist") as GrB_Index;
    let b_id = graph.get_node_id("B").expect("B should exist") as GrB_Index;
    let c_id = graph.get_node_id("C").expect("C should exist") as GrB_Index;

    assert!(
        matrix_entry_set(&result, a_id, a_id),
        "A should be reachable (zero hops)"
    );
    assert!(
        matrix_entry_set(&result, a_id, b_id),
        "B should be reachable (one hop)"
    );
    assert!(
        matrix_entry_set(&result, a_id, c_id),
        "C should be reachable (two hops)"
    );
}

/// Graph: A --knows--> B --knows--> C
/// Query: <A> <knows>+ ?y  → A→B, A→C (not A→A), nnz=2
#[test]
fn test_one_or_more_path() {
    let graph = build_graph(&[("A", "B", "knows"), ("B", "C", "knows")]);
    let evaluator = RpqMatrixEvaluator::default();

    let path = PathExpr::OneOrMore(Box::new(label("knows")));

    let result = evaluator
        .evaluate(&rq(named_ep("A"), path, var("y")), &graph)
        .expect("evaluate should succeed");

    assert_eq!(result.nnz, 2, "B and C reachable from A via knows+");
    let a_id = graph.get_node_id("A").expect("A should exist") as GrB_Index;
    let b_id = graph.get_node_id("B").expect("B should exist") as GrB_Index;
    let c_id = graph.get_node_id("C").expect("C should exist") as GrB_Index;

    assert!(
        !matrix_entry_set(&result, a_id, a_id),
        "A shouldn't be reachable (non-zero length)"
    );
    assert!(
        matrix_entry_set(&result, a_id, b_id),
        "B should be reachable (one hop)"
    );
    assert!(
        matrix_entry_set(&result, a_id, c_id),
        "C should be reachable (two hops)"
    );
}

#[test]
fn test_zero_or_one_unsupported() {
    let graph = build_graph(&[("A", "B", "knows")]);
    let evaluator = RpqMatrixEvaluator::default();

    let path = PathExpr::ZeroOrOne(Box::new(label("knows")));
    let result = evaluator.evaluate(&rq(var("x"), path, var("y")), &graph);

    assert!(
        matches!(result, Err(RpqError::UnsupportedPath(_))),
        "expected UnsupportedPath for ZeroOrOne, got: {result:?}"
    );
}

#[test]
fn test_label_not_found() {
    let graph = build_graph(&[("A", "B", "knows")]);
    let evaluator = RpqMatrixEvaluator::default();

    let result = evaluator.evaluate(&rq(var("x"), label("nonexistent"), var("y")), &graph);

    assert!(
        matches!(result, Err(RpqError::Graph(GraphError::LabelNotFound(ref l))) if l == "nonexistent"),
        "expected LabelNotFound error, got: {result:?}"
    );
}

#[test]
fn test_vertex_not_found() {
    let graph = build_graph(&[("A", "B", "knows")]);
    let evaluator = RpqMatrixEvaluator::default();

    let result = evaluator.evaluate(&rq(named_ep("Z"), label("knows"), var("y")), &graph);

    assert!(
        matches!(result, Err(RpqError::VertexNotFound(ref v)) if v == "Z"),
        "expected VertexNotFound error, got: {result:?}"
    );
}

/// Graph: A --knows--> B, C --knows--> D
/// Query: ?x <knows> <B>  → only A→B, nnz=1
#[test]
fn test_bound_object() {
    let graph = build_graph(&[("A", "B", "knows"), ("C", "D", "knows")]);
    let evaluator = RpqMatrixEvaluator::default();

    let result = evaluator
        .evaluate(&rq(var("x"), label("knows"), named_ep("B")), &graph)
        .expect("bound object should be supported");

    assert_eq!(result.nnz, 1, "only A→B should be in result");
}

/// Graph: A --knows--> B, C --knows--> D
/// Query: <A> <knows> <B>  → nnz=1
#[test]
fn test_bound_subject_and_object() {
    let graph = build_graph(&[("A", "B", "knows"), ("C", "D", "knows")]);
    let evaluator = RpqMatrixEvaluator::default();

    let result = evaluator
        .evaluate(&rq(named_ep("A"), label("knows"), named_ep("B")), &graph)
        .expect("bound subject+object should be supported");

    assert_eq!(result.nnz, 1, "only A→B should be in result");
}

#[test]
fn test_negated_property_set_rejected_by_sparql_conversion() {
    let sparql = "BASE <http://example.org/> SELECT ?x ?y WHERE { ?x !(<knows>) ?y . }";
    let r = pathrex::sparql::parse_rpq(sparql);
    assert!(matches!(r, Err(RpqError::UnsupportedPath(_))));
}

/// Graph: A --knows--> B --knows--> C --knows--> A  (cycle)
/// Query: <A> <knows>* ?y  → all 3 nodes reachable, nnz=3
#[test]
fn test_cycle_graph_star() {
    let graph = build_graph(&[
        ("A", "B", "knows"),
        ("B", "C", "knows"),
        ("C", "A", "knows"),
    ]);
    let evaluator = RpqMatrixEvaluator::default();

    let path = PathExpr::ZeroOrMore(Box::new(label("knows")));

    let result = evaluator
        .evaluate(&rq(named_ep("A"), path, var("y")), &graph)
        .expect("evaluate should succeed");

    assert_eq!(
        result.nnz, 3,
        "all 3 nodes should be reachable from A in a cycle"
    );
    let a_id = graph.get_node_id("A").expect("A should exist") as GrB_Index;
    let targets = {
        let n = graph.num_nodes();
        let mut out = Vec::new();
        for j in 0..n as GrB_Index {
            if matrix_entry_set(&result, a_id, j) {
                out.push(j);
            }
        }
        out
    };
    assert_eq!(
        targets.len(),
        3,
        "all 3 nodes should be reachable from A in a cycle"
    );
}

#[test]
fn test_no_matching_path() {
    let graph = build_graph(&[("A", "B", "knows")]);
    let evaluator = RpqMatrixEvaluator::default();

    let path = PathExpr::Sequence(Box::new(label("knows")), Box::new(label("likes")));

    let result = evaluator.evaluate(&rq(var("x"), path, var("y")), &graph);

    assert!(
        matches!(result, Err(RpqError::Graph(GraphError::LabelNotFound(ref l))) if l == "likes"),
        "expected LabelNotFound for 'likes', got: {result:?}"
    );
}

#[test]
fn test_la_n_egg_any_any() {
    run_la_n_egg_case("any-any");
}

#[test]
fn test_la_n_egg_any_con() {
    run_la_n_egg_case("any-con");
}

#[test]
fn test_la_n_egg_con_any() {
    run_la_n_egg_case("con-any");
}

#[test]
fn pang_hybrid_preserves_fixed_endpoints() {
    let graph = build_graph(&[
        ("A", "B", "p"),
        ("B", "C", "p"),
        ("B", "C", "q"),
        ("A", "D", "q"),
    ]);
    let sequence = PathExpr::Sequence(Box::new(label("p")), Box::new(label("q")));
    let star = PathExpr::ZeroOrMore(Box::new(label("p")));
    assert_query_pairs(
        &graph,
        &rq(named_ep("A"), sequence, var("y")),
        &[("A", "C")],
    );
    assert_query_pairs(
        &graph,
        &rq(named_ep("A"), star.clone(), var("y")),
        &[("A", "A"), ("A", "B"), ("A", "C")],
    );
    assert_query_pairs(
        &graph,
        &rq(var("x"), star, named_ep("C")),
        &[("A", "C"), ("B", "C"), ("C", "C")],
    );
}

#[test]
fn pang_hybrid_preserves_zero_and_multiple_hops_before_a_label() {
    let graph = build_graph(&[
        ("A", "B", "knows"),
        ("B", "C", "knows"),
        ("C", "D", "likes"),
        ("A", "E", "likes"),
    ]);
    let path = PathExpr::Sequence(
        Box::new(PathExpr::ZeroOrMore(Box::new(label("knows")))),
        Box::new(label("likes")),
    );
    assert_query_pairs(
        &graph,
        &rq(named_ep("A"), path, var("y")),
        &[("A", "D"), ("A", "E")],
    );
}

#[test]
fn pang_hybrid_preserves_closure_between_two_labels() {
    let graph = build_graph(&[
        ("A", "B", "knows"),
        ("B", "C", "likes"),
        ("C", "D", "knows"),
    ]);
    let path = PathExpr::Sequence(
        Box::new(PathExpr::Sequence(
            Box::new(label("knows")),
            Box::new(PathExpr::ZeroOrMore(Box::new(label("likes")))),
        )),
        Box::new(label("knows")),
    );
    assert_query_pairs(&graph, &rq(named_ep("A"), path, var("y")), &[("A", "D")]);
}

#[test]
fn pang_hybrid_preserves_both_branches_of_an_alternative() {
    let graph = build_graph(&[
        ("A", "B", "knows"),
        ("B", "C", "likes"),
        ("B", "D", "hates"),
    ]);
    let path = PathExpr::Sequence(
        Box::new(label("knows")),
        Box::new(PathExpr::Alternative(
            Box::new(label("likes")),
            Box::new(label("hates")),
        )),
    );
    assert_query_pairs(
        &graph,
        &rq(named_ep("A"), path, var("y")),
        &[("A", "C"), ("A", "D")],
    );
}

#[test]
fn results_outlive_reuse_plan_and_graph() {
    for path in [
        label("a"),
        PathExpr::OneOrMore(Box::new(label("a"))),
        PathExpr::ZeroOrMore(Box::new(label("a"))),
    ] {
        let (first, row, col) = {
            let graph = build_graph(&[("x", "y", "a"), ("y", "z", "a")]);
            let query = rq(var("s"), path, var("t"));
            let mut plan = RpqMatrixEvaluator::default()
                .prepare(&query, &graph)
                .unwrap();
            let first = plan.execute().unwrap();
            let second = plan.execute().unwrap();
            assert_ne!(first.matrix.inner, second.matrix.inner);
            assert_eq!(first.nnz, second.nnz);
            (
                first,
                graph.get_node_id("x").unwrap() as GrB_Index,
                graph.get_node_id("y").unwrap() as GrB_Index,
            )
        };
        assert!(matrix_entry_set(&first, row, col));
    }
}
