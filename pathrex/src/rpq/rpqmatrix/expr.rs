use std::ptr::null_mut;

use egg::{Id, RecExpr};

use super::plan::{LabelMeta, RpqPlan};
use crate::graph::{GraphDecomposition, GraphblasMatrix, MatrixStorage};
use crate::grb_ok;
use crate::lagraph_sys::*;
use crate::rpq::{Endpoint, PathExpr, RpqError, RpqQuery};

fn label_meta<G: GraphDecomposition>(label: &str, graph: &G) -> Result<LabelMeta, RpqError> {
    if let Some(metadata) = graph.get_metadata().and_then(|m| m.matrix(label)) {
        return Ok(LabelMeta {
            name: label.to_owned(),
            nvals: metadata.nvals,
            nonzero_rows: metadata.nonzero_rows,
            nonzero_cols: metadata.nonzero_cols,
        });
    }

    let lg = graph.get_graph(label)?;
    let nvals = lg.nvals()? as usize;
    Ok(LabelMeta {
        name: label.to_owned(),
        nvals,
        nonzero_rows: lg.nonzero_rows()?,
        nonzero_cols: lg.nonzero_cols()?,
    })
}

fn to_expr_aux<G: GraphDecomposition>(
    path: &PathExpr,
    expr: &mut RecExpr<RpqPlan>,
    graph: &G,
) -> Result<Id, RpqError> {
    match path {
        PathExpr::Label(label) => Ok(expr.add(RpqPlan::Label(label_meta(label, graph)?))),

        PathExpr::Sequence(lhs, rhs) => {
            let l = to_expr_aux(lhs, expr, graph)?;
            let r = to_expr_aux(rhs, expr, graph)?;
            Ok(expr.add(RpqPlan::Seq([l, r])))
        }

        PathExpr::Alternative(lhs, rhs) => {
            let l = to_expr_aux(lhs, expr, graph)?;
            let r = to_expr_aux(rhs, expr, graph)?;
            Ok(expr.add(RpqPlan::Alt([l, r])))
        }

        PathExpr::ZeroOrMore(inner) => {
            let i = to_expr_aux(inner, expr, graph)?;
            Ok(expr.add(RpqPlan::Star([i])))
        }

        PathExpr::OneOrMore(inner) => {
            let e = to_expr_aux(inner, expr, graph)?;
            Ok(expr.add(RpqPlan::Plus([e])))
        }

        PathExpr::ZeroOrOne(_) => Err(RpqError::UnsupportedPath(
            "ZeroOrOne (?) is not supported by RPQMatrix".into(),
        )),
    }
}

/// Compile a [`RpqQuery`]  into
/// [`RecExpr<RpqPlan>`].
pub fn query_to_expr<G: GraphDecomposition>(
    query: &RpqQuery,
    graph: &G,
) -> Result<RecExpr<RpqPlan>, RpqError> {
    let mut expr = RecExpr::default();
    let path_root = to_expr_aux(&query.path, &mut expr, graph)?;

    let _root = match (&query.subject, &query.object) {
        (Endpoint::Variable(_), Endpoint::Variable(_)) => path_root,
        (Endpoint::Named(name), Endpoint::Variable(_)) => {
            let diag = expr.add(RpqPlan::NamedVertex(name.clone()));
            expr.add(RpqPlan::Seq([diag, path_root]))
        }
        (Endpoint::Variable(_), Endpoint::Named(name)) => {
            let diag = expr.add(RpqPlan::NamedVertex(name.clone()));
            expr.add(RpqPlan::Seq([path_root, diag]))
        }
        (Endpoint::Named(sub), Endpoint::Named(obj)) => {
            let diag_sub = expr.add(RpqPlan::NamedVertex(sub.clone()));
            let seq1 = expr.add(RpqPlan::Seq([diag_sub, path_root]));
            let diag_obj = expr.add(RpqPlan::NamedVertex(obj.clone()));
            expr.add(RpqPlan::Seq([seq1, diag_obj]))
        }
    };

    Ok(expr)
}

/// Convert a [`RecExpr<RpqPlan>`] into the flat [`RPQMatrixPlan`] array that
/// `LAGraph_RPQMatrix` expects.
///
/// Returns the plan array and a list of owned diagonal matrices that must be
/// freed after evaluation.
pub fn materialize_with_storage<G: GraphDecomposition>(
    expr: &RecExpr<RpqPlan>,
    graph: &G,
    storage: MatrixStorage,
) -> Result<(Vec<RPQMatrixPlan>, Vec<GraphblasMatrix>), RpqError> {
    let null_plan = RPQMatrixPlan {
        op: RPQMatrixOp::RPQ_MATRIX_OP_LABEL,
        lhs: null_mut(),
        rhs: null_mut(),
        mat: null_mut(),
        res_mat: null_mut(),
    };
    // Every intermediate denotes core ∪ (I if nullable). Allocate the possible
    // materialization node up front: children are pointers into this vector.
    let mut plans = vec![null_plan; expr.len() + 1];
    let base = plans.as_mut_ptr();
    let binary = |op, l: Id, r: Id| RPQMatrixPlan {
        op,
        lhs: unsafe { base.add(usize::from(l)) },
        rhs: unsafe { base.add(usize::from(r)) },
        ..null_plan
    };
    let mut nullable = vec![false; expr.len()];
    let mut owned_matrices: Vec<GraphblasMatrix> = Vec::new();
    let n = graph.num_nodes() as GrB_Index;

    for (id, node) in expr.as_ref().iter().enumerate() {
        plans[id] = match node {
            RpqPlan::Label(label) => {
                let lg = graph.get_graph_with_storage(&label.name, storage)?;
                let mat = unsafe { (*lg.inner).A };
                RPQMatrixPlan {
                    op: RPQMatrixOp::RPQ_MATRIX_OP_LABEL,
                    lhs: null_mut(),
                    rhs: null_mut(),
                    mat,
                    res_mat: null_mut(),
                }
            }

            RpqPlan::NamedVertex(name) => {
                let vertex_id = graph
                    .get_node_id(name)
                    .ok_or_else(|| RpqError::VertexNotFound(name.clone()))?
                    as GrB_Index;
                let mut mat: GrB_Matrix = null_mut();
                unsafe {
                    crate::graph::ensure_grb_init()?;
                    grb_ok!(LAGraph_RPQMatrix_label(&mut mat, vertex_id, n, n,))?
                };
                if mat.is_null() {
                    return Err(RpqError::Graph(crate::graph::GraphError::GraphBlas(
                        GrB_Info::GrB_INVALID_VALUE,
                    )));
                }
                owned_matrices.push(GraphblasMatrix::from_raw(mat));
                RPQMatrixPlan {
                    op: RPQMatrixOp::RPQ_MATRIX_OP_LABEL,
                    lhs: null_mut(),
                    rhs: null_mut(),
                    mat,
                    res_mat: null_mut(),
                }
            }

            RpqPlan::Star([child]) | RpqPlan::Plus([child]) => {
                let child = usize::from(*child);
                nullable[id] = matches!(node, RpqPlan::Star(_)) || nullable[child];
                RPQMatrixPlan {
                    op: RPQMatrixOp::RPQ_MATRIX_OP_KLEENE_PLUS,
                    rhs: unsafe { base.add(child) },
                    ..null_plan
                }
            }
            RpqPlan::Seq([l, r]) => {
                use RPQMatrixOp::*;
                let (left_id, right_id) = (nullable[usize::from(*l)], nullable[usize::from(*r)]);
                nullable[id] = left_id && right_id;
                let op = match (left_id, right_id) {
                    (true, true) => RPQ_MATRIX_OP_CONCAT_BOTH_ID,
                    (true, false) => RPQ_MATRIX_OP_CONCAT_LEFT_ID,
                    (false, true) => RPQ_MATRIX_OP_CONCAT_RIGHT_ID,
                    (false, false) => RPQ_MATRIX_OP_CONCAT,
                };
                binary(op, *l, *r)
            }
            RpqPlan::Alt([l, r]) => {
                nullable[id] = nullable[usize::from(*l)] || nullable[usize::from(*r)];
                binary(RPQMatrixOp::RPQ_MATRIX_OP_LOR, *l, *r)
            }
            // Empty steps in the repeated body do not change a closure.
            // Only the seed contributes an implicit full I to the result.
            RpqPlan::LStar([l, r]) => {
                nullable[id] = nullable[usize::from(*r)];
                let op = if nullable[id] {
                    RPQMatrixOp::RPQ_MATRIX_OP_KLEENE_L_SEED_ID
                } else {
                    RPQMatrixOp::RPQ_MATRIX_OP_KLEENE_L
                };
                binary(op, *l, *r)
            }
            RpqPlan::RStar([l, r]) => {
                nullable[id] = nullable[usize::from(*l)];
                let op = if nullable[id] {
                    RPQMatrixOp::RPQ_MATRIX_OP_KLEENE_R_SEED_ID
                } else {
                    RPQMatrixOp::RPQ_MATRIX_OP_KLEENE_R
                };
                binary(op, *l, *r)
            }
        };
    }

    let root = expr.len() - 1;
    if nullable[root] {
        plans[root + 1] = RPQMatrixPlan {
            op: RPQMatrixOp::RPQ_MATRIX_OP_ADD_ID,
            rhs: unsafe { base.add(root) },
            ..null_plan
        };
    } else {
        plans.pop();
    }
    Ok((plans, owned_matrices))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::build_graph;

    #[test]
    fn missing_second_vertex_drops_first_selector() {
        let graph = build_graph(&[("a", "b", "p")]);
        let query = RpqQuery {
            subject: Endpoint::Named("a".into()),
            path: PathExpr::Label("p".into()),
            object: Endpoint::Named("missing".into()),
        };
        let expr = query_to_expr(&query, &graph).unwrap();
        assert!(matches!(
            materialize_with_storage(&expr, &graph, MatrixStorage::Csr),
            Err(RpqError::VertexNotFound(name)) if name == "missing"
        ));
    }

    #[test]
    fn one_or_more_keeps_a_native_plus_node() {
        let graph = build_graph(&[("a", "b", "p")]);
        let query = RpqQuery {
            subject: Endpoint::Variable("x".into()),
            path: PathExpr::OneOrMore(Box::new(PathExpr::Label("p".into()))),
            object: Endpoint::Variable("y".into()),
        };
        let expr = query_to_expr(&query, &graph).unwrap();
        assert_eq!(expr.len(), 2);
        assert!(matches!(expr.as_ref()[1], RpqPlan::Plus([child]) if child == Id::from(0)));
        let (plans, selectors) =
            materialize_with_storage(&expr, &graph, MatrixStorage::Csr).unwrap();
        assert!(selectors.is_empty());
        assert_eq!(plans[1].op, RPQMatrixOp::RPQ_MATRIX_OP_KLEENE_PLUS);
        assert!(plans[1].lhs.is_null());
        assert_eq!(plans[1].rhs.cast_const(), plans.as_ptr());
    }

    #[test]
    fn deferred_identity_preserves_pairs_for_plain_and_fused_products() {
        use super::super::result::PreparedRpqMatrix;
        use crate::eval::PreparedEvaluator;

        // A has a cycle, B a loop. Vertex w is isolated for both labels.
        let graph = build_graph(&[
            ("u", "v", "a"),
            ("v", "u", "a"),
            ("v", "z", "b"),
            ("z", "z", "b"),
            ("w", "w", "unused"),
        ]);
        for storage in [MatrixStorage::Csr, MatrixStorage::Csc] {
            for product in ["plain", "left", "right"] {
                for bound in [false, true] {
                    let mut expr = RecExpr::default();
                    let a = expr.add(RpqPlan::Label(label_meta("a", &graph).unwrap()));
                    let b = expr.add(RpqPlan::Label(label_meta("b", &graph).unwrap()));
                    let a_star = expr.add(RpqPlan::Star([a]));
                    let b_star = expr.add(RpqPlan::Star([b]));
                    let root = expr.add(match product {
                        "left" => RpqPlan::LStar([a, b_star]),
                        "right" => RpqPlan::RStar([a_star, b]),
                        _ => RpqPlan::Seq([a_star, b_star]),
                    });
                    if bound {
                        let z = expr.add(RpqPlan::NamedVertex("z".into()));
                        expr.add(RpqPlan::Seq([root, z]));
                    }
                    let (plans, owned_matrices) =
                        materialize_with_storage(&expr, &graph, storage).unwrap();
                    let added = plans
                        .iter()
                        .filter(|p| p.op == RPQMatrixOp::RPQ_MATRIX_OP_ADD_ID)
                        .count();
                    assert_eq!(added, usize::from(!bound));
                    let mut prepared = PreparedRpqMatrix {
                        plans,
                        _owned_matrices: owned_matrices,
                        storage,
                    };
                    for _ in 0..2 {
                        let result = prepared.execute().unwrap();
                        for x in ["u", "v", "z", "w"] {
                            for y in ["u", "v", "z", "w"] {
                                let expected = (x == y || (matches!(x, "u" | "v") && y != "w"))
                                    && (!bound || y == "z");
                                let mut present = false;
                                let info = unsafe {
                                    GrB_Matrix_extractElement_BOOL(
                                        &mut present,
                                        result.matrix.inner,
                                        graph.get_node_id(x).unwrap() as GrB_Index,
                                        graph.get_node_id(y).unwrap() as GrB_Index,
                                    )
                                };
                                assert!(matches!(
                                    info,
                                    GrB_Info::GrB_SUCCESS | GrB_Info::GrB_NO_VALUE
                                ));
                                assert_eq!(
                                    present && info == GrB_Info::GrB_SUCCESS,
                                    expected,
                                    "{product} bound={bound} ({x},{y})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn labels_without_metadata_use_actual_nonempty_rows_and_columns() {
        let graph = build_graph(&[("a", "b", "p"), ("a", "c", "p"), ("d", "e", "p")]);
        let meta = label_meta("p", &graph).unwrap();
        assert_eq!(meta.nvals, 3);
        assert_eq!(meta.nonzero_rows, 2);
        assert_eq!(meta.nonzero_cols, 3);
    }
}
