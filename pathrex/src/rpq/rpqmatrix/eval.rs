use super::expr::{materialize_with_storage, query_to_expr};
use super::optimize::{EGraphOptimizer, OptimizationStrategy, RpqOptimizer};
use super::result::{PreparedRpqMatrix, RpqMatrixResult};
use crate::eval::Evaluator;
use crate::graph::{GraphDecomposition, MatrixStorage, set_global_matrix_storage_hint};
use crate::rpq::{Endpoint, RpqError, RpqQuery};
use std::sync::Arc;

/// RPQ evaluator backed by `LAGraph_RPQMatrix`.
#[derive(Clone)]
pub struct RpqMatrixEvaluator {
    optimizer: Arc<EGraphOptimizer>,
}

impl RpqMatrixEvaluator {
    pub fn unoptimized() -> Self {
        Self::optimized(OptimizationStrategy::NoOpt)
    }
    pub fn optimized(opt: OptimizationStrategy) -> Self {
        RpqMatrixEvaluator {
            optimizer: Arc::new(EGraphOptimizer::new(opt)),
        }
    }
}

impl Default for RpqMatrixEvaluator {
    fn default() -> Self {
        RpqMatrixEvaluator::unoptimized()
    }
}

fn storage_for_query(query: &RpqQuery) -> MatrixStorage {
    match (&query.subject, &query.object) {
        (Endpoint::Variable(_), Endpoint::Named(_)) => MatrixStorage::Csc,
        _ => MatrixStorage::Csr,
    }
}

impl Evaluator for RpqMatrixEvaluator {
    type Query = RpqQuery;
    type Result = RpqMatrixResult;
    type Error = RpqError;
    type Prepared = PreparedRpqMatrix;

    fn prepare<G: GraphDecomposition>(
        &self,
        query: &RpqQuery,
        graph: &G,
    ) -> Result<PreparedRpqMatrix, RpqError> {
        let storage = storage_for_query(query);
        set_global_matrix_storage_hint(storage)?;

        let expr = query_to_expr(query, graph)?;
        let expr = self.optimizer.optimize(expr, graph)?;

        let (plans, owned_matrices) = materialize_with_storage(&expr, graph, storage)?;

        Ok(PreparedRpqMatrix {
            plans,
            _owned_matrices: owned_matrices,
            storage,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rpq::{Endpoint, PathExpr, RpqQuery};
    use crate::utils::build_graph;

    #[test]
    fn pang_hybrid_prepares_directed_plus_for_bound_endpoints() {
        use crate::lagraph_sys::RPQMatrixOp::{RPQ_MATRIX_OP_KLEENE_L, RPQ_MATRIX_OP_KLEENE_R};
        use Endpoint::{Named, Variable};

        let graph = build_graph(&[("a", "b", "p"), ("b", "c", "p"), ("d", "d", "p")]);
        let evaluator = RpqMatrixEvaluator::optimized(OptimizationStrategy::PangHybrid);
        for (subject, object, storage, op) in [
            (
                Named("a".into()),
                Variable("y".into()),
                MatrixStorage::Csr,
                RPQ_MATRIX_OP_KLEENE_R,
            ),
            (
                Variable("x".into()),
                Named("c".into()),
                MatrixStorage::Csc,
                RPQ_MATRIX_OP_KLEENE_L,
            ),
        ] {
            let query = RpqQuery {
                subject,
                path: PathExpr::OneOrMore(Box::new(PathExpr::Label("p".into()))),
                object,
            };
            let prepared = evaluator.prepare(&query, &graph).unwrap();
            assert_eq!(prepared.storage, storage);
            assert_eq!(prepared.plans.last().unwrap().op, op);
        }
    }

    #[test]
    fn evaluate_named_subject_no_match_nnz() {
        // Graph: A --p--> B
        // Query: <C> p ?y  -> C has no outgoing p edges, nnz=0
        let graph = build_graph(&[("A", "B", "p"), ("C", "D", "q")]);
        let q = RpqQuery {
            subject: Endpoint::Named("C".into()),
            path: PathExpr::Label("p".into()),
            object: Endpoint::Variable("y".into()),
        };
        let result = RpqMatrixEvaluator::default()
            .evaluate(&q, &graph)
            .expect("evaluate");
        assert_eq!(result.nnz, 0, "C has no outgoing p edges");
    }
}
