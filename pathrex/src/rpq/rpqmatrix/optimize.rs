use egg::{EGraph, Extractor, Id, Language, RecExpr, Runner};
use std::sync::LazyLock;

use super::cost::PangHybridCostFn;
use super::plan::{RpqPlan, make_rules};
use crate::{graph::GraphDecomposition, rpq::RpqError};

static RULES: LazyLock<Vec<egg::Rewrite<RpqPlan, ()>>> = LazyLock::new(make_rules);

#[derive(Clone, Copy, Debug)]
pub enum OptimizationStrategy {
    NoOpt,
    PangHybrid,
    RandomOpt, // TODO: should be same as random from la-n-egg-rpq: https://github.com/SparseLinearAlgebra/la-n-egg-rpq/blob/main/src/main.rs#L75
    Simple,    // TODO
    Wander,    // TODO
}

/// Common interface for selecting an expression before plan materialization.
///
/// Graph access stays generic; no dynamic dispatch is required.
pub(super) trait RpqOptimizer {
    fn optimize<G: GraphDecomposition>(
        &self,
        expr: RecExpr<RpqPlan>,
        graph: &G,
    ) -> Result<RecExpr<RpqPlan>, RpqError>;
}

/// E-graph optimization strategies.
pub(super) struct EGraphOptimizer {
    strategy: OptimizationStrategy,
}

impl EGraphOptimizer {
    pub(super) fn new(strategy: OptimizationStrategy) -> Self {
        Self { strategy }
    }

    fn runner(expr: &RecExpr<RpqPlan>) -> Runner<RpqPlan, ()> {
        let mut runner = Runner::default().with_explanations_disabled();
        let mut ids = Vec::with_capacity(expr.len());
        // Fold A | AB* in either order while interning the input bottom-up.
        // Unioning the two classes during saturation creates cyclic matches.
        for node in expr {
            let node = node.clone().map_children(|id| ids[usize::from(id)]);
            let graph = &mut runner.egraph;
            let id = match node {
                RpqPlan::Alt([a, b]) if extends_with_star(graph, a, b) => b,
                RpqPlan::Alt([a, b]) if extends_with_star(graph, b, a) => a,
                _ => graph.add(node),
            };
            ids.push(id);
        }
        runner.roots.push(ids[usize::from(expr.root())]);
        runner.run(&*RULES)
    }

    fn extract_with<C: egg::CostFunction<RpqPlan>>(
        expr: &RecExpr<RpqPlan>,
        cost: C,
    ) -> RecExpr<RpqPlan> {
        let runner = Self::runner(expr);
        Extractor::new(&runner.egraph, cost)
            .find_best(runner.roots[0])
            .1
    }

    fn optimize_expr_pang_hybrid(&self, expr: RecExpr<RpqPlan>, n: usize) -> RecExpr<RpqPlan> {
        Self::extract_with(&expr, PangHybridCostFn::new(n as f64))
    }
}

// Before saturation each interned class contains exactly one syntax node.
fn extends_with_star(graph: &EGraph<RpqPlan, ()>, prefix: Id, sequence: Id) -> bool {
    matches!(graph[sequence].nodes.as_slice(), [RpqPlan::Seq([first, suffix])]
        if *first == prefix && matches!(graph[*suffix].nodes.as_slice(), [RpqPlan::Star(_)]))
}

impl RpqOptimizer for EGraphOptimizer {
    fn optimize<G: GraphDecomposition>(
        &self,
        expr: RecExpr<RpqPlan>,
        graph: &G,
    ) -> Result<RecExpr<RpqPlan>, RpqError> {
        match self.strategy {
            OptimizationStrategy::NoOpt => Ok(expr),
            OptimizationStrategy::PangHybrid => {
                Ok(self.optimize_expr_pang_hybrid(expr, graph.num_nodes()))
            }
            OptimizationStrategy::RandomOpt
            | OptimizationStrategy::Simple
            | OptimizationStrategy::Wander => Err(RpqError::UnsupportedPath(format!(
                "optimizer {:?} is not implemented",
                self.strategy
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn directed_closure_must_not_select_its_own_class_as_seed() {
        use super::super::plan::LabelMeta;
        let mut expr: RecExpr<RpqPlan> = "(/ x (/ (+ (/ (* c) (/ a a))) (/ b (/ (+ b) (* b)))))"
            .parse()
            .unwrap();
        for node in expr.as_mut() {
            if let RpqPlan::NamedVertex(name) = node {
                let (nvals, nonzero_rows, nonzero_cols) = match name.as_str() {
                    "a" => (3, 3, 1),
                    "b" => (3, 2, 3),
                    "c" => (1, 1, 1),
                    _ => continue,
                };
                *node = RpqPlan::Label(LabelMeta {
                    name: name.clone(),
                    nvals,
                    nonzero_rows,
                    nonzero_cols,
                });
            }
        }
        let runner = EGraphOptimizer::runner(&expr);
        let extractor = Extractor::new(&runner.egraph, PangHybridCostFn::new(6.0));
        // Inspect the chosen edges before building the RecExpr. A regression
        // would otherwise hang inside find_best.
        let mut pending = runner.roots.clone();
        let mut seen = std::collections::HashSet::new();
        while let Some(id) = pending.pop() {
            let id = runner.egraph.find(id);
            if seen.insert(id) {
                for &child in extractor.find_best_node(id).children() {
                    let child = runner.egraph.find(child);
                    assert!(extractor.find_best_cost(child) < extractor.find_best_cost(id));
                    pending.push(child);
                }
            }
        }
    }

    #[test]
    fn kleene_rewrites_expose_the_alternative_plans() {
        for (input, alternative) in [
            ("(+ (/ 1 (* 2)))", "(/ 1 (* (| 1 2)))"),
            (
                "(/ (* (/ 1 (* 2))) dst)",
                "(| dst (/ 1 (/ (* (| 1 2)) dst)))",
            ),
            ("(/ (* 1) (* 1))", "(* 1)"),
            ("(/ 1 (* 1))", "(+ 1)"),
            ("(/ (* 1) 1)", "(+ 1)"),
            ("(/ src (+ 1))", "(*r (/ src 1) 1)"),
            ("(/ (+ 1) dst)", "(l* 1 (/ 1 dst))"),
        ] {
            let runner = EGraphOptimizer::runner(&input.parse().unwrap());
            let id = runner
                .egraph
                .lookup_expr(&alternative.parse().unwrap())
                .unwrap();
            assert_eq!(
                runner.egraph.find(id),
                runner.egraph.find(runner.roots[0]),
                "{input}"
            );
        }
    }

    #[test]
    fn absorption_folds_nested_unions_before_saturation() {
        for (input, simplified) in [
            ("(| 1 (/ 1 (* 2)))", "(/ 1 (* 2))"),
            ("(| (/ 1 (* 2)) 1)", "(/ 1 (* 2))"),
            (
                "(| (| (/ 1 (* 2)) 1) (/ (| 1 (/ 1 (* 2))) (* 3)))",
                "(/ (/ 1 (* 2)) (* 3))",
            ),
        ] {
            let simplified = simplified.parse().unwrap();
            let runner = EGraphOptimizer::runner(&input.parse().unwrap());
            assert!(matches!(
                runner.stop_reason,
                Some(egg::StopReason::Saturated)
            ));
            let id = runner.egraph.lookup_expr(&simplified).unwrap();
            assert_eq!(runner.egraph.find(id), runner.egraph.find(runner.roots[0]));
            assert_eq!(
                runner.egraph.total_size(),
                EGraphOptimizer::runner(&simplified).egraph.total_size()
            );
        }
        for input in ["(| 3 (/ 1 (* 2)))", "(| 1 (/ 1 (+ 2)))"] {
            let expr = input.parse().unwrap();
            let runner = EGraphOptimizer::runner(&expr);
            let id = runner.egraph.lookup_expr(&expr).unwrap();
            assert_eq!(runner.egraph.find(id), runner.egraph.find(runner.roots[0]));
        }
    }

    #[test]
    fn shared_rules_expose_collapsed_closures_in_all_endpoint_contexts() {
        let star = "(* (/ (* 1) (* 2)))";
        let plus = "(+ (/ (* 1) (* 2)))";
        for body in [star, plus] {
            for (source, target) in [
                (body.to_string(), "(* (| 1 2))".to_string()),
                (format!("(/ {body} dst)"), "(/ (* (| 1 2)) dst)".into()),
                (format!("(/ src {body})"), "(/ src (* (| 1 2)))".into()),
                (
                    format!("(/ (/ src {body}) dst)"),
                    "(/ (/ src (* (| 1 2))) dst)".into(),
                ),
            ] {
                let expr = source.parse().unwrap();
                let runner = EGraphOptimizer::runner(&expr);
                assert!(
                    matches!(runner.stop_reason, Some(egg::StopReason::Saturated)),
                    "{source}: {:?}",
                    runner.stop_reason
                );
                assert!(runner.egraph.total_size() < 100, "{source}");
                let target: RecExpr<RpqPlan> = target.parse().unwrap();
                let target_id = runner
                    .egraph
                    .lookup_expr(&target)
                    .unwrap_or_else(|| panic!("collapsed candidate missing for {source}"));
                assert_eq!(
                    runner.egraph.find(runner.roots[0]),
                    runner.egraph.find(target_id),
                    "{source}"
                );
                eprintln!(
                    "{source}: {} nodes, {:?}",
                    runner.egraph.total_size(),
                    runner.stop_reason
                );
            }
        }
    }

    #[test]
    fn shared_rules_do_not_collapse_a_sequence_without_outer_closure() {
        let expr = "(/ (* 1) (* 2))".parse().unwrap();
        let runner = EGraphOptimizer::runner(&expr);
        let forbidden: RecExpr<RpqPlan> = "(* (| 1 2))".parse().unwrap();
        if let Some(id) = runner.egraph.lookup_expr(&forbidden) {
            assert_ne!(runner.egraph.find(runner.roots[0]), runner.egraph.find(id));
        }
    }

    #[test]
    fn no_opt_preserves_the_input_expression() {
        let graph = crate::utils::build_graph(&[("a", "b", "p")]);
        let expr: RecExpr<RpqPlan> = "(/ 1 2)".parse().unwrap();
        let optimizer = EGraphOptimizer::new(OptimizationStrategy::NoOpt);
        assert_eq!(optimizer.optimize(expr.clone(), &graph).unwrap(), expr);
    }

    #[test]
    fn unimplemented_strategies_return_the_existing_error() {
        let graph = crate::utils::build_graph(&[("a", "b", "p")]);
        let expr: RecExpr<RpqPlan> = "1".parse().unwrap();
        for strategy in [
            OptimizationStrategy::RandomOpt,
            OptimizationStrategy::Simple,
            OptimizationStrategy::Wander,
        ] {
            let optimizer = EGraphOptimizer::new(strategy);
            let error = optimizer.optimize(expr.clone(), &graph).unwrap_err();
            assert!(matches!(error, RpqError::UnsupportedPath(message)
                if message == format!("optimizer {strategy:?} is not implemented")));
        }
    }
}
