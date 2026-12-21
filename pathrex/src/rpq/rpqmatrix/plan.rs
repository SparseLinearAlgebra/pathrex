use std::{fmt::Display, str::FromStr};

use egg::{Id, define_language, rewrite};

#[derive(Clone, Hash, Ord, Eq, PartialEq, PartialOrd, Debug)]
pub(super) struct LabelMeta {
    pub name: String,
    pub nvals: usize,
    pub nonzero_rows: usize,
    pub nonzero_cols: usize,
}

impl FromStr for LabelMeta {
    type Err = <usize as FromStr>::Err;
    // This is needed for the builtin egg parser. Only used in tests.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(LabelMeta {
            name: "-".to_string(),
            nvals: s.parse()?,
            nonzero_rows: s.parse()?,
            nonzero_cols: s.parse()?,
        })
    }
}

impl Display for LabelMeta {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "({}, {})", self.name, self.nvals)
    }
}

define_language! {
    pub enum RpqPlan {
        Label(LabelMeta),
        NamedVertex(String),
        "/" = Seq([Id; 2]),
        "|" = Alt([Id; 2]),
        "*" = Star([Id; 1]),
        "+" = Plus([Id; 1]),
        "l*" = LStar([Id; 2]),
        "*r" = RStar([Id; 2]),
    }
}

pub(super) fn make_rules() -> Vec<egg::Rewrite<RpqPlan, ()>> {
    vec![
        // A and B may be arbitrary relations. The outer closure is essential:
        // A* B* alone does not allow a B path followed by an A path.
        rewrite!("collapse-starred-sequence-star";
            "(* (/ (* ?a) (* ?b)))" => "(* (| ?a ?b))"),
        rewrite!("collapse-starred-sequence-plus";
            "(+ (/ (* ?a) (* ?b)))" => "(* (| ?a ?b))"),
        rewrite!("block-plus"; "(+ (/ ?a (* ?b)))" => "(/ ?a (* (| ?a ?b)))"),
        // The seed is also reachable after zero blocks.
        rewrite!("block-star-seed"; "(/ (* (/ ?a (* ?b))) ?d)" =>
            "(| ?d (/ ?a (/ (* (| ?a ?b)) ?d)))"),
        rewrite!("star-idempotent"; "(/ (* ?a) (* ?a))" => "(* ?a)"),
        rewrite!("sequence-to-plus"; "(/ ?a (* ?a))" => "(+ ?a)"),
        rewrite!("sequence-to-plus-reversed"; "(/ (* ?a) ?a)" => "(+ ?a)"),
        rewrite!("assoc-sec-1"; "(/ ?a (/ ?b ?c))" => "(/ (/ ?a ?b) ?c)"),
        rewrite!("assoc-sec-2"; "(/ (/ ?a ?b) ?c)" => "(/ ?a (/ ?b ?c))"),
        rewrite!("assoc-alt"; "(| ?a (| ?b ?c))" => "(| (| ?a ?b) ?c)"),
        rewrite!("distribute-1"; "(/ ?a (| ?b ?c))" => "(| (/ ?a ?b) (/ ?a ?c))"),
        rewrite!("distribute-2"; "(/ (| ?a ?b) ?c)" => "(| (/ ?a ?c) (/ ?b ?c))"),
        rewrite!("distribute-3"; "(| (/ ?a ?b) (/ ?a ?c))" => "(/ ?a (| ?b ?c))"),
        rewrite!("distribute-4"; "(| (/ ?a ?c) (/ ?b ?c))" => "(/ (| ?a ?b) ?c)"),
        rewrite!("build-lstar"; "(/ (* ?a) ?b)" => "(l* ?a ?b)"),
        rewrite!("build-rstar"; "(/ ?a (* ?b))" => "(*r ?a ?b)"),
        // B+ takes one mandatory B step before the seeded closure.
        rewrite!("build-lstar-from-plus"; "(/ (+ ?b) ?t)" => "(l* ?b (/ ?b ?t))"),
        rewrite!("build-rstar-from-plus"; "(/ ?s (+ ?b))" => "(*r (/ ?s ?b) ?b)"),
    ]
}
