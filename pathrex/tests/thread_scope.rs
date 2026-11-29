use pathrex::formats::mm::MatrixMarket;
use pathrex::graph::{Graph, InMemory};
use pathrex::la_ok;
use pathrex::lagraph_sys::{LAGraph_GetNumThreads, LAGraph_SetNumThreads};

// A separate integration-test process isolates the process-wide LAGraph counts.
#[test]
fn matrix_market_load_restores_caller_thread_counts() {
    let load = || Graph::<InMemory>::try_from(MatrixMarket::from_dir("tests/testdata/mm_small"));
    load().unwrap();
    unsafe { la_ok!(LAGraph_SetNumThreads(3, 2)).unwrap() };
    std::thread::scope(|scope| {
        scope.spawn(|| load().unwrap());
        load().unwrap();
    });
    let mut outer = 0;
    let mut inner = 0;
    unsafe { la_ok!(LAGraph_GetNumThreads(&mut outer, &mut inner)).unwrap() };
    assert_eq!((outer, inner), (3, 2));
}
