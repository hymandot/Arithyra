mod common;

use arithyra::Tolerance;
use arithyra::linalg::{self, Cholesky, Lu};
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use faer::prelude::*;
use nalgebra::{DMatrix, DVector};
use ndarray::Array2;
use std::hint::black_box;
use std::time::Duration;

fn products(c: &mut Criterion) {
    let mut group = c.benchmark_group("matmul");
    for n in [24, 96, 192] {
        let (a, b) = common::product_inputs(n);
        let na = DMatrix::from_row_slice(n, n, a.as_slice());
        let nb = DMatrix::from_row_slice(n, n, b.as_slice());
        let fa = Mat::from_fn(n, n, |i, j| a.get(i, j).unwrap());
        let fb = Mat::from_fn(n, n, |i, j| b.get(i, j).unwrap());
        let da = Array2::from_shape_vec((n, n), a.as_slice().to_vec()).unwrap();
        let db = Array2::from_shape_vec((n, n), b.as_slice().to_vec()).unwrap();
        group.throughput(Throughput::Elements(2 * (n as u64).pow(3)));
        group.bench_function(BenchmarkId::new("arithyra", n), |x| {
            x.iter(|| black_box(&a).mul(black_box(&b)).unwrap())
        });
        group.bench_function(BenchmarkId::new("nalgebra", n), |x| {
            x.iter(|| black_box(&na) * black_box(&nb))
        });
        group.bench_function(BenchmarkId::new("faer", n), |x| {
            x.iter(|| black_box(&fa) * black_box(&fb))
        });
        group.bench_function(BenchmarkId::new("ndarray", n), |x| {
            x.iter(|| black_box(&da).dot(black_box(&db)))
        });
    }
    group.finish();
}

fn lu(c: &mut Criterion) {
    let tolerance = Tolerance::default();
    let input: Vec<_> = [24, 96, 192]
        .into_iter()
        .map(|n| {
            let (a, b, _) = common::solve_inputs(n, n, false);
            let na = DMatrix::from_row_slice(n, n, a.as_slice());
            let nb = DVector::from_row_slice(b.as_slice());
            let fa = Mat::from_fn(n, n, |i, j| a.get(i, j).unwrap());
            let fb = Mat::from_fn(n, 1, |i, _| b.get(i).unwrap());
            (n, a, b, na, nb, fa, fb)
        })
        .collect();
    let mut group = c.benchmark_group("lu_factor_and_solve");
    group.throughput(Throughput::Elements(1));
    for (n, a, b, na, nb, fa, fb) in &input {
        group.bench_function(BenchmarkId::new("arithyra", n), |x| {
            x.iter(|| linalg::solve(black_box(a), black_box(b), tolerance).unwrap())
        });
        group.bench_function(BenchmarkId::new("nalgebra", n), |x| {
            x.iter(|| black_box(na).clone().lu().solve(black_box(nb)).unwrap())
        });
        group.bench_function(BenchmarkId::new("faer", n), |x| {
            x.iter(|| black_box(fa).partial_piv_lu().solve(black_box(fb)))
        });
    }
    group.finish();
    let mut group = c.benchmark_group("lu_reused_solve");
    group.throughput(Throughput::Elements(1));
    for (n, a, b, na, nb, fa, fb) in &input {
        let arithyra = Lu::decompose(a, tolerance).unwrap();
        let nalgebra = na.clone().lu();
        let faer = fa.partial_piv_lu();
        group.bench_function(BenchmarkId::new("arithyra", n), |x| {
            x.iter(|| black_box(&arithyra).solve(black_box(b)).unwrap())
        });
        group.bench_function(BenchmarkId::new("nalgebra", n), |x| {
            x.iter(|| black_box(&nalgebra).solve(black_box(nb)).unwrap())
        });
        group.bench_function(BenchmarkId::new("faer", n), |x| {
            x.iter(|| black_box(&faer).solve(black_box(fb)))
        });
    }
    group.finish();
}

fn qr_and_cholesky(c: &mut Criterion) {
    let tolerance = Tolerance::default();
    let mut group = c.benchmark_group("pivoted_qr_least_squares");
    group.throughput(Throughput::Elements(1));
    for n in [24, 96] {
        let m = 2 * n;
        let (a, b, _) = common::solve_inputs(m, n, false);
        let fa = Mat::from_fn(m, n, |i, j| a.get(i, j).unwrap());
        let fb = Mat::from_fn(m, 1, |i, _| b.get(i).unwrap());
        group.bench_function(BenchmarkId::new("arithyra", n), |x| {
            x.iter(|| linalg::least_squares(black_box(&a), black_box(&b), tolerance).unwrap())
        });
        group.bench_function(BenchmarkId::new("faer", n), |x| {
            x.iter(|| black_box(&fa).col_piv_qr().solve_lstsq(black_box(&fb)))
        });
    }
    group.finish();
    let mut group = c.benchmark_group("cholesky_factor_and_solve");
    group.throughput(Throughput::Elements(1));
    for n in [24, 96] {
        let (a, b, _) = common::solve_inputs(n, n, true);
        let na = DMatrix::from_row_slice(n, n, a.as_slice());
        let nb = DVector::from_row_slice(b.as_slice());
        let fa = Mat::from_fn(n, n, |i, j| a.get(i, j).unwrap());
        let fb = Mat::from_fn(n, 1, |i, _| b.get(i).unwrap());
        group.bench_function(BenchmarkId::new("arithyra", n), |x| {
            x.iter(|| {
                Cholesky::decompose(black_box(&a), tolerance)
                    .unwrap()
                    .solve(black_box(&b))
                    .unwrap()
            })
        });
        group.bench_function(BenchmarkId::new("nalgebra", n), |x| {
            x.iter(|| {
                black_box(&na)
                    .clone()
                    .cholesky()
                    .unwrap()
                    .solve(black_box(&nb))
            })
        });
        group.bench_function(BenchmarkId::new("faer", n), |x| {
            x.iter(|| {
                black_box(&fa)
                    .llt(faer::Side::Lower)
                    .unwrap()
                    .solve(black_box(&fb))
            })
        });
    }
    group.finish();
}

fn dense(c: &mut Criterion) {
    faer::set_global_parallelism(faer::Par::Seq);
    products(c);
    lu(c);
    qr_and_cholesky(c);
}

criterion_group! {
    name = benchmarks;
    config = Criterion::default()
        .sample_size(20)
        .warm_up_time(Duration::from_millis(300))
        .measurement_time(Duration::from_millis(750));
    targets = dense
}
criterion_main!(benchmarks);
