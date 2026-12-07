#[path = "../benches/common/mod.rs"]
mod common;

use arithyra::diagnostics::residual_report;
use arithyra::linalg::{self, Cholesky, Lu};
use arithyra::{Matrix, Tolerance, Vector};
use faer::prelude::*;
use nalgebra::{DMatrix, DVector};
use ndarray::Array2;
use stats_alloc::{INSTRUMENTED_SYSTEM, Region, Stats, StatsAlloc};
use std::alloc::System;
use std::error::Error;

#[global_allocator]
static ALLOCATOR: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

fn measure<T>(operation: impl FnOnce() -> T) -> (T, Stats) {
    let region = Region::new(ALLOCATOR);
    let output = operation();
    (output, region.change())
}

fn matmul(backend: &str, n: usize) -> Result<(Stats, f64, f64), Box<dyn Error>> {
    let (a, b) = common::product_inputs(n);
    let (out, stats) = match backend {
        "arithyra" => measure(|| a.mul(&b).unwrap()),
        "nalgebra" => {
            let a = DMatrix::from_row_slice(n, n, a.as_slice());
            let b = DMatrix::from_row_slice(n, n, b.as_slice());
            let (out, stats) = measure(|| &a * &b);
            (Matrix::from_fn(n, n, |i, j| out[(i, j)])?, stats)
        }
        "faer" => {
            let a = Mat::from_fn(n, n, |i, j| a.get(i, j).unwrap());
            let b = Mat::from_fn(n, n, |i, j| b.get(i, j).unwrap());
            let (out, stats) = measure(|| &a * &b);
            (Matrix::from_fn(n, n, |i, j| out[(i, j)])?, stats)
        }
        "ndarray" => {
            let a = Array2::from_shape_vec((n, n), a.into_vec())?;
            let b = Array2::from_shape_vec((n, n), b.into_vec())?;
            let (out, stats) = measure(|| a.dot(&b));
            (Matrix::from_fn(n, n, |i, j| out[[i, j]])?, stats)
        }
        _ => return Err(format!("unknown benchmark backend {backend}").into()),
    };
    let reference = Matrix::from_fn(n, n, |i, j| {
        let numerator = (0..n)
            .map(|k| {
                i64::from(common::product_integer(i, k, 1))
                    * i64::from(common::product_integer(k, j, 5))
            })
            .sum::<i64>();
        numerator as f64 / (63.0 * 63.0)
    })?;
    let error = reference.sub(&out)?.norm_frobenius()? / reference.norm_frobenius()?;
    Ok((stats, error, 0.0))
}

fn solve(workload: &str, backend: &str, n: usize) -> Result<(Stats, f64, f64), Box<dyn Error>> {
    let m = if workload == "qr" { 2 * n } else { n };
    let (a, b, known) = common::solve_inputs(m, n, workload == "cholesky");
    let tolerance = Tolerance::default();
    let (computed, stats) = match backend {
        "arithyra" => match workload {
            "lu" => measure(|| linalg::solve(&a, &b, tolerance).unwrap()),
            "reused-lu" => {
                let factor = Lu::decompose(&a, tolerance)?;
                measure(|| factor.solve(&b).unwrap())
            }
            "qr" => measure(|| linalg::least_squares(&a, &b, tolerance).unwrap()),
            "cholesky" => measure(|| {
                Cholesky::decompose(&a, tolerance)
                    .unwrap()
                    .solve(&b)
                    .unwrap()
            }),
            _ => return Err(format!("unknown workload {workload}").into()),
        },
        "nalgebra" => {
            let a = DMatrix::from_row_slice(m, n, a.as_slice());
            let b = DVector::from_row_slice(b.as_slice());
            let (out, stats) = match workload {
                "lu" => measure(|| a.clone().lu().solve(&b).unwrap()),
                "reused-lu" => {
                    let factor = a.lu();
                    measure(|| factor.solve(&b).unwrap())
                }
                "cholesky" => measure(|| a.clone().cholesky().unwrap().solve(&b)),
                _ => return Err(format!("unknown nalgebra workload {workload}").into()),
            };
            (Vector::from_slice(out.as_slice())?, stats)
        }
        "faer" => {
            let a = Mat::from_fn(m, n, |i, j| a.get(i, j).unwrap());
            let b = Mat::from_fn(m, 1, |i, _| b.get(i).unwrap());
            let (out, stats) = match workload {
                "lu" => measure(|| a.partial_piv_lu().solve(&b)),
                "reused-lu" => {
                    let factor = a.partial_piv_lu();
                    measure(|| factor.solve(&b))
                }
                "qr" => measure(|| a.col_piv_qr().solve_lstsq(&b)),
                "cholesky" => measure(|| a.llt(faer::Side::Lower).unwrap().solve(&b)),
                _ => return Err(format!("unknown faer workload {workload}").into()),
            };
            (
                Vector::from_vec((0..n).map(|i| out[(i, 0)]).collect())?,
                stats,
            )
        }
        _ => return Err(format!("unknown solve backend {backend}").into()),
    };
    let forward = computed.distance_inf(&known)? / known.norm_inf();
    let backward = residual_report(&a, &computed, &b)?.backward_error_inf;
    Ok((stats, forward, backward))
}

fn main() -> Result<(), Box<dyn Error>> {
    faer::set_global_parallelism(faer::Par::Seq);
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let [workload, backend, size] = arguments.as_slice() else {
        return Err("usage: measure_dense <matmul|lu|reused-lu|qr|cholesky> <arithyra|nalgebra|faer|ndarray> <2..512>".into());
    };
    let size = size.parse::<usize>()?;
    if !(2..=512).contains(&size) {
        return Err("size must be between 2 and 512".into());
    }
    let (stats, error, backward) = if workload == "matmul" {
        matmul(backend, size)?
    } else {
        solve(workload, backend, size)?
    };
    let peak = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            status
                .lines()
                .find(|line| line.starts_with("VmHWM:"))
                .and_then(|line| line.split_whitespace().nth(1))
                .and_then(|value| value.parse::<u64>().ok())
        });
    let peak = peak.map_or_else(|| "NA".to_owned(), |value| value.to_string());
    println!(
        "{workload},{backend},{size},{},{},{},{},{},{peak},{error:.9e},{backward:.9e}",
        stats.allocations,
        stats.reallocations,
        stats.deallocations,
        stats.bytes_allocated,
        stats.bytes_deallocated
    );
    Ok(())
}
