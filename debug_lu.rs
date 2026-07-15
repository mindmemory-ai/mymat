use mymat::{Matrix, Vector, CpuSingleBackend};
use mymat::solvers::direct::LUDirectSolver;
use mymat::solvers::interfaces::LinearSystemSolver;

fn main() {
    let backend = CpuSingleBackend::new();
    let solver = LUDirectSolver::new();
    
    // Test matrix from failing test
    let a = backend.from_2d_array(&[
        vec![4.0, 1.0, 2.0],
        vec![1.0, 3.0, 1.0],
        vec![2.0, 1.0, 5.0],
    ]);
    let b = Vector::from_iter(vec![13.0, 9.0, 16.0]);
    
    println!("Matrix A:");
    for i in 0..a.rows {
        for j in 0..a.cols {
            print!("{:.2} ", a.get(i, j));
        }
        println!();
    }
    
    println!("\nVector b: {:?}", b.data);
    
    match solver.solve(&a, &b) {
        Ok(result) => {
            println!("\nSolution: {:?}", result.solution.data);
            println!("Expected: [1.0, 2.0, 3.0]");
            
            // Verify Ax = b
            for i in 0..a.rows {
                let mut sum = 0.0;
                for j in 0..a.cols {
                    sum += a.get(i, j) * result.solution.data[j];
                }
                println!("Ax[{}] = {:.6}, b[{}] = {:.6}", i, sum, i, b.data[i]);
            }
        }
        Err(e) => {
            println!("Error: {:?}", e);
        }
    }
}
