use mymat::backends::CpuSingleBackend;
use mymat::*;

fn main() {
    println!("MyMat Linear Algebra Library - Basic Usage Example");
    println!("=================================================");

    // Create CPU single-threaded backend
    let backend: CpuSingleBackend = CpuSingleBackend::new();

    // Test 1: Matrix construction and basic operations
    println!("\n1. Matrix Construction and Basic Operations");
    println!("------------------------------------------");

    let matrix_data = vec![
        vec![1.0, 2.0, 3.0],
        vec![4.0, 5.0, 6.0],
        vec![7.0, 8.0, 9.0],
    ];
    let a = backend.from_2d_array(&matrix_data);
    println!("Matrix A:");
    print_matrix(&a);

    let b = backend.identity(3);
    println!("\nIdentity Matrix B:");
    print_matrix(&b);

    let c = backend.add(&a, &b);
    println!("\nA + B:");
    print_matrix(&c);

    // Test 2: Matrix multiplication
    println!("\n2. Matrix Multiplication");
    println!("------------------------");

    let matrix1_data = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
    let matrix2_data = vec![vec![5.0, 6.0], vec![7.0, 8.0]];

    let m1 = backend.from_2d_array(&matrix1_data);
    let m2 = backend.from_2d_array(&matrix2_data);
    let product = backend.mat_mul(&m1, &m2);

    println!("Matrix 1:");
    print_matrix(&m1);
    println!("\nMatrix 2:");
    print_matrix(&m2);
    println!("\nMatrix 1 × Matrix 2:");
    print_matrix(&product);

    // Test 3: Vector operations
    println!("\n3. Vector Operations");
    println!("-------------------");

    let v1 = backend.vector(vec![1.0, 2.0, 3.0]);
    let v2 = backend.vector(vec![4.0, 5.0, 6.0]);

    let dot_product = backend.dot(&v1, &v2);
    println!("Vector 1: {:?}", v1.as_slice());
    println!("Vector 2: {:?}", v2.as_slice());
    println!("Dot product: {}", dot_product);

    let cross_product = backend.cross(&v1, &v2);
    println!("Cross product: {:?}", cross_product.as_slice());

    // Test 4: Matrix decomposition
    println!("\n4. Matrix Decomposition");
    println!("----------------------");

    let _square_matrix_data = vec![vec![4.0, 2.0], vec![2.0, 3.0]];
    let square_matrix = backend.matrix(2, 2, vec![4.0, 2.0, 2.0, 3.0]);
    println!("Square Matrix:");
    print_matrix(&square_matrix);

    let (l, u, _swaps, _perm) = backend.lu_decompose(&square_matrix).unwrap();
    println!("\nLU Decomposition:");
    println!("L matrix:");
    print_matrix(&l);
    println!("U matrix:");
    print_matrix(&u);

    // Test 5: System solving
    println!("\n5. Linear System Solving");
    println!("------------------------");

    let _coeff_matrix_data = vec![vec![2.0, 1.0], vec![1.0, 3.0]];
    let coeff_matrix = backend.matrix(2, 2, vec![2.0, 1.0, 1.0, 3.0]);
    let rhs_vector = backend.vector(vec![5.0, 7.0]);

    println!("Coefficient Matrix A:");
    print_matrix(&coeff_matrix);
    println!("Right-hand side vector b: {:?}", rhs_vector.as_slice());

    let solution = backend.solve(&coeff_matrix, &rhs_vector).unwrap();
    println!("Solution x: {:?}", solution.as_slice());

    // Verify solution
    let verification = backend.mat_vec_mul(&coeff_matrix, &solution);
    println!("Verification A×x: {:?}", verification.as_slice());

    // Test 6: Matrix properties
    println!("\n6. Matrix Properties");
    println!("-------------------");

    let det = backend.determinant(&coeff_matrix);
    println!("Determinant of coefficient matrix: {}", det);

    let is_symmetric = backend.is_symmetric(&coeff_matrix);
    println!("Is coefficient matrix symmetric? {}", is_symmetric);

    let rank = backend.rank(&coeff_matrix);
    println!("Rank of coefficient matrix: {}", rank);

    println!("\n=================================================");
    println!("Example completed successfully!");
}

fn print_matrix(matrix: &Matrix) {
    for i in 0..matrix.rows {
        print!("[");
        for j in 0..matrix.cols {
            print!("{:8.3}", matrix.get(i, j));
            if j < matrix.cols - 1 {
                print!(",");
            }
        }
        println!("]");
    }
}
