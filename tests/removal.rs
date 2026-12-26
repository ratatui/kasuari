use kasuari::WeightedRelation::*;
use kasuari::{Constraint, Solver, Strength, Variable};

mod common;

use common::new_values;

#[test]
fn remove_constraint() {
    let (value_of, update_values) = new_values();

    let mut solver = Solver::new();

    let val = Variable::new();

    let constraint: Constraint = val | EQ(Strength::REQUIRED) | 100.0;
    solver.add_constraint(constraint.clone()).unwrap();
    update_values(solver.fetch_changes());

    assert_eq!(value_of(val), 100.0);

    solver.remove_constraint(&constraint).unwrap();
    solver
        .add_constraint(val | EQ(Strength::REQUIRED) | 0.0)
        .unwrap();
    update_values(solver.fetch_changes());

    assert_eq!(value_of(val), 0.0);
}

/// Rounding drops the product of the two small coefficients, which leaves `y` in the solver after
/// its only constraint is removed. The next constraint then used to panic.
#[test]
fn variable_left_behind_by_rounding_does_not_panic() {
    let [x, y] = [(); 2].map(|()| Variable::new());
    let only_use_of_y: Constraint = (x + 1e-6 * y) | EQ(Strength::REQUIRED) | 0.0;
    let mut solver = Solver::new();
    solver.add_constraint(only_use_of_y.clone()).unwrap();
    solver
        .add_constraint((1e-6 * x) | GE(Strength::REQUIRED) | 0.0)
        .unwrap();

    solver.remove_constraint(&only_use_of_y).unwrap();
    solver
        .add_constraint(x | EQ(Strength::REQUIRED) | 100.0)
        .unwrap();

    assert!((solver.get_value(x) - 100.0).abs() < 1e-6);
}
