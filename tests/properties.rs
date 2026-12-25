//! Property tests that solve small random problems.
//!
//! Every rule limits one variable, or the difference between two, by a whole number. That is most
//! of what a layout needs, and it keeps the solver's arithmetic exact, so nothing here needs a
//! tolerance.
//!
//! Several solutions can be equally good, so the tests check that a solution can't be improved
//! instead of expecting particular values.

use std::panic::resume_unwind;
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::time::Duration;
use std::{fmt, thread};

use kasuari::WeightedRelation::GE;
use kasuari::{Constraint, Expression, RelationalOperator, Solver, Strength, Term, Variable};
use proptest::prelude::*;
use proptest::sample::{select, Index};

const NAMES: [&str; 4] = ["a", "b", "c", "d"];

type Values = [f64; NAMES.len()];

/// A constraint as plain data: `coefficients · variables <operator> constant`.
#[derive(Clone)]
struct Rule {
    coefficients: Values,
    operator: RelationalOperator,
    constant: f64,
    strength: Strength,
}

impl Rule {
    fn left_side(&self, values: &Values) -> f64 {
        (0..NAMES.len())
            .map(|i| self.coefficients[i] * values[i])
            .sum()
    }

    /// How far the values are from meeting this rule.
    fn error(&self, values: &Values) -> f64 {
        let difference = self.left_side(values) - self.constant;
        match self.operator {
            RelationalOperator::LessOrEqual => difference.max(0.0),
            RelationalOperator::Equal => difference.abs(),
            RelationalOperator::GreaterOrEqual => (-difference).max(0.0),
        }
    }
}

/// Shown as, for example, `+1a -1b <= 5 (strength 1000)`.
impl fmt::Debug for Rule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (name, coefficient) in NAMES.iter().zip(self.coefficients) {
            if coefficient != 0.0 {
                write!(f, "{coefficient:+}{name} ")?;
            }
        }
        let strength = self.strength.value();
        write!(
            f,
            "{} {} (strength {strength})",
            self.operator, self.constant
        )
    }
}

/// Coefficients for one variable, or for one variable minus another.
fn coefficients() -> impl Strategy<Value = Values> {
    (0..NAMES.len(), prop::option::of(0..NAMES.len())).prop_map(|(plus, minus)| {
        let mut coefficients = [0.0; NAMES.len()];
        coefficients[plus] += 1.0;
        if let Some(minus) = minus {
            coefficients[minus] -= 1.0;
        }
        coefficients
    })
}

/// Coefficients that make the solver divide, which brings rounding errors into its arithmetic.
fn uneven_coefficients() -> impl Strategy<Value = Values> {
    prop::array::uniform((-3..=3).prop_map(f64::from))
}

fn whole_number() -> impl Strategy<Value = f64> {
    (-50..=50).prop_map(f64::from)
}

/// Optional rules can conflict. Required rules all allow `solution`, so they never do.
fn rule(
    solution: Values,
    coefficients: impl Strategy<Value = Values>,
) -> impl Strategy<Value = Rule> {
    let operator = select(vec![
        RelationalOperator::LessOrEqual,
        RelationalOperator::Equal,
        RelationalOperator::GreaterOrEqual,
    ]);
    let strength = select(vec![
        Strength::WEAK,
        Strength::MEDIUM,
        Strength::STRONG,
        Strength::REQUIRED,
    ]);
    (coefficients, operator, whole_number(), strength).prop_map(
        move |(coefficients, operator, constant, strength)| {
            let mut rule = Rule {
                coefficients,
                operator,
                constant,
                strength,
            };
            if strength == Strength::REQUIRED && rule.error(&solution) > 0.0 {
                rule.constant = rule.left_side(&solution);
            }
            rule
        },
    )
}

fn rules<C: Strategy<Value = Values>>(coefficients: fn() -> C) -> impl Strategy<Value = Vec<Rule>> {
    prop::array::uniform(whole_number())
        .prop_flat_map(move |solution| prop::collection::vec(rule(solution, coefficients()), 1..12))
}

struct TestSolver {
    solver: Solver,
    variables: [Variable; NAMES.len()],
    values: Values,
}

impl TestSolver {
    fn new(rules: &[Rule]) -> Result<(Self, Vec<Constraint>), TestCaseError> {
        let mut solver = Solver::new();
        let variables = NAMES.map(|_| Variable::new());
        let mut constraints = Vec::new();
        for rule in rules {
            let terms = (0..NAMES.len())
                .map(|i| Term::new(variables[i], rule.coefficients[i]))
                .collect();
            let expression = Expression::new(terms, -rule.constant);
            let constraint = Constraint::new(expression, rule.operator, rule.strength);
            let added = solver.add_constraint(constraint.clone());
            prop_assert!(added.is_ok(), "adding {rule:?}: {added:?}");
            constraints.push(constraint);
        }
        let values = [0.0; NAMES.len()];
        Ok((
            Self {
                solver,
                variables,
                values,
            },
            constraints,
        ))
    }

    /// Reads the values the way an application does, by applying the latest changes.
    fn values(&mut self) -> Values {
        for (variable, value) in self.solver.fetch_changes() {
            let index = self.variables.iter().position(|v| v == variable);
            self.values[index.unwrap()] = *value;
        }
        self.values
    }
}

/// Checks that the values meet every required rule and are as close as possible to the others.
///
/// For rules of this shape, values that can be improved at all can be improved by moving some of
/// the variables together by one (the total error is an L♮-convex function).
fn check_best(rules: &[Rule], values: Values) -> Result<(), TestCaseError> {
    for rule in rules
        .iter()
        .filter(|rule| rule.strength == Strength::REQUIRED)
    {
        prop_assert_eq!(
            rule.error(&values),
            0.0,
            "{:?} is broken by {:?}",
            rule,
            values
        );
    }
    let total_error = |values: &Values| -> f64 {
        let errors = rules
            .iter()
            .map(|rule| rule.error(values) * rule.strength.value());
        errors.sum()
    };
    for group in 0..1 << NAMES.len() {
        for step in [-1.0, 1.0] {
            let mut moved = values;
            for (i, value) in moved.iter_mut().enumerate() {
                if group & (1 << i) != 0 {
                    *value += step;
                }
            }
            prop_assert!(
                total_error(&values) <= total_error(&moved),
                "{values:?} is worse than {moved:?}"
            );
        }
    }
    Ok(())
}

/// Fails a case that takes too long, because a solver bug can make it pivot forever.
///
/// A stuck thread can't be stopped, so it runs until the test process exits.
fn with_time_limit(
    test: impl FnOnce() -> Result<(), TestCaseError> + Send + 'static,
) -> Result<(), TestCaseError> {
    let (sender, receiver) = channel();
    let thread = thread::spawn(move || sender.send(test()));
    match receiver.recv_timeout(Duration::from_secs(10)) {
        Ok(result) => result,
        Err(RecvTimeoutError::Timeout) => Err(TestCaseError::fail("the solver got stuck")),
        Err(RecvTimeoutError::Disconnected) => resume_unwind(thread.join().unwrap_err()),
    }
}

proptest! {
    #![proptest_config(ProptestConfig {
        failure_persistence: None,
        max_shrink_time: 30_000,
        ..ProptestConfig::default()
    })]

    #[test]
    fn finds_the_best_solution(rules in rules(coefficients)) {
        with_time_limit(move || {
            let (mut test, _) = TestSolver::new(&rules)?;
            check_best(&rules, test.values())
        })?;
    }

    #[test]
    fn removing_a_constraint_removes_its_effect(
        mut rules in rules(coefficients),
        removed in any::<Index>(),
    ) {
        let removed = removed.index(rules.len());
        with_time_limit(move || {
            let (mut test, constraints) = TestSolver::new(&rules)?;
            let result = test.solver.remove_constraint(&constraints[removed]);
            prop_assert!(result.is_ok(), "removing {:?}: {result:?}", rules[removed]);
            rules.remove(removed);
            check_best(&rules, test.values())
        })?;
    }

    /// Each suggestion counts as one more rule, replacing the one before it.
    #[test]
    fn suggested_values_are_followed(
        mut rules in rules(coefficients),
        suggestions in prop::collection::vec(whole_number(), 1..5),
    ) {
        with_time_limit(move || {
            let (mut test, _) = TestSolver::new(&rules)?;
            let a = test.variables[0];
            test.solver.add_edit_variable(a, Strength::STRONG).unwrap();
            for suggestion in suggestions {
                let result = test.solver.suggest_value(a, suggestion);
                prop_assert!(result.is_ok(), "suggesting {suggestion}: {result:?}");
                rules.push(Rule {
                    coefficients: [1.0, 0.0, 0.0, 0.0],
                    operator: RelationalOperator::Equal,
                    constant: suggestion,
                    strength: Strength::STRONG,
                });
                check_best(&rules, test.values())?;
                rules.pop();
            }
            Ok(())
        })?;
    }

    #[test]
    fn the_same_steps_give_the_same_values(
        rules in rules(coefficients),
        suggestion in whole_number(),
        removed in any::<Index>(),
    ) {
        with_time_limit(move || {
            let solve = || {
                let (mut test, constraints) = TestSolver::new(&rules)?;
                let a = test.variables[0];
                test.solver.add_edit_variable(a, Strength::STRONG).unwrap();
                test.solver.suggest_value(a, suggestion).unwrap();
                test.solver.remove_constraint(removed.get(&constraints)).unwrap();
                Ok::<_, TestCaseError>(test.values())
            };
            prop_assert_eq!(solve()?, solve()?);
            Ok(())
        })?;
    }

    #[test]
    fn a_rejected_constraint_has_no_effect(mut rules in rules(coefficients)) {
        with_time_limit(move || {
            rules.push(Rule {
                coefficients: [1.0, 0.0, 0.0, 0.0],
                operator: RelationalOperator::LessOrEqual,
                constant: 100.0,
                strength: Strength::REQUIRED,
            });
            let (mut test, _) = TestSolver::new(&rules)?;
            let a = test.variables[0];
            let result = test.solver.add_constraint(a | GE(Strength::REQUIRED) | 101.0);
            prop_assert!(result.is_err());
            check_best(&rules, test.values())
        })?;
    }

    #[test]
    fn uneven_coefficients_meet_required_rules(
        rules in rules(uneven_coefficients),
        suggestion in whole_number(),
    ) {
        with_time_limit(move || {
            let (mut test, _) = TestSolver::new(&rules)?;
            let a = test.variables[0];
            test.solver.add_edit_variable(a, Strength::STRONG).unwrap();
            let result = test.solver.suggest_value(a, suggestion);
            prop_assert!(result.is_ok(), "suggesting {suggestion}: {result:?}");
            let values = test.values();
            for rule in rules.iter().filter(|rule| rule.strength == Strength::REQUIRED) {
                prop_assert!(rule.error(&values) < 1e-6, "{rule:?} is broken by {values:?}");
            }
            Ok(())
        })?;
    }
}
