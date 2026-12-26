//! The Cassowary solver, and how it avoids pivoting forever.
//!
//! The solver keeps its constraints as rows, and an objective: the total penalty for constraints
//! that aren't met. It lowers the objective one [pivot] at a time, using the [simplex algorithm].
//! Each pivot makes two choices:
//!
//! - The *entering* symbol is the one to increase. It must have a negative coefficient in the
//!   objective, so that increasing it lowers the objective.
//! - The *leaving* symbol is the one that reaches zero first, and so limits the increase.
//!
//! There are often several candidates for each. These choices decide how many pivots it takes to
//! reach the minimum, whether it gets there at all, and how large the rounding errors become.
//!
//! # Cycling
//!
//! Sometimes the entering symbol has no room to increase, so the pivot leaves the objective
//! unchanged. A series of those can lead back to an earlier state and repeat forever, which is
//! called [cycling].
//!
//! Taking the first candidate found would leave the choice to the order of a `HashMap`, which
//! changes from run to run. The same constraints could then solve on one run and hang on the next,
//! or give different values when several solutions are equally good. Every choice
//! therefore has a fixed order, with the symbol id as the last resort.
//!
//! # Two rules
//!
//! *Dantzig's rule* takes the entering symbol with the most negative coefficient, which lowers the
//! objective fastest for each unit of increase. It usually needs few pivots, but it can cycle.
//! [Cycling problems in linear programming] describes it, with examples that cycle.
//!
//! [*Bland's rule*] takes the lowest symbol id for both choices. It is proven never to cycle, but
//! it ignores how much each pivot helps, so it can need thousands of them. For a ratatui layout of
//! 29 `Min(12)` segments with `Flex::SpaceEvenly`, it took 9,646 pivots where Dantzig's rule took
//! 33.
//!
//! [`Solver::optimize`] starts with Dantzig's rule, and switches to Bland's rule after
//! [`PivotRule::MAX_DANTZIG_PIVOTS_PER_ROW`]. Detecting a cycle directly would mean remembering
//! every earlier state, so the pivot count stands in for it. Switching isn't an error: the solver
//! keeps its progress and carries on from the same state. If there was no cycle, it only costs
//! time.
//!
//! # Giving up
//!
//! The proof for Bland's rule assumes exact arithmetic. The solver uses floating point, where
//! rounding can hide a tie or create one, so here the rule makes cycles unlikely, not impossible.
//! [`Solver::dual_optimize`], which runs after a value is suggested, always uses the equivalent of
//! Bland's rule: the lowest id among the rows to fix, and among tied entering symbols.
//!
//! Both loops therefore return an error after [`MAX_PIVOTS_PER_ROW`], because an error is better
//! than a hang. The solver is then part way through a change and shouldn't be used again. The limit
//! counts pivots, not cycles, so it also stops a solver that never repeats a state. It grows with
//! the number of rows because the number of pivots needed does too.
//!
//! # Rounding errors
//!
//! Values that should be zero often end up slightly above or below it. Treating those as real
//! causes two problems.
//!
//! The first is in the objective. Strengths go up to about 1e9, so a coefficient that should be
//! zero can be around -1e-8. That looks like a way to improve a solution that is already the best,
//! and there may be no row to limit it. The objective is a sum of penalties, so it can't decrease
//! forever. A coefficient that says it can must be a rounding error, so the solver removes it.
//!
//! The second is in the choice of leaving symbol. The pivot divides by the coefficient in that
//! symbol's row, so a small one magnifies the rounding errors in every row. Rounding errors also
//! separate rows that should tie, so a small coefficient can win by accident. Some large ratatui
//! layouts then took thousands of pivots, or gave segments the wrong size.
//!
//! With Dantzig's rule, the solver uses the *Harris ratio test*, from [Pivot selection methods of
//! the Devex LP code]. It lets every constant be wrong by a small slack, and takes the largest
//! coefficient of all the rows that could then be the limit. With Bland's rule it can't, because
//! that only avoids cycles if ties go to the lowest id.
//!
//! The trade-off is that a solver whose values are already badly rounded, for example from
//! coefficients that range from 1e-6 to 60,000, can return a wrong answer instead of an error.
//!
//! The solver also drops coefficients that are nearly zero. When coefficients differ a lot in size,
//! that can drop a real one, such as the product of two coefficients of 1e-6. Removing a constraint
//! may then leave behind a variable that nothing uses any more, so [`Solver::forget_variable`]
//! clears it from every row.
//!
//! [pivot]: https://en.wikipedia.org/wiki/Simplex_algorithm#Pivot_operations
//! [simplex algorithm]: https://en.wikipedia.org/wiki/Simplex_algorithm
//! [cycling]: https://en.wikipedia.org/wiki/Simplex_algorithm#Degeneracy:_stalling_and_cycling
//! [*Bland's rule*]: https://en.wikipedia.org/wiki/Bland%27s_rule
//! [Cycling problems in linear programming]: https://arxiv.org/abs/2101.01805
//! [Pivot selection methods of the Devex LP code]: https://doi.org/10.1007/BF01580108

use alloc::boxed::Box;
use alloc::vec::Vec;

use hashbrown::hash_map::Entry;
use hashbrown::{HashMap, HashSet};

use crate::constraint::Constraint;
use crate::row::{near_zero, Row, Symbol, SymbolKind};
use crate::strength::Strength;
use crate::{
    AddConstraintError, AddEditVariableError, Expression, RelationalOperator,
    RemoveConstraintError, RemoveEditVariableError, SuggestValueError, Term, Variable,
};

/// The solver couldn't finish a change, usually because of rounding errors.
///
/// The solver may be part way through the change, so don't use it again. See [Numbers of very
/// different sizes](crate#numbers-of-very-different-sizes) for how this happens and how to avoid it.
#[derive(Debug, Copy, Clone, thiserror::Error)]
#[error("The solver entered an invalid state. If this occurs please report the issue.")]
pub enum InternalSolverError {
    /// The solver ran out of pivots before it found the best solution.
    ///
    /// The name is from when this meant the objective could decrease forever, which only rounding
    /// errors can cause. Adding a better named variant would be a breaking change.
    #[error("Gave up before finding the best solution.")]
    ObjectiveUnbounded,
    /// No solution was found after a suggested value changed, or the solver ran out of pivots.
    #[error("Dual optimize failed.")]
    DualOptimizeFailed,
    #[error("Failed to find leaving row.")]
    FailedToFindLeavingRow,
    #[error("Edit constraint not in system")]
    EditConstraintNotInSystem,
}

#[derive(Copy, Clone)]
struct Tag {
    marker: Symbol,
    other: Symbol,
}

#[derive(Copy, Clone)]
enum OptimizeTarget {
    Objective,
    Artificial,
}

/// How many pivots per row the solver may make before it gives up and returns an error.
///
/// This is far more than any problem that finished in testing, where the most was 18. See
/// [Giving up](self#giving-up).
const MAX_PIVOTS_PER_ROW: usize = 50;

/// How `optimize` chooses the entering symbol, and breaks ties for the leaving symbol.
///
/// Ties for the entering symbol go to the lowest id. See [Two rules](self#two-rules) for why there
/// are two.
#[derive(Debug, Copy, Clone, PartialEq)]
enum PivotRule {
    /// Choose the symbol with the most negative coefficient. Fast, but can cycle.
    ///
    /// Ties for the leaving symbol, allowing for rounding, go to the largest coefficient.
    Dantzig,
    /// Choose the symbol with the lowest id. Slow, but only cycles because of rounding errors.
    ///
    /// Ties for the leaving symbol must also go to the lowest id, or it can cycle anyway.
    Bland,
}

impl PivotRule {
    /// Random ratatui layouts of 3 to 60 segments needed at most 0.43 pivots per row, so 5 leaves
    /// plenty of room but still ends a cycle quickly.
    const MAX_DANTZIG_PIVOTS_PER_ROW: usize = 5;

    /// The rule to use after this many pivots, or `None` if it is time to give up.
    fn after(pivots: usize, rows: usize) -> Option<Self> {
        match pivots / rows.max(1) {
            0..Self::MAX_DANTZIG_PIVOTS_PER_ROW => Some(Self::Dantzig),
            Self::MAX_DANTZIG_PIVOTS_PER_ROW..MAX_PIVOTS_PER_ROW => Some(Self::Bland),
            _ => None,
        }
    }
}

#[derive(Clone)]
struct EditInfo {
    tag: Tag,
    constraint: Constraint,
    constant: f64,
}

/// A constraint solver using the Cassowary algorithm. For proper usage please see the top level
/// crate documentation.
///
/// Results can be wrong if the coefficients differ a lot in size. See [Numbers of very different
/// sizes](crate#numbers-of-very-different-sizes).
pub struct Solver {
    constraints: HashMap<Constraint, Tag>,
    var_data: HashMap<Variable, (f64, Symbol, usize)>,
    var_for_symbol: HashMap<Symbol, Variable>,
    public_changes: Vec<(Variable, f64)>,
    changed: HashSet<Variable>,
    should_clear_changes: bool,
    rows: HashMap<Symbol, Box<Row>>,
    edits: HashMap<Variable, EditInfo>,
    infeasible_rows: Vec<Symbol>, // never contains external symbols
    objective: Row,
    artificial: Option<Row>,
    id_tick: usize,
}

impl Default for Solver {
    fn default() -> Self {
        Self::new()
    }
}

impl Solver {
    /// Construct a new solver.
    pub fn new() -> Solver {
        Solver {
            constraints: HashMap::new(),
            var_data: HashMap::new(),
            var_for_symbol: HashMap::new(),
            public_changes: Vec::new(),
            changed: HashSet::new(),
            should_clear_changes: false,
            rows: HashMap::new(),
            edits: HashMap::new(),
            infeasible_rows: Vec::new(),
            objective: Row::new(0.0),
            artificial: None,
            id_tick: 1,
        }
    }

    pub fn add_constraints<I: IntoIterator<Item = Constraint>>(
        &mut self,
        constraints: I,
    ) -> Result<(), AddConstraintError> {
        for constraint in constraints {
            self.add_constraint(constraint)?;
        }
        Ok(())
    }

    /// Add a constraint to the solver.
    pub fn add_constraint(&mut self, constraint: Constraint) -> Result<(), AddConstraintError> {
        if self.constraints.contains_key(&constraint) {
            // TODO detrmine if we could just ignore duplicate constraints
            return Err(AddConstraintError::DuplicateConstraint);
        }

        // Creating a row causes symbols to reserved for the variables in the constraint. If this
        // method exits with an exception, then its possible those variables will linger in the var
        // map. Since its likely that those variables will be used in other constraints and since
        // exceptional conditions are uncommon, i'm not too worried about aggressive cleanup of the
        // var map.
        let (mut row, tag) = self.create_row(&constraint);
        let mut subject = Solver::choose_subject(&row, &tag);

        // If choose_subject could find a valid entering symbol, one last option is available if the
        // entire row is composed of dummy variables. If the constant of the row is zero, then this
        // represents redundant constraints and the new dummy marker can enter the basis. If the
        // constant is non-zero, then it represents an unsatisfiable constraint.
        if subject.kind() == SymbolKind::Invalid && Solver::all_dummies(&row) {
            if !near_zero(row.constant) {
                return Err(AddConstraintError::UnsatisfiableConstraint);
            } else {
                subject = tag.marker;
            }
        }

        // If an entering symbol still isn't found, then the row must be added using an artificial
        // variable. If that fails, then the row represents an unsatisfiable constraint.
        if subject.kind() == SymbolKind::Invalid {
            let satisfiable = self.add_with_artificial_variable(&row)?;
            if !satisfiable {
                return Err(AddConstraintError::UnsatisfiableConstraint);
            }
        } else {
            row.solve_for_symbol(subject);
            self.substitute(subject, &row);
            if subject.kind() == SymbolKind::External && row.constant != 0.0 {
                let v = self.var_for_symbol[&subject];
                self.var_changed(v);
            }
            self.rows.insert(subject, row);
        }

        self.constraints.insert(constraint, tag);

        // Optimizing after each constraint is added performs less aggregate work due to a smaller
        // average system size. It also ensures the solver remains in a consistent state.
        self.optimize(OptimizeTarget::Objective)?;
        Ok(())
    }

    /// Remove a constraint from the solver.
    pub fn remove_constraint(
        &mut self,
        constraint: &Constraint,
    ) -> Result<(), RemoveConstraintError> {
        let tag = self
            .constraints
            .remove(constraint)
            .ok_or(RemoveConstraintError::UnknownConstraint)?;

        // Remove the error effects from the objective function
        // *before* pivoting, or substitutions into the objective
        // will lead to incorrect solver results.
        self.remove_constraint_effects(constraint, &tag);

        // If the marker is basic, simply drop the row. Otherwise,
        // pivot the marker into the basis and then drop the row.
        if self.rows.remove(&tag.marker).is_none() {
            let (leaving, mut row) = self.get_marker_leaving_row(tag.marker).ok_or(
                RemoveConstraintError::InternalSolverError(
                    InternalSolverError::FailedToFindLeavingRow,
                ),
            )?;
            row.solve_for_symbols(leaving, tag.marker);
            self.substitute(tag.marker, &row);
        }

        // Optimizing after each constraint is removed ensures that the
        // solver remains consistent. It makes the solver api easier to
        // use at a small tradeoff for speed.
        self.optimize(OptimizeTarget::Objective)?;

        // Check for and decrease the reference count for variables referenced by the constraint
        // If the reference count is zero remove the variable from the variable map
        for term in &constraint.expr().terms {
            if !near_zero(term.coefficient) {
                let mut should_remove = false;
                if let Some(&mut (_, _, ref mut count)) = self.var_data.get_mut(&term.variable) {
                    *count -= 1;
                    should_remove = *count == 0;
                }
                if should_remove {
                    self.forget_variable(term.variable);
                }
            }
        }
        Ok(())
    }

    /// Forget a variable that no constraint uses.
    ///
    /// Removing its last constraint should also have removed it from the rows, but rounding errors
    /// can leave it there. A later pivot would then look up a symbol that no longer has a variable,
    /// and panic. See [Rounding errors](self#rounding-errors).
    ///
    /// This doesn't change the value of any other variable. No row depends on the variable's own
    /// row, and in every other row it stands for zero.
    fn forget_variable(&mut self, variable: Variable) {
        let Some((_, symbol, _)) = self.var_data.remove(&variable) else {
            return;
        };
        self.var_for_symbol.remove(&symbol);
        self.rows.remove(&symbol);
        for row in self.rows.values_mut() {
            row.remove(symbol);
        }
        self.objective.remove(symbol);
    }

    /// Test whether a constraint has been added to the solver.
    pub fn has_constraint(&self, constraint: &Constraint) -> bool {
        self.constraints.contains_key(constraint)
    }

    /// Add an edit variable to the solver.
    ///
    /// This method should be called before the `suggest_value` method is
    /// used to supply a suggested value for the given edit variable.
    pub fn add_edit_variable(
        &mut self,
        v: Variable,
        strength: Strength,
    ) -> Result<(), AddEditVariableError> {
        if self.edits.contains_key(&v) {
            return Err(AddEditVariableError::DuplicateEditVariable);
        }
        if strength == Strength::REQUIRED {
            return Err(AddEditVariableError::BadRequiredStrength);
        }
        let cn = Constraint::new(
            Expression::from_term(Term::new(v, 1.0)),
            RelationalOperator::Equal,
            strength,
        );
        self.add_constraint(cn.clone()).unwrap();
        self.edits.insert(
            v,
            EditInfo {
                tag: self.constraints[&cn],
                constraint: cn,
                constant: 0.0,
            },
        );
        Ok(())
    }

    /// Remove an edit variable from the solver.
    pub fn remove_edit_variable(&mut self, v: Variable) -> Result<(), RemoveEditVariableError> {
        if let Some(constraint) = self.edits.remove(&v).map(|e| e.constraint) {
            self.remove_constraint(&constraint).map_err(|e| match e {
                RemoveConstraintError::UnknownConstraint => {
                    RemoveEditVariableError::InternalSolverError(
                        InternalSolverError::EditConstraintNotInSystem,
                    )
                }
                RemoveConstraintError::InternalSolverError(s) => {
                    RemoveEditVariableError::InternalSolverError(s)
                }
            })?;
            Ok(())
        } else {
            Err(RemoveEditVariableError::UnknownEditVariable)
        }
    }

    /// Test whether an edit variable has been added to the solver.
    pub fn has_edit_variable(&self, v: &Variable) -> bool {
        self.edits.contains_key(v)
    }

    /// Suggest a value for the given edit variable.
    ///
    /// This method should be used after an edit variable has been added to
    /// the solver in order to suggest the value for that variable.
    pub fn suggest_value(
        &mut self,
        variable: Variable,
        value: f64,
    ) -> Result<(), SuggestValueError> {
        let (info_tag_marker, info_tag_other, delta) = {
            let info = self
                .edits
                .get_mut(&variable)
                .ok_or(SuggestValueError::UnknownEditVariable)?;
            let delta = value - info.constant;
            info.constant = value;
            (info.tag.marker, info.tag.other, delta)
        };
        // tag.marker and tag.other are never external symbols

        // The nice version of the following code runs into non-lexical borrow issues.
        // Ideally the `if row...` code would be in the body of the if. Pretend that it is.
        {
            let infeasible_rows = &mut self.infeasible_rows;
            if self
                .rows
                .get_mut(&info_tag_marker)
                .map(|row| {
                    if row.add(-delta) < 0.0 {
                        infeasible_rows.push(info_tag_marker);
                    }
                })
                .is_some()
                || self
                    .rows
                    .get_mut(&info_tag_other)
                    .map(|row| {
                        if row.add(delta) < 0.0 {
                            infeasible_rows.push(info_tag_other);
                        }
                    })
                    .is_some()
            {
            } else {
                for (symbol, row) in &mut self.rows {
                    let coeff = row.coefficient_for(info_tag_marker);
                    let diff = delta * coeff;
                    if diff != 0.0 && symbol.kind() == SymbolKind::External {
                        let v = self.var_for_symbol[symbol];
                        // inline var_changed - borrow checker workaround
                        if self.should_clear_changes {
                            self.changed.clear();
                            self.should_clear_changes = false;
                        }
                        self.changed.insert(v);
                    }
                    if coeff != 0.0 && row.add(diff) < 0.0 && symbol.kind() != SymbolKind::External
                    {
                        infeasible_rows.push(*symbol);
                    }
                }
            }
        }
        self.dual_optimize()?;
        Ok(())
    }

    fn var_changed(&mut self, v: Variable) {
        if self.should_clear_changes {
            self.changed.clear();
            self.should_clear_changes = false;
        }
        self.changed.insert(v);
    }

    /// Fetches all changes to the values of variables since the last call to this function.
    ///
    /// The list of changes returned is not in a specific order. Each change comprises the variable
    /// changed and the new value of that variable.
    pub fn fetch_changes(&mut self) -> &[(Variable, f64)] {
        if self.should_clear_changes {
            self.changed.clear();
            self.should_clear_changes = false;
        } else {
            self.should_clear_changes = true;
        }
        self.public_changes.clear();
        for &v in &self.changed {
            if let Some(var_data) = self.var_data.get_mut(&v) {
                let new_value = self
                    .rows
                    .get(&var_data.1)
                    .map(|r| r.constant)
                    .unwrap_or(0.0);
                let old_value = var_data.0;
                if old_value != new_value {
                    self.public_changes.push((v, new_value));
                    var_data.0 = new_value;
                }
            }
        }
        &self.public_changes
    }

    /// Reset the solver to the empty starting condition.
    ///
    /// This method resets the internal solver state to the empty starting
    /// condition, as if no constraints or edit variables have been added.
    /// This can be faster than deleting the solver and creating a new one
    /// when the entire system must change, since it can avoid unnecessary
    /// heap (de)allocations.
    pub fn reset(&mut self) {
        self.rows.clear();
        self.constraints.clear();
        self.var_data.clear();
        self.var_for_symbol.clear();
        self.changed.clear();
        self.should_clear_changes = false;
        self.edits.clear();
        self.infeasible_rows.clear();
        self.objective = Row::new(0.0);
        self.artificial = None;
        self.id_tick = 1;
    }

    /// Get the symbol for the given variable.
    ///
    /// If a symbol does not exist for the variable, one will be created.
    fn get_var_symbol(&mut self, v: Variable) -> Symbol {
        let id_tick = &mut self.id_tick;
        let var_for_symbol = &mut self.var_for_symbol;
        let value = self.var_data.entry(v).or_insert_with(|| {
            let s = Symbol::new(*id_tick, SymbolKind::External);
            var_for_symbol.insert(s, v);
            *id_tick += 1;
            (f64::NAN, s, 0)
        });
        value.2 += 1;
        value.1
    }

    /// Create a new Row object for the given constraint.
    ///
    /// The terms in the constraint will be converted to cells in the row. Any term in the
    /// constraint with a coefficient of zero is ignored. This method uses the `get_var_symbol`
    /// method to get the symbol for the variables added to the row. If the symbol for a given cell
    /// variable is basic, the cell variable will be substituted with the basic row.
    ///
    /// The necessary slack and error variables will be added to the row. If the constant for the
    /// row is negative, the sign for the row will be inverted so the constant becomes positive.
    ///
    /// The tag will be updated with the marker and error symbols to use for tracking the movement
    /// of the constraint in the tableau.
    fn create_row(&mut self, constraint: &Constraint) -> (Box<Row>, Tag) {
        let expr = constraint.expr();
        let mut row = Row::new(expr.constant);

        // Substitute the current basic variables into the row.
        for term in &expr.terms {
            if !near_zero(term.coefficient) {
                let symbol = self.get_var_symbol(term.variable);
                if let Some(other_row) = self.rows.get(&symbol) {
                    row.insert_row(other_row, term.coefficient);
                } else {
                    row.insert_symbol(symbol, term.coefficient);
                }
            }
        }

        let objective = &mut self.objective;

        // Add the necessary slack, error, and dummy variables.
        let tag = match constraint.op() {
            RelationalOperator::GreaterOrEqual | RelationalOperator::LessOrEqual => {
                let coeff = if constraint.op() == RelationalOperator::LessOrEqual {
                    1.0
                } else {
                    -1.0
                };
                let slack = Symbol::new(self.id_tick, SymbolKind::Slack);
                self.id_tick += 1;
                row.insert_symbol(slack, coeff);
                if constraint.strength() < Strength::REQUIRED {
                    let error = Symbol::new(self.id_tick, SymbolKind::Error);
                    self.id_tick += 1;
                    row.insert_symbol(error, -coeff);
                    objective.insert_symbol(error, constraint.strength().value());
                    Tag {
                        marker: slack,
                        other: error,
                    }
                } else {
                    Tag {
                        marker: slack,
                        other: Symbol::invalid(),
                    }
                }
            }
            RelationalOperator::Equal => {
                if constraint.strength() < Strength::REQUIRED {
                    let errplus = Symbol::new(self.id_tick, SymbolKind::Error);
                    self.id_tick += 1;
                    let errminus = Symbol::new(self.id_tick, SymbolKind::Error);
                    self.id_tick += 1;
                    row.insert_symbol(errplus, -1.0); // v = eplus - eminus
                    row.insert_symbol(errminus, 1.0); // v - eplus + eminus = 0
                    objective.insert_symbol(errplus, constraint.strength().value());
                    objective.insert_symbol(errminus, constraint.strength().value());
                    Tag {
                        marker: errplus,
                        other: errminus,
                    }
                } else {
                    let dummy = Symbol::new(self.id_tick, SymbolKind::Dummy);
                    self.id_tick += 1;
                    row.insert_symbol(dummy, 1.0);
                    Tag {
                        marker: dummy,
                        other: Symbol::invalid(),
                    }
                }
            }
        };

        // Ensure the row has a positive constant.
        if row.constant < 0.0 {
            row.reverse_sign();
        }
        (Box::new(row), tag)
    }

    /// Choose the subject for solving for the row.
    ///
    /// This method will choose the best subject for using as the solve
    /// target for the row. An invalid symbol will be returned if there
    /// is no valid target.
    ///
    /// The symbols are chosen according to the following precedence:
    ///
    /// 1) The external variable with the lowest id.
    /// 2) A negative slack or error tag variable.
    ///
    /// If a subject cannot be found, an invalid symbol will be returned.
    ///
    /// When several solutions are equally good, this choice affects which one the solver finds.
    /// Choosing by id means that adding the same constraints in the same order gives the same
    /// values.
    fn choose_subject(row: &Row, tag: &Tag) -> Symbol {
        let external = row
            .cells
            .keys()
            .filter(|symbol| symbol.kind() == SymbolKind::External)
            .min();
        if let Some(symbol) = external {
            return *symbol;
        }
        if (tag.marker.kind() == SymbolKind::Slack || tag.marker.kind() == SymbolKind::Error)
            && row.coefficient_for(tag.marker) < 0.0
        {
            return tag.marker;
        }
        if (tag.other.kind() == SymbolKind::Slack || tag.other.kind() == SymbolKind::Error)
            && row.coefficient_for(tag.other) < 0.0
        {
            return tag.other;
        }
        Symbol::invalid()
    }

    /// Add the row to the tableau using an artificial variable.
    ///
    /// This will return false if the constraint cannot be satisfied.
    fn add_with_artificial_variable(&mut self, row: &Row) -> Result<bool, InternalSolverError> {
        // Create and add the artificial variable to the tableau
        let art = Symbol::new(self.id_tick, SymbolKind::Slack);
        self.id_tick += 1;
        self.rows.insert(art, Box::new(row.clone()));
        self.artificial = Some(row.clone());

        // Optimize the artificial objective. This is successful
        // only if the artificial objective is optimized to zero.
        self.optimize(OptimizeTarget::Artificial)?;
        let success = near_zero(self.artificial.as_ref().unwrap().constant);
        self.artificial = None;

        if !success {
            // Only the artificial variable's own row depends on the rejected constraint, so
            // dropping it leaves the constraints as they were. The pivots above ignored the
            // objective, so minimize that again.
            self.rows.remove(&art);
            self.optimize(OptimizeTarget::Objective)?;
            return Ok(false);
        }

        // If the artificial variable is basic, pivot the row so that
        // it becomes basic. If the row is constant, exit early.
        if let Some(mut row) = self.rows.remove(&art) {
            if row.cells.is_empty() {
                return Ok(true);
            }
            let entering = Solver::any_pivotable_symbol(&row); // never External
            if entering.kind() == SymbolKind::Invalid {
                return Ok(false); // unsatisfiable (will this ever happen?)
            }
            row.solve_for_symbols(art, entering);
            self.substitute(entering, &row);
            self.rows.insert(entering, row);
        }

        // Remove the artificial row from the tableau
        for row in self.rows.values_mut() {
            row.remove(art);
        }
        self.objective.remove(art);
        Ok(true)
    }

    /// Substitute the parametric symbol with the given row.
    ///
    /// This method will substitute all instances of the parametric symbol
    /// in the tableau and the objective function with the given row.
    fn substitute(&mut self, symbol: Symbol, row: &Row) {
        for (&other_symbol, other_row) in &mut self.rows {
            let constant_changed = other_row.substitute(symbol, row);
            if other_symbol.kind() == SymbolKind::External && constant_changed {
                let v = self.var_for_symbol[&other_symbol];
                // inline var_changed
                if self.should_clear_changes {
                    self.changed.clear();
                    self.should_clear_changes = false;
                }
                self.changed.insert(v);
            }
            if other_symbol.kind() != SymbolKind::External && other_row.constant < 0.0 {
                self.infeasible_rows.push(other_symbol);
            }
        }
        self.objective.substitute(symbol, row);
        if let Some(ref mut artificial) = self.artificial {
            artificial.substitute(symbol, row);
        }
    }

    /// Optimize the system for the given objective function.
    ///
    /// This method performs iterations of Phase 2 of the simplex method
    /// until the objective function reaches a minimum.
    ///
    /// Starts with [`PivotRule::Dantzig`], switches to [`PivotRule::Bland`] if that takes too long,
    /// and then returns an error if it reaches [`MAX_PIVOTS_PER_ROW`]. See the [module docs](self).
    fn optimize(&mut self, target: OptimizeTarget) -> Result<(), InternalSolverError> {
        let mut pivots = 0;
        loop {
            let rule = PivotRule::after(pivots, self.rows.len())
                .ok_or(InternalSolverError::ObjectiveUnbounded)?;
            let objective = match target {
                OptimizeTarget::Objective => &mut self.objective,
                OptimizeTarget::Artificial => self.artificial.as_mut().unwrap(),
            };
            let entering = Solver::get_entering_symbol(objective, rule);
            if entering.kind() == SymbolKind::Invalid {
                return Ok(());
            }
            let Some(leaving) = Solver::get_leaving_symbol(&self.rows, entering, rule) else {
                // The objective is a sum of penalties, so it can't decrease forever. A coefficient
                // that says it can is a rounding error.
                objective.remove(entering);
                continue;
            };
            let mut row = self.rows.remove(&leaving).unwrap();
            pivots += 1;
            // pivot the entering symbol into the basis
            row.solve_for_symbols(leaving, entering);
            self.substitute(entering, &row);
            if entering.kind() == SymbolKind::External && row.constant != 0.0 {
                let v = self.var_for_symbol[&entering];
                self.var_changed(v);
            }
            self.rows.insert(entering, row);
        }
    }

    /// Optimize the system using the dual of the simplex method.
    ///
    /// The current state of the system should be such that the objective
    /// function is optimal, but not feasible. This method will perform
    /// an iteration of the dual simplex method to make the solution both
    /// optimal and feasible.
    ///
    /// This can cycle, and has no second rule to switch to, so it returns an error after
    /// [`MAX_PIVOTS_PER_ROW`]. See [Giving up](self#giving-up).
    fn dual_optimize(&mut self) -> Result<(), InternalSolverError> {
        let max_pivots = MAX_PIVOTS_PER_ROW * self.rows.len();
        let mut pivots = 0;
        while let Some(leaving) = self.infeasible_rows.iter().copied().min() {
            self.infeasible_rows.retain(|symbol| *symbol != leaving);
            let row = if let Entry::Occupied(entry) = self.rows.entry(leaving) {
                if entry.get().constant < 0.0 && !near_zero(entry.get().constant) {
                    Some(entry.remove())
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(mut row) = row {
                let entering = self.get_dual_entering_symbol(&row);
                if entering.kind() == SymbolKind::Invalid || pivots == max_pivots {
                    return Err(InternalSolverError::DualOptimizeFailed);
                }
                pivots += 1;
                // pivot the entering symbol into the basis
                row.solve_for_symbols(leaving, entering);
                self.substitute(entering, &row);
                if entering.kind() == SymbolKind::External && row.constant != 0.0 {
                    let v = self.var_for_symbol[&entering];
                    self.var_changed(v);
                }
                self.rows.insert(entering, row);
            }
        }
        Ok(())
    }

    /// Compute the entering variable for a pivot operation.
    ///
    /// This method will use the rule to choose a symbol in the objective function which is
    /// non-dummy and has a coefficient less than zero. If no symbol meets the criteria, it means
    /// the objective function is at a minimum, and an invalid symbol is returned.
    ///
    /// The returned symbol may be `External`, which means it stands for one of the caller's
    /// variables rather than a slack or error symbol added by the solver.
    fn get_entering_symbol(objective: &Row, rule: PivotRule) -> Symbol {
        let improving = objective
            .cells
            .iter()
            .filter(|(symbol, value)| symbol.kind() != SymbolKind::Dummy && **value < 0.0);
        let entering = match rule {
            PivotRule::Dantzig => {
                improving.min_by(|(a, x), (b, y)| x.total_cmp(y).then_with(|| a.cmp(b)))
            }
            PivotRule::Bland => improving.min_by_key(|(symbol, _)| **symbol),
        };
        entering.map_or(Symbol::invalid(), |(symbol, _)| *symbol)
    }

    /// Compute the entering symbol for the dual optimize operation.
    ///
    /// This method will return the symbol in the row which has a positive
    /// coefficient and yields the minimum ratio for its respective symbol
    /// in the objective function. The provided row *must* be infeasible.
    /// If no symbol is found which meats the criteria, an invalid symbol
    /// is returned.
    /// Could return an External symbol
    ///
    /// Ties go to the symbol with the lowest id.
    fn get_dual_entering_symbol(&self, row: &Row) -> Symbol {
        let mut entering = Symbol::invalid();
        let mut ratio = f64::INFINITY;
        for (symbol, value) in &row.cells {
            if *value > 0.0 && symbol.kind() != SymbolKind::Dummy {
                let coeff = self.objective.coefficient_for(*symbol);
                let r = coeff / *value;
                if r < ratio || (r == ratio && *symbol < entering) {
                    ratio = r;
                    entering = *symbol;
                }
            }
        }
        entering
    }

    /// Get the Slack or Error symbol with the lowest id in the row.
    ///
    /// If no such symbol is present, and Invalid symbol will be returned.
    /// Never returns an External symbol
    ///
    /// Any of them would do. As in [`Solver::choose_subject`], choosing by id gives the same values
    /// on every run.
    fn any_pivotable_symbol(row: &Row) -> Symbol {
        row.cells
            .keys()
            .filter(|symbol| matches!(symbol.kind(), SymbolKind::Slack | SymbolKind::Error))
            .min()
            .copied()
            .unwrap_or(Symbol::invalid())
    }

    /// Compute the exit symbol for a pivot.
    ///
    /// This method will return the symbol of the row which limits how far the entering symbol can
    /// increase, or `None` if no row limits it. Never returns an External symbol.
    ///
    /// The limit for a row is its constant divided by the entering symbol's coefficient. Near zero
    /// coefficients are treated as rounding errors, so they don't limit the entering symbol.
    /// Negative constants are rounding errors too, and count as zero.
    ///
    /// [`PivotRule::Dantzig`] uses the Harris ratio test, and [`PivotRule::Bland`] the smallest
    /// limit. See [Rounding errors](self#rounding-errors) for why.
    fn get_leaving_symbol(
        rows: &HashMap<Symbol, Box<Row>>,
        entering: Symbol,
        rule: PivotRule,
    ) -> Option<Symbol> {
        let limits = || {
            rows.iter()
                .filter(|(symbol, _)| symbol.kind() != SymbolKind::External)
                .map(|(symbol, row)| (*symbol, row.constant, -row.coefficient_for(entering)))
                .filter(|(_, _, coefficient)| *coefficient > 0.0 && !near_zero(*coefficient))
                .map(|(symbol, constant, coefficient)| (symbol, constant.max(0.0), coefficient))
        };
        let leaving = match rule {
            PivotRule::Dantzig => {
                let slack = Solver::rounding_slack(rows);
                let furthest = limits()
                    .map(|(_, constant, coefficient)| (constant + slack) / coefficient)
                    .fold(f64::INFINITY, f64::min);
                limits()
                    .filter(|(_, constant, coefficient)| constant / coefficient <= furthest)
                    .max_by(|(a, _, x), (b, _, y)| x.total_cmp(y).then_with(|| b.cmp(a)))
            }
            PivotRule::Bland => limits().min_by(|(a, a_constant, x), (b, b_constant, y)| {
                let ratio = |constant: f64, coefficient: f64| match near_zero(constant) {
                    true => 0.0,
                    false => constant / coefficient,
                };
                ratio(*a_constant, *x)
                    .total_cmp(&ratio(*b_constant, *y))
                    .then_with(|| a.cmp(b))
            }),
        };
        leaving.map(|(symbol, _, _)| symbol)
    }

    /// How far rounding may have moved the constants.
    ///
    /// Larger numbers have larger rounding errors, so this grows with the largest constant. The cap
    /// limits how far a pivot can break a constraint. Ratatui solves in hundredths of a cell, so
    /// the cap is 1/100,000 of a cell there.
    fn rounding_slack(rows: &HashMap<Symbol, Box<Row>>) -> f64 {
        const RELATIVE_SLACK: f64 = 1e-7;
        const MAX_SLACK: f64 = 1e-3;
        let largest = rows
            .values()
            .map(|row| row.constant.abs())
            .fold(1.0, f64::max);
        (largest * RELATIVE_SLACK).min(MAX_SLACK)
    }

    /// Compute the leaving row for a marker variable.
    ///
    /// This method will return an iterator to the row in the row map
    /// which holds the given marker variable. The row will be chosen
    /// according to the following precedence:
    ///
    /// 1) A row with a basic dummy variable. That is another required equality, which only holds
    ///    while the dummy is zero. Its constant is already zero, so no values change.
    ///
    /// 2) The row with a restricted basic varible and a negative coefficient for the marker with
    ///    the smallest ratio of -constant / coefficient.
    ///
    /// 3) The row with a restricted basic variable and the smallest ratio of constant /
    ///    coefficient.
    ///
    /// 4) An unrestricted row which contains the marker.
    ///
    /// Ties go to the symbol with the lowest id.
    ///
    /// If the marker does not exist in any row, the row map end() iterator
    /// will be returned. This indicates an internal solver error since
    /// the marker *should* exist somewhere in the tableau.
    fn get_marker_leaving_row(&mut self, marker: Symbol) -> Option<(Symbol, Box<Row>)> {
        let candidates = self.rows.iter().filter_map(|(symbol, row)| {
            let coefficient = row.coefficient_for(marker);
            let ratio = row.constant / coefficient;
            let (case, ratio) = match symbol.kind() {
                _ if coefficient == 0.0 => return None,
                SymbolKind::Dummy => (1, 0.0),
                SymbolKind::External => (4, 0.0),
                _ if coefficient < 0.0 => (2, -ratio),
                _ => (3, ratio),
            };
            Some((case, ratio, *symbol))
        });
        let leaving = candidates.min_by(|(a_case, a_ratio, a), (b_case, b_ratio, b)| {
            a_case
                .cmp(b_case)
                .then_with(|| a_ratio.total_cmp(b_ratio))
                .then_with(|| a.cmp(b))
        });
        leaving.and_then(|(_, _, s)| {
            if s.kind() == SymbolKind::External && self.rows[&s].constant != 0.0 {
                let v = self.var_for_symbol[&s];
                self.var_changed(v);
            }
            self.rows.remove(&s).map(|r| (s, r))
        })
    }

    /// Remove the effects of a constraint on the objective function.
    fn remove_constraint_effects(&mut self, constraint: &Constraint, tag: &Tag) {
        if tag.marker.kind() == SymbolKind::Error {
            self.remove_marker_effects(tag.marker, constraint.strength().value());
        }
        if tag.other.kind() == SymbolKind::Error {
            self.remove_marker_effects(tag.other, constraint.strength().value());
        }
    }

    /// Remove the effects of an error marker on the objective function.
    fn remove_marker_effects(&mut self, marker: Symbol, strength: f64) {
        if let Some(row) = self.rows.get(&marker) {
            self.objective.insert_row(row, -strength);
        } else {
            self.objective.insert_symbol(marker, -strength);
        }
    }

    /// Test whether a row is composed of all dummy variables.
    fn all_dummies(row: &Row) -> bool {
        for symbol in row.cells.keys() {
            if symbol.kind() != SymbolKind::Dummy {
                return false;
            }
        }
        true
    }

    /// Get the stored value for a variable.
    ///
    /// Normally values should be retrieved and updated using `fetch_changes`, but this method can
    /// be used for debugging or testing.
    pub fn get_value(&self, v: Variable) -> f64 {
        self.var_data
            .get(&v)
            .and_then(|s| self.rows.get(&s.1).map(|r| r.constant))
            .unwrap_or(0.0)
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;
    use core::time::Duration;

    use rstest::rstest;

    use super::*;
    use crate::WeightedRelation::{EQ, GE, LE};

    #[test]
    fn free_variables_are_solved_for_in_the_order_they_were_added() {
        let variables: Vec<Variable> = (0..1000).map(|_| Variable::new()).collect();
        let sum = variables
            .iter()
            .fold(Expression::from_constant(0.0), |sum, v| sum + *v);
        let mut solver = Solver::new();

        solver
            .add_constraint(sum | EQ(Strength::REQUIRED) | 10.0)
            .unwrap();

        assert_eq!(solver.get_value(variables[0]), 10.0);
    }

    #[rstest]
    #[case::starts_with_dantzig(0, Some(PivotRule::Dantzig))]
    #[case::last_dantzig(14, Some(PivotRule::Dantzig))]
    #[case::first_bland(15, Some(PivotRule::Bland))]
    #[case::last_bland(149, Some(PivotRule::Bland))]
    #[case::gives_up(150, None)]
    fn pivot_rule_with_three_rows(#[case] pivots: usize, #[case] expected: Option<PivotRule>) {
        assert_eq!(PivotRule::after(pivots, 3), expected);
    }

    const A: Symbol = Symbol::new(1, SymbolKind::Slack);
    const B: Symbol = Symbol::new(2, SymbolKind::Slack);
    const C: Symbol = Symbol::new(3, SymbolKind::Slack);
    const DUMMY: Symbol = Symbol::new(4, SymbolKind::Dummy);

    #[rstest]
    #[case::dantzig_takes_most_negative(PivotRule::Dantzig, [(A, -1.0), (B, -3.0), (C, -2.0)], B)]
    #[case::dantzig_breaks_ties_by_id(PivotRule::Dantzig, [(A, -1.0), (B, -3.0), (C, -3.0)], B)]
    #[case::bland_takes_lowest_id(PivotRule::Bland, [(A, 1.0), (B, -1.0), (C, -3.0)], B)]
    #[case::dummies_are_skipped(PivotRule::Dantzig, [(A, 1.0), (B, -1.0), (DUMMY, -3.0)], B)]
    #[case::nothing_improves(PivotRule::Dantzig, [(A, 1.0), (B, 2.0), (C, 3.0)], Symbol::invalid())]
    fn entering_symbol(
        #[case] rule: PivotRule,
        #[case] cells: [(Symbol, f64); 3],
        #[case] expected: Symbol,
    ) {
        let mut objective = Row::new(0.0);
        objective.cells.extend(cells);

        assert_eq!(Solver::get_entering_symbol(&objective, rule), expected);
    }

    /// Beale's example, on which Dantzig's rule alone repeats the same six pivots forever.
    ///
    /// This is problem 2 in <https://arxiv.org/abs/2101.01805>.
    #[rstest]
    #[timeout(Duration::from_secs(10))]
    fn optimize_escapes_a_cycle() {
        let [x1, x2, x3, x4] = [(); 4].map(|()| Variable::new());
        let mut solver = Solver::new();

        solver
            .add_constraints([
                x1 | GE(Strength::REQUIRED) | 0.0,
                x2 | GE(Strength::REQUIRED) | 0.0,
                x3 | GE(Strength::REQUIRED) | 0.0,
                x4 | GE(Strength::REQUIRED) | 0.0,
                (0.25 * x1 - 60.0 * x2 - 0.04 * x3 + 9.0 * x4) | LE(Strength::REQUIRED) | 0.0,
                (0.5 * x1 - 90.0 * x2 - 0.02 * x3 + 3.0 * x4) | LE(Strength::REQUIRED) | 0.0,
                x3 | LE(Strength::REQUIRED) | 1.0,
                (0.75 * x1 - 150.0 * x2 + 0.02 * x3 - 6.0 * x4) | GE(Strength::WEAK) | 100.0,
            ])
            .unwrap();

        let values = [x1, x2, x3, x4].map(|variable| solver.get_value(variable));
        for (value, expected) in values.into_iter().zip([0.04, 0.0, 1.0, 0.0]) {
            assert!(near_zero(value - expected), "{value} != {expected}");
        }
    }

    #[rstest]
    #[case::smallest_ratio_wins(PivotRule::Dantzig, (5.0, -1.0), (8.0, -2.0), C)]
    #[case::dantzig_breaks_ties_by_coefficient(PivotRule::Dantzig, (1.0, -1.0), (2.0, -2.0), C)]
    #[case::bland_breaks_ties_by_id(PivotRule::Bland, (1.0, -1.0), (2.0, -2.0), B)]
    #[case::near_zero_coefficient_is_no_limit(PivotRule::Dantzig, (0.0, -1e-9), (5.0, -1.0), C)]
    #[case::rounding_does_not_break_ties(PivotRule::Dantzig, (0.0, -1e-3), (1e-5, -1.0), C)]
    #[case::negative_constant_is_zero(PivotRule::Dantzig, (-1e-5, -1e-3), (0.0, -1.0), C)]
    #[case::bland_ignores_tiny_constants(PivotRule::Bland, (1e-12, -1.0), (0.0, -1.0), B)]
    fn leaving_symbol(
        #[case] rule: PivotRule,
        #[case] (b_constant, b_coefficient): (f64, f64),
        #[case] (c_constant, c_coefficient): (f64, f64),
        #[case] expected: Symbol,
    ) {
        let mut b = Row::new(b_constant);
        b.cells.insert(A, b_coefficient);
        let mut c = Row::new(c_constant);
        c.cells.insert(A, c_coefficient);
        let rows = HashMap::from([(B, Box::new(b)), (C, Box::new(c))]);

        assert_eq!(Solver::get_leaving_symbol(&rows, A, rule), Some(expected));
    }

    /// Rounding the large strengths leaves a tiny negative coefficient in the objective.
    #[test]
    fn rounding_errors_do_not_make_the_objective_unbounded() {
        let [x, y, z] = [(); 3].map(|()| Variable::new());
        let mut solver = Solver::new();

        let result = solver.add_constraints([
            (x + y + z) | EQ(Strength::STRONG) | 0.0,
            (z - y) | GE(Strength::STRONG) | 4.0,
            (z - x) | GE(Strength::STRONG) | 3.0,
            (x - y - z) | GE(Strength::STRONG.mul_f64(100.0)) | 3.0,
        ]);

        assert!(result.is_ok(), "{result:?}");
    }

    #[test]
    fn rejected_constraint_does_not_change_the_solver() {
        let x = Variable::new();
        let mut solver = Solver::new();
        solver
            .add_constraints([
                x | GE(Strength::REQUIRED) | 0.0,
                x | LE(Strength::REQUIRED) | 5.0,
                x | EQ(Strength::WEAK) | 1.0,
            ])
            .unwrap();

        let rejected = solver.add_constraint(x | GE(Strength::REQUIRED) | 10.0);

        assert!(matches!(
            rejected,
            Err(AddConstraintError::UnsatisfiableConstraint)
        ));
        assert_eq!(solver.get_value(x), 1.0);
        solver
            .add_constraint(x | EQ(Strength::MEDIUM) | 3.0)
            .unwrap();
        assert_eq!(solver.get_value(x), 3.0);
    }

    /// Any other choice would make the dummy nonzero, which breaks its constraint.
    #[test]
    fn removing_a_constraint_replaces_a_dummy_first() {
        let mut dummy = Row::new(0.0);
        dummy.cells.insert(A, 1.0);
        let mut slack = Row::new(9.0);
        slack.cells.insert(A, -1.0);
        let mut solver = Solver::new();
        solver.rows = HashMap::from([(DUMMY, Box::new(dummy)), (B, Box::new(slack))]);

        let (leaving, _) = solver.get_marker_leaving_row(A).unwrap();

        assert_eq!(leaving, DUMMY);
    }

    #[test]
    fn forgetting_a_variable_removes_its_row_and_uses() {
        let variable = Variable::new();
        let mut solver = Solver::new();
        let symbol = solver.get_var_symbol(variable);
        solver.objective.insert_symbol(symbol, 1.0);
        let mut row = Row::new(5.0);
        row.insert_symbol(symbol, 1.0);
        solver.rows.insert(B, Box::new(row));
        solver.rows.insert(symbol, Box::new(Row::new(7.0)));

        solver.forget_variable(variable);

        assert!(!solver.rows.contains_key(&symbol));
        assert!(solver.objective.cells.is_empty());
        assert!(solver.rows[&B].cells.is_empty());
        assert_eq!(solver.rows[&B].constant, 5.0);
    }

    #[rstest]
    #[case::dummies(SymbolKind::Dummy, 1.0)]
    #[case::limits_increase(SymbolKind::Slack, -1.0)]
    #[case::limits_decrease(SymbolKind::Slack, 1.0)]
    #[case::external(SymbolKind::External, 1.0)]
    fn removing_a_constraint_breaks_ties_by_id(#[case] kind: SymbolKind, #[case] coefficient: f64) {
        let mut row = Row::new(0.0);
        row.cells.insert(A, coefficient);
        let mut solver = Solver::new();
        solver.rows = (2..10)
            .map(|id| (Symbol::new(id, kind), Box::new(row.clone())))
            .collect();

        let (leaving, _) = solver.get_marker_leaving_row(A).unwrap();

        assert_eq!(leaving, Symbol::new(2, kind));
    }

    #[test]
    fn rounding_errors_do_not_make_a_suggestion_fail() {
        let mut solver = Solver::new();
        solver.rows.insert(A, Box::new(Row::new(-1e-12)));
        solver.infeasible_rows.push(A);

        let result = solver.dual_optimize();

        assert!(result.is_ok(), "{result:?}");
    }

    #[test]
    fn dual_entering_symbol_breaks_ties_by_id() {
        let mut row = Row::new(-1.0);
        row.cells.extend([(C, 1.0), (B, 1.0), (A, 1.0)]);

        assert_eq!(Solver::new().get_dual_entering_symbol(&row), A);
    }
}
