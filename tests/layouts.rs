//! Large ratatui layouts that used to make the solver pivot forever.
//!
//! Many constraints tie in these, and the strengths are far enough apart to cause rounding errors.

use std::time::Duration;

use kasuari::WeightedRelation::{EQ, GE, LE};
use kasuari::{AddConstraintError, Expression, Solver, Strength, Variable};
use rstest::rstest;

/// Ratatui solves in hundredths of a cell.
const PRECISION: f64 = 100.0;

/// A gap between segments, or a segment, as its start and end.
type Span = (Variable, Variable);

fn size((start, end): Span) -> Expression {
    end - start
}

fn pairs(spans: &[Span]) -> impl Iterator<Item = (Span, Span)> + '_ {
    let after = move |i| spans[i + 1..].iter().map(move |right| (spans[i], *right));
    (0..spans.len()).flat_map(after)
}

struct Layout {
    count: usize,
    min_size: f64,
    spacing: f64,
    x: f64,
    width: f64,
    /// `Flex::SpaceEvenly` has a gap at each end. `Flex::SpaceBetween` doesn't.
    outer_gaps: bool,
}

impl Layout {
    /// Adds the same constraints as ratatui, in the same order, and returns the segment sizes.
    fn solve(&self) -> Result<Vec<f64>, AddConstraintError> {
        const SPACER_SIZE_EQ: Strength = Strength::REQUIRED.div_f64(10.0);
        const MIN_SIZE_GE: Strength = Strength::STRONG.mul_f64(100.0);
        const FILL_GROW: Strength = Strength::MEDIUM;
        const GROW: Strength = Strength::MEDIUM.div_f64(10.0);
        const SPACE_GROW: Strength = Strength::WEAK.mul_f64(10.0);
        const EMPTY: Strength = Strength::new(Strength::REQUIRED.value() - Strength::WEAK.value());

        let edges: Vec<_> = (0..self.count * 2 + 2).map(|_| Variable::new()).collect();
        let gaps: Vec<Span> = edges.chunks(2).map(|edge| (edge[0], edge[1])).collect();
        let segments: Vec<Span> = edges[1..]
            .chunks_exact(2)
            .map(|edge| (edge[0], edge[1]))
            .collect();
        let area = (edges[0], edges[edges.len() - 1]);
        let mut solver = Solver::new();

        solver.add_constraint(area.0 | EQ(Strength::REQUIRED) | (self.x * PRECISION))?;
        solver.add_constraint(
            area.1 | EQ(Strength::REQUIRED) | ((self.x + self.width) * PRECISION),
        )?;
        for edge in &edges {
            solver.add_constraint(*edge | GE(Strength::REQUIRED) | area.0)?;
            solver.add_constraint(*edge | LE(Strength::REQUIRED) | area.1)?;
        }
        for (start, end) in &segments {
            solver.add_constraint(*start | LE(Strength::REQUIRED) | *end)?;
        }

        let growing_gaps = if self.outer_gaps {
            &gaps[..]
        } else {
            &gaps[1..self.count]
        };
        for (left, right) in pairs(growing_gaps) {
            solver.add_constraint(size(left) | EQ(SPACER_SIZE_EQ) | size(right))?;
        }
        for gap in growing_gaps {
            solver.add_constraint(size(*gap) | GE(SPACER_SIZE_EQ) | (self.spacing * PRECISION))?;
            solver.add_constraint(size(*gap) | EQ(SPACE_GROW) | size(area))?;
        }
        if !self.outer_gaps {
            solver.add_constraint(size(gaps[0]) | EQ(EMPTY) | 0.0)?;
            solver.add_constraint(size(gaps[self.count]) | EQ(EMPTY) | 0.0)?;
        }

        for segment in &segments {
            solver
                .add_constraint(size(*segment) | GE(MIN_SIZE_GE) | (self.min_size * PRECISION))?;
            solver.add_constraint(size(*segment) | EQ(FILL_GROW) | size(area))?;
        }
        for (left, right) in pairs(&segments) {
            solver.add_constraint(size(left) | EQ(GROW) | size(right))?;
        }
        for neighbors in segments.windows(2) {
            solver.add_constraint(size(neighbors[0]) | EQ(Strength::WEAK) | size(neighbors[1]))?;
        }

        let sizes = segments
            .iter()
            .map(|(start, end)| (solver.get_value(*end) - solver.get_value(*start)) / PRECISION);
        Ok(sizes.collect())
    }
}

/// The segments share the space left by the gaps equally.
#[rstest]
#[case::space_evenly(Layout { count: 32, min_size: 11.0, spacing: 1.0, x: 0.0, width: 300.0, outer_gaps: true }, 267.0 / 32.0)]
#[timeout(Duration::from_secs(60))]
fn segments_are_equal(#[case] layout: Layout, #[case] expected: f64) {
    let sizes = layout.solve().unwrap();

    for size in &sizes {
        assert!(
            (size - expected).abs() < 0.01,
            "expected {expected}: {sizes:?}"
        );
    }
}
